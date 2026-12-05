"""The translation glossary as data (configs/glossary/<season>.json) and the version of its human document.

docs/translation-glossary.md is what people read and what translation agents are briefed with; the JSON holds the same rules in a form the
checks can run (`required`, `banned`, and `terms`: a name's official form and the players' chat forms, each asked for in the
register of the Japanese) and the deterministic corrections `translation_assemble.py` applies (`fixes`). Two things tie them together:
the JSON names the document version it was written for (`doc_version`), and every export records the version its batches were prepared with, so a
glossary edited in between is noticed (`translation_assemble.StaleBatches`). Pure: files and regular expressions only.
"""

import hashlib
import json
import re
import unicodedata
from typing import NamedTuple, Optional, Tuple

VERSION_RX = re.compile(r"^\*\*Version:\*\* (\d+\.\d+\.\d+)", re.M)
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


class GlossaryError(Exception):
    """The glossary (or its document) cannot be used; the message names the file or the rule."""


class Required(NamedTuple):
    ja: "re.Pattern"
    unless: Optional["re.Pattern"]
    ko: str


class Banned(NamedTuple):
    ko: str
    when: Optional["re.Pattern"]
    why: str


class Fix(NamedTuple):
    when: "re.Pattern"
    unless: Optional["re.Pattern"]
    old: str
    new: str
    why: str


class Term(NamedTuple):
    """One name in two registers: the client's official name and the short forms players write (a TBX preferred term and its admitted terms)."""
    ja_official: Optional["re.Pattern"]
    ja_chat: Optional["re.Pattern"]
    official: str
    chat: Tuple[str, ...]
    unless: Optional["re.Pattern"]
    status: str
    note: str


class Glossary(NamedTuple):
    season: str
    doc_version: str
    required: Tuple[Required, ...]
    banned: Tuple[Banned, ...]
    fixes: Tuple[Fix, ...]
    terms: Tuple[Term, ...] = ()


def _pattern(text, where):
    try:
        return re.compile(text)
    except (re.error, TypeError) as error:
        raise GlossaryError(f"{where}: {text!r} is not a regular expression ({error})") from None


def _optional(entry, key, where):
    return _pattern(entry[key], where) if entry.get(key) else None


def _text(entry, key, where):
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise GlossaryError(f"{where}: needs a non-empty \"{key}\"")
    return value


STATUSES = ("confirmed", "unconfirmed")


def _term(entry, where):
    if not isinstance(entry, dict):
        raise GlossaryError(f"{where}: needs a JSON object")
    if not entry.get("ja_official") and not entry.get("ja_chat"):
        raise GlossaryError(f"{where}: needs \"ja_official\" or \"ja_chat\" (or both)")
    official = _text(entry, "official", where)
    chat = entry.get("chat", [])
    if not isinstance(chat, list) or any(not isinstance(form, str) or not form for form in chat):
        raise GlossaryError(f"{where}: \"chat\" must be a list of non-empty strings")
    if entry.get("ja_chat") and not chat:
        raise GlossaryError(f"{where}: a \"ja_chat\" needs at least one Korean \"chat\" form")
    if official in chat:
        raise GlossaryError(f"{where}: a chat form is the same as the official name {official!r}")
    if not isinstance(entry.get("note", ""), str):
        raise GlossaryError(f"{where}: \"note\" must be a string")
    status = entry.get("status", "confirmed")
    if status not in STATUSES:
        raise GlossaryError(f"{where}: status must be one of {STATUSES}, not {status!r}")
    return Term(_optional(entry, "ja_official", where), _optional(entry, "ja_chat", where), official, tuple(chat),
                _optional(entry, "unless", where), status, entry.get("note", ""))


def load_glossary(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise GlossaryError(f"{path}: glossary not found") from None
    except (OSError, ValueError) as error:
        raise GlossaryError(f"{path}: not a readable JSON file ({error})") from None
    if not isinstance(data, dict):
        raise GlossaryError(f"{path}: needs a JSON object")
    season = _text(data, "season", path)
    doc_version = data.get("doc_version")
    if not isinstance(doc_version, str) or not SEMVER.match(doc_version):
        raise GlossaryError(f"{path}: doc_version must look like 1.0.0")
    required, banned, fixes = [], [], []
    for n, entry in enumerate(data.get("required", [])):
        where = f"{path}: required[{n}]"
        required.append(Required(_pattern(_text(entry, "ja", where), where), _optional(entry, "unless", where), _text(entry, "ko", where)))
    for n, entry in enumerate(data.get("banned", [])):
        where = f"{path}: banned[{n}]"
        banned.append(Banned(_text(entry, "ko", where), _optional(entry, "when", where), entry.get("why", "")))
    for n, entry in enumerate(data.get("fixes", [])):
        where = f"{path}: fixes[{n}]"
        old, new = _text(entry, "old", where), _text(entry, "new", where)
        if old == new:
            raise GlossaryError(f"{where}: old and new are the same, the fix changes nothing")
        fixes.append(Fix(_pattern(_text(entry, "when", where), where), _optional(entry, "unless", where), old, new, entry.get("why", "")))
    terms = tuple(_term(entry, f"{path}: terms[{n}]") for n, entry in enumerate(data.get("terms", [])))
    return Glossary(season, doc_version, tuple(required), tuple(banned), tuple(fixes), terms)


# --- term hints: the glossary as literal ja -> ko entries, matched in a line (the Hy-MT3 Terminology prompt) ------------


class HintEntry(NamedTuple):
    """One literal Japanese form and the Korean a hint gives for it: an official name its official Korean, a players' form
    the first chat form, a `required` name its Korean. `forms` is what the Korean may hold to agree with the hint (every chat
    form of a players' form). A `quiet` entry (an unconfirmed term) covers its span in a line but gives no hint."""
    ja: str
    ko: str
    kind: str  # "official", "chat" or "required"
    forms: Tuple[str, ...]
    quiet: bool


HINT_CAP = 5
_META = set(".^$*+?{}[]()|\\")


def _literals(pattern, where):
    """The literal strings a glossary pattern matches: plain text, `a|b`, `(?:x)` / `(?:x)?` groups and `(?<!x)`
    lookbehinds (dropped: the longest-match rule does their work). Any other syntax raises GlossaryError."""
    pos = 0

    def refuse(why):
        raise GlossaryError(f"{where}: {pattern!r} cannot be matched as literal text ({why}); "
                            "term hints need plain text, a|b, (?:x), (?:x)? or (?<!x)")

    def alternatives():
        nonlocal pos
        options, current = [], [""]
        while pos < len(pattern) and pattern[pos] != ")":
            if pattern[pos] == "|":
                options += current
                current = [""]
                pos += 1
            elif pattern.startswith("(?<!", pos):
                pos += 4
                alternatives()
                close()
            elif pattern.startswith("(?:", pos):
                pos += 3
                inner = alternatives()
                close()
                if pattern.startswith("?", pos):
                    inner, pos = inner + [""], pos + 1
                current = [a + b for a in current for b in inner]
            elif pattern[pos] == "\\":
                if pos + 1 >= len(pattern) or pattern[pos + 1].isalnum():
                    refuse("an escape that is not a punctuation mark")
                current, pos = [a + pattern[pos + 1] for a in current], pos + 2
            elif pattern[pos] in _META:
                refuse(f"{pattern[pos]!r} at {pos}")
            else:
                current, pos = [a + pattern[pos] for a in current], pos + 1
        return options + current

    def close():
        nonlocal pos
        if not pattern.startswith(")", pos):
            refuse("a group that is not closed")
        pos += 1

    found = alternatives()
    if pos != len(pattern):
        refuse(f"a ')' at {pos} without its group")
    if "" in found:
        refuse("it can match nothing")
    return found


def _norm(text):
    return unicodedata.normalize("NFKC", text)


def hint_entries(glossary):
    """The hint dictionary of `glossary`: its terms' official and chat forms and its `required` names as literal entries.

    Not hinted: entries with `unless` and one-character entries (left out), unconfirmed terms (`quiet`: they still cover
    their span, so a name inside them is not hinted either). The Japanese is NFKC-normalised, as the line is for matching.
    """
    entries = {}

    def add(pattern, ko, kind, forms, quiet, where):
        for literal in _literals(pattern.pattern, where):
            ja = _norm(literal)
            if len(ja) < 2:
                continue
            entry = HintEntry(ja, ko, kind, tuple(forms), quiet)
            if entries.setdefault(ja, entry) != entry:
                raise GlossaryError(f"{where}: {ja!r} is also {entries[ja].kind} {entries[ja].ko!r}; a form gives one hint")

    for n, t in enumerate(glossary.terms):
        if t.unless:
            continue
        where, quiet = f"terms[{n}]", t.status != "confirmed"
        if t.ja_official:
            add(t.ja_official, t.official, "official", (t.official,), quiet, where)
        if t.ja_chat:
            add(t.ja_chat, t.chat[0], "chat", t.chat, quiet, where)
    for n, r in enumerate(glossary.required):
        if not r.unless:
            add(r.ja, r.ko, "required", (r.ko,), False, f"required[{n}]")
    return tuple(entries.values())


def match_hints(line, entries, cap=HINT_CAP):
    """The entries found in `line` (NFKC-normalised for matching), as the hints of its prompt, in order of first appearance.

    Longest match first, then leftmost, no overlaps, so an official name wins over the short form inside it; a name found
    twice is one hint. With more than `cap` hints, the `cap` longest (ties: leftmost) are kept.
    """
    text = _norm(line)
    found = []
    for n, entry in enumerate(entries):
        start = text.find(entry.ja)
        while start != -1:
            found.append((-len(entry.ja), start, n))
            start = text.find(entry.ja, start + 1)
    taken, first = [False] * len(text), {}
    for length, start, n in sorted(found):
        end = start - length
        if any(taken[start:end]):
            continue
        taken[start:end] = [True] * (end - start)
        first[n] = min(first.get(n, start), start)
    shown = [(start, n) for n, start in first.items() if not entries[n].quiet]
    if len(shown) > cap:
        shown = sorted(shown, key=lambda s: (-len(entries[s[1]].ja), s[0]))[:cap]
    return tuple(entries[n] for _, n in sorted(shown))


HINT_TABLE_FORMAT = 1


def hint_table(glossary, cap=HINT_CAP):
    """The hint dictionary of `glossary` as the app reads it (stream-contract.md section 0): format, season, document
    version, cap and the entries (ja, ko, kind, quiet) sorted by `ja` code point. `forms` stays here: only the checks use it."""
    entries = sorted(hint_entries(glossary), key=lambda e: e.ja)
    return {
        "format": HINT_TABLE_FORMAT, "glossary_season": glossary.season, "glossary_doc_version": glossary.doc_version, "cap": cap,
        "entries": [{"ja": e.ja, "ko": e.ko, "kind": e.kind, "quiet": e.quiet} for e in entries],
    }


def _blank(text, names):
    for name in sorted(names, key=len, reverse=True):
        text = text.replace(name, " " * len(name))
    return text


def hint_problems(hints, ko, glossary):
    """Why the Korean `ko` disagrees with the `hints` of its line ([] when it agrees), by translation_check's rules: a
    `required` or official hint needs its Korean in `ko` (a longer official name that contains it does not count), a
    players' form needs one of its chat forms outside the official names."""
    officials = [t.official for t in glossary.terms]
    chat_text = _blank(ko, officials)
    found = []
    for h in hints:
        if h.kind == "chat":
            agrees = any(form in chat_text for form in h.forms)
        elif h.kind == "official":
            agrees = h.ko in _blank(ko, [name for name in officials if name != h.ko and h.ko in name])
        else:
            agrees = h.ko in ko
        if not agrees:
            found.append(f"the hint {h.ja!r} -> {' / '.join(h.forms)!r} ({h.kind}) is not in the Korean")
    return found


def doc_version(path):
    """The `**Version:** X.Y.Z` of a guide's header."""
    try:
        with open(path, encoding="utf-8") as f:
            match = VERSION_RX.search(f.read())
    except OSError as error:
        raise GlossaryError(f"{path}: cannot be read ({error})") from None
    if not match:
        raise GlossaryError(f"{path}: no \"**Version:** X.Y.Z\" in the header")
    return match.group(1)


def compare_versions(a, b):
    """-1, 0 or 1 as numbers (1.10.0 is newer than 1.9.0)."""
    left, right = [tuple(int(part) for part in v.split(".")) for v in (a, b)]
    return (left > right) - (left < right)


def file_sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()
