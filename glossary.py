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
