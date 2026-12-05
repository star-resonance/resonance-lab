"""The mechanics of translating chat lines with agents, apart from the agents: choosing the lines, batching them, putting the agents' outputs
together, correcting what is known to go wrong, the term table, the brief, and the guard that a glossary changed in between is noticed.

A season's work, in rounds: round 1 translates every selected line; a later round revises the lines the checks flagged (its input rows carry `prev`,
the earlier Korean). Assembling takes the LATEST round's row per line, applies the deterministic corrections of the glossary (`fixes`) once at the end,
and the checks (`translation_check.py`) run on the result. Pure: no files, no network, no model; `scripts/translate_agents.py` does the I/O.
"""

import collections
import datetime
import re

from glossary import VERSION_RX
from translation_check import (DIGIT_SEPARATOR, DOTS, FULLWIDTH_ALNUM, LENGTHENING, MARK_FORMS, MARKS, SPACE, STAGE, STAGE_NAMES, TILDES,
                               copied_face_letters, face_matches, glued_stages, mark_text)

# What is not translated by default: the maintainer's guild is Korean (guild adverts), the line is not Japanese, or it is the app's placeholder.
DEFAULT_SKIP = ("recruitment/guild", "non_japanese", "other/placeholder")
DROPPED_SECTIONS = ("Changelog", "Observed terms", "Updating for a new season")  # the brief is the rules, not the maintenance of the document

SLOT_ATTACHED = re.compile(r"(@[THD]+\d*)많이")
SLOT_SPACED = re.compile(r"(@[THD]+\d*) 많이")
ARROW_AFTER_SCORE = re.compile(r"(\d[\d,.]*[kKmM]?)\s*이상")
LENGTHENING_RUN = LENGTHENING  # the pattern matches a whole run already
TILDE_RUN = re.compile(f"[{TILDES}]+")
SIGNS_KEPT = "signs kept as in the source"
MARKS_KEPT = "marks kept as in the source"
QUOTES = dict(MARK_FORMS)["「」"]
KEEP = {".": "\ue000", ",": "\ue001"}  # a digit separator, set aside while the marks are rewritten
ASCII_WIDTH = {code: code - 0xFEE0 for code in [*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}  # ０-９ Ａ-Ｚ ａ-ｚ
WIDTH_ASCII = "digits and letters in ASCII"
STAGE_GLUED = "name glued to its stage as in the source"


class AssembleError(Exception):
    """The input cannot be assembled; the message says which line or what to do."""


class StaleBatches(AssembleError):
    """The glossary document is not the version the batches were prepared with."""


# --- the lines and the batches -----------------------------------------------------------------------------------------------


def select_lines(labelled, skip=DEFAULT_SKIP):
    """(input rows, {skipped category: count}) from labelled lines `{original, category, channel}`. The id is the 1-based position in `labelled`,
    so ids do not move when the skip list changes. A skip entry covers its children (`recruitment` skips `recruitment/guild`)."""
    selected, skipped = [], collections.Counter()
    for number, row in enumerate(labelled, 1):
        original, category = row.get("original"), row.get("category")
        if not isinstance(original, str) or not original.strip() or not isinstance(category, str):
            raise AssembleError(f"labelled line {number}: needs `original` and `category`")
        if any(category == s or category.startswith(s + "/") for s in skip):
            skipped[category] += 1
            continue
        selected.append({"i": number, "ch": str(row.get("channel") or "?")[:1].upper(), "cat": category, "ja": original})
    return selected, dict(skipped)


def split_batches(rows, size, prefix):
    """[(name, rows)]: as few batches as hold `size` lines each at most, of even size, in order (`prefix1`, `prefix2`, ...)."""
    if size < 1:
        raise AssembleError(f"batch size must be at least 1, not {size}")
    count = max(1, -(-len(rows) // size))
    base, extra = divmod(len(rows), count)
    batches, start = [], 0
    for n in range(count):
        end = start + base + (n < extra)
        batches.append((f"{prefix}{n + 1}", rows[start:end]))
        start = end
    return batches


# --- the corrections ---------------------------------------------------------------------------------------------------------


def _runs(pattern, text):
    return len(re.findall(pattern, text))


def _sign_table(ja, ko):
    """{character of the Korean: the source's sign} for an exact rewrite (glossary section 2, item 9), or {} when it is not exact.

    A tilde of the Korean the Japanese does not have becomes the one sign the Japanese has (ー or one of 〜 ～ ~) when the Japanese has as many
    runs of it as the Korean has runs of tildes; a half-width ! or ? becomes ！ or ？ when the Japanese has only the full width, as many runs."""
    table = {}
    kinds = [("ー", LENGTHENING_RUN)] if LENGTHENING.search(ja) else []
    kinds += [(t, re.escape(t) + "+") for t in TILDES if t in ja]
    if len(kinds) == 1 and any(t in ko and t not in ja for t in TILDES):
        sign, run = kinds[0]
        if _runs(run, ja) == _runs(TILDE_RUN, ko):
            table.update({t: sign for t in TILDES if t in ko})
    for full, half in MARKS:
        if full in ja and half not in ja and half in ko and _runs(re.escape(full) + "+", ja) == _runs(re.escape(half) + "+", ko):
            table[half] = full
    return {ord(old): new for old, new in table.items() if old != new}


def keep_source_signs(ja, ko):
    """`ko` with the signs of `ja` put back where the agent wrote a tilde or a half-width mark, when that is exact; else `ko` unchanged."""
    return ko.translate(_sign_table(ja, ko))


def _outside_faces(text, rewrite):
    """`rewrite` applied to the parts of `text` outside its faces, with the . or , between two digits set aside."""
    parts, start = [], 0
    for m in face_matches(text) + [None]:
        end = m.start() if m else len(text)
        piece = DIGIT_SEPARATOR.sub(lambda d: KEEP[d.group()], text[start:end])
        parts.append(rewrite(piece).replace(KEEP["."], ".").replace(KEEP[","], ","))
        if m:
            parts.append(m.group())
            start = m.end()
    return "".join(parts)


def _quote_pairs(text):
    """Each pair of straight double quotes as 「 and 」."""
    return re.sub(r'"([^"]*)"', lambda m: "「" + m.group(1) + "」", text)


def _dots_to(runs):
    """A rewrite of a whole text (faces skipped) that turns its runs of two or more dots, in order, into `runs`; a run past them is left."""
    def rewrite(text):
        left = iter(runs)
        return _outside_faces(text, lambda piece: re.sub(r"\.{2,}", lambda m: next(left, m.group()), piece))
    rewrite.whole_text = True
    return rewrite


def _mark_rewrites(ja, ko):
    """The exact rewrites of `ko` that put back the marks of `ja` (glossary section 2, item 9), each a function of a text; [] when none is exact.

    。 from the dots of the Korean when it has as many runs of dots as the Japanese runs of 。 (and the Japanese no . or …, the Korean no
    dot after a Latin letter); 、 from each , when the Korean has as many as the Japanese runs of 、 (the Japanese has no ,); … from each run
    of three or more dots when there are as many runs as the Japanese runs of … and no other dot (the Japanese has no ... and no 。); 「」 from
    2n straight " or n “ and n ” when the Japanese has n 「 and n 」 and no other quote; each run of ･ of the Japanese from the run of two or
    more dots in the same place of the Korean when there are as many runs, the Japanese has no . or … (nor a 。 the Korean lacks: its dots
    could be that) and the Korean no other dot. A mark the Korean already has is left to the check; a ･ of the Japanese stops the 。 rewrite."""
    j, k = mark_text(ja), mark_text(ko)
    rewrites = []
    if ("。" in j and "." not in j and "…" not in j and "･" not in j and "。" not in k and _runs(r"\.+", k) == _runs("。+", j)
            and not re.search(r"[A-Za-z]\.", k)):  # Lv. vs.: an abbreviation's dot is no sentence end
        rewrites.append(lambda t: t.replace(".", "。"))
    if "、" in j and "," not in j and "、" not in k and k.count(",") == _runs("、+", j):
        rewrites.append(lambda t: t.replace(",", "、"))
    if ("…" in j and not DOTS.search(j) and "。" not in j and "…" not in k and _runs(DOTS, k) == _runs("…+", j)
            and "." not in DOTS.sub("", k)):
        rewrites.append(lambda t: DOTS.sub(lambda m: "…" * (len(m.group()) // 3), t))
    middle_dots = re.findall("･+", j)
    if (middle_dots and "･" not in k and "." not in j and "…" not in j and ("。" not in j or "。" in k) and _runs(r"\.{2,}", k) == len(middle_dots)
            and "." not in re.sub(r"\.{2,}", "", k)):
        rewrites.append(_dots_to(middle_dots))
    n = j.count("「")
    if n and j.count("」") == n and not any(q in j for q in QUOTES) and "「" not in k and "」" not in k:
        used = {q for q in QUOTES if q in k}
        if used == {'"'} and k.count('"') == 2 * n:
            rewrites.append(_quote_pairs)
        elif used == {"“", "”"} and k.count("“") == n and k.count("”") == n:
            rewrites.append(lambda t: t.replace("“", "「").replace("”", "」"))
    return rewrites


def _rewritten(text, rewrites):
    for rewrite in rewrites:
        text = rewrite(text) if getattr(rewrite, "whole_text", False) else _outside_faces(text, rewrite)
    return text


def keep_source_marks(ja, ko):
    """`ko` with the marks of `ja` put back where the agent wrote . , ... or a quote, when that is exact; else `ko` unchanged."""
    return _rewritten(ko, _mark_rewrites(ja, ko))


def ascii_width(ja, text):
    """`text` with its full-width digits and Latin letters in ASCII (Ｍ１４ -> M14; ＠ stays), outside its faces and the faces of the source
    whose letters stand outside their brackets (ｍ(_ _)ｍ, ｏｒｚ)."""
    if not FULLWIDTH_ALNUM.search(text):
        return text
    kept = copied_face_letters(ja, text)
    split = re.compile("(" + "|".join(map(re.escape, kept)) + ")") if kept else None

    def rewrite(piece):
        parts = split.split(piece) if split else [piece]
        return "".join(part if part in kept else part.translate(ASCII_WIDTH) for part in parts)

    return _outside_faces(text, rewrite)


def glue_stages(ja, ko):
    """`ko` with the space taken out between a name and its stage where the Japanese glues them and has no spaced form of its own
    (ティナM9 + `티나 M9` -> `티나M9`); else `ko` unchanged."""
    for korean, side in glued_stages(ja, ko):
        name = next(n for n, k in STAGE_NAMES if k == korean)
        if side == "after" and not re.search(f"{name}{SPACE}{STAGE}", ja):
            ko = re.sub(f"{korean}{SPACE}(?={STAGE})", korean, ko)
        elif side == "before" and not re.search(f"{STAGE}{SPACE}{name}", ja):
            ko = re.sub(f"({STAGE}){SPACE}{korean}", lambda m: m.group(1) + korean, ko)
    return ko


def apply_fixes(ja, ko, terms, glossary):
    """(ko, terms, [why of each correction applied]): the glossary's `fixes`, digits and letters in ASCII (`ascii_width`), a name glued to its
    stage as in the source (`glue_stages`), the middle dot of the source kept, an arrow kept as an arrow,
    the signs of the source kept (`keep_source_signs`), then its marks (`keep_source_marks`)."""
    terms, applied = [list(t) for t in terms], []

    def replace(old, new, why):
        nonlocal ko
        if old in ko:
            ko = ko.replace(old, new)
            for term in terms:
                term[1] = term[1].replace(old, new)
            applied.append(why)

    for fix in glossary.fixes:
        if fix.when.search(ja) and not (fix.unless and fix.unless.search(ja)):
            replace(fix.old, fix.new, fix.why)
    for rewrite, why in ((lambda text: ascii_width(ja, text), WIDTH_ASCII), (lambda text: glue_stages(ja, text), STAGE_GLUED)):
        rewritten = rewrite(ko)
        if rewritten != ko:
            ko = rewritten
            for term in terms:
                term[1] = rewrite(term[1])
            applied.append(why)
    if "・" in ja and "･" not in ja and "·" not in ja:  # agents turn the katakana middle dot of a kaomoji or bullet into another dot
        for other in ("･", "·"):
            replace(other, "・", "restored ・ of the source")
    if "↑" in ja and "↑" not in ko and "以上" not in ja:
        arrowed = ARROW_AFTER_SCORE.sub(r"\1↑", ko)
        if arrowed != ko:
            ko = arrowed
            applied.append("↑ kept (was 이상)")
    signs = _sign_table(ja, ko)
    if signs:
        ko = ko.translate(signs)
        for term in terms:
            term[1] = term[1].translate(signs)
        applied.append(SIGNS_KEPT)
    marks = _mark_rewrites(ja, ko)
    if marks:
        ko = _rewritten(ko, marks)
        for term in terms:
            term[1] = _rewritten(term[1], marks)
        applied.append(MARKS_KEPT)
    return ko, terms, applied


def normalise_slot_spacing(rows):
    """`@D 많이` or `@D많이`: the form most of the lines use wins. Changes `translated` in place; returns how many rows changed."""
    spaced = sum(bool(SLOT_SPACED.search(r["translated"])) for r in rows)
    attached = sum(bool(SLOT_ATTACHED.search(r["translated"])) for r in rows)
    if not attached:
        return 0
    changed = 0
    for r in rows:
        text = SLOT_ATTACHED.sub(r"\1 많이", r["translated"]) if spaced >= attached else SLOT_SPACED.sub(r"\1많이", r["translated"])
        if text != r["translated"]:
            r["translated"] = text
            changed += 1
    return changed


# --- putting the rounds together ---------------------------------------------------------------------------------------------


def assemble(inputs, rounds, glossary):
    """(final rows, Counter of corrections applied): `inputs` {i: input row}, `rounds` the outputs of each round in order, the latest round's row
    per line wins (its flag replaces the earlier one)."""
    latest = {}
    for outputs in rounds:
        for r in outputs:
            if r.get("i") in inputs:
                latest[r["i"]] = r
    missing = sorted(set(inputs) - set(latest))
    if missing:
        raise AssembleError(f"not translated by any round: {missing[:30]}{' ...' if len(missing) > 30 else ''} ({len(missing)} lines)")
    rows, applied = [], collections.Counter()
    for i in sorted(inputs):
        source, out = inputs[i], latest[i]
        ko, terms, whys = apply_fixes(source["ja"], out["ko"], out.get("terms", []), glossary)
        applied.update(whys)
        row = {"i": i, "channel": source["ch"], "category": source["cat"], "original": source["ja"], "translated": ko, "terms": terms}
        if out.get("flag"):
            row["flag"] = out["flag"]
        rows.append(row)
    slots = normalise_slot_spacing(rows)
    if slots:
        applied["slot spacing normalised"] = slots
    return rows, applied


# --- the terms ---------------------------------------------------------------------------------------------------------------


def term_table(rows):
    """{Japanese term: {Korean rendering: uses}} from the `terms` of the rows."""
    table = {}
    for r in rows:
        for ja, ko in r.get("terms", []):
            table.setdefault(ja, collections.Counter())[ko] += 1
    return {ja: dict(counts.most_common()) for ja, counts in table.items()}


def multiple_renderings(table):
    """The terms rendered more than one way, the most used first: each is legitimate (say why in the glossary) or a mistake."""
    return [ja for ja, renderings in sorted(table.items(), key=lambda kv: -sum(kv[1].values())) if len(renderings) > 1]


def format_terms_tsv(table):
    lines = ["japanese\tuses\trenderings (count)\tconsistent"]
    for ja, renderings in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
        shown = " | ".join(f"{ko} ({n})" for ko, n in renderings.items())
        lines.append(f"{ja}\t{sum(renderings.values())}\t{shown}\t{'yes' if len(renderings) == 1 else 'NO'}")
    return "\n".join(lines) + "\n"


# --- what the batches were made with -----------------------------------------------------------------------------------------


def require_current(record, current_doc_version):
    """The guard: the glossary document must still be the version the run's batches were prepared with."""
    prepared = record["doc_version"]
    if prepared != current_doc_version:
        raise StaleBatches(f"the batches were prepared with the glossary document {prepared}, but it is {current_doc_version} now: "
                           "prepare them again (or restore the document) so the translations follow one glossary")


def run_record(season, doc_version, glossary_sha1, batch_size, round_no, counts, batches, git_sha):
    return {"season": season, "doc_version": doc_version, "glossary_sha1": glossary_sha1, "batch_size": batch_size, "git_sha": git_sha,
            "counts": counts, "rounds": {str(round_no): list(batches)},
            "prepared": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


def add_round(record, round_no, batches, doc_version):
    """The record with another round added; a round must be prepared with the glossary version the run began with."""
    require_current(record, doc_version)
    return {**record, "rounds": {**record["rounds"], str(round_no): list(batches)}}


# --- the brief -----------------------------------------------------------------------------------------------------------------

OUTPUT_FORMAT = """
## Output (this task)

Translate every input row. Write one JSON object per input row to your output file (UTF-8, one per line, `ensure_ascii` off), the same `i`:

    {"i": 123, "ko": "...", "terms": [["巨塔", "거탑"], ["継", "계속"]], "flag": "only when unsure"}

- `ko`: the Korean translation (a string). No kana, no kanji.
- `terms`: every GAME TERM in the line as [Japanese, the Korean you used]; the Korean string must appear verbatim in `ko`. `[]` when none.
- `flag`: a short English note when the line is garbled, cut off or ambiguous (best reading in `ko`). Never skip a line.
- Each input row also has `ch` (channel W/P/L/B) and `cat` (a category label) as hints for what kind of line it is.
- When you are done, run the check you were given on your output file and fix every problem it lists.
"""

REVISION_FORMAT = """
## This is a revision round

Each input row has `prev`: an earlier Korean translation. For every row read the Japanese yourself, check `prev` against the glossary above, and write the final `ko`.
Apply the glossary exactly. If `prev` was already right, keep it unchanged character for character (do not paraphrase for the sake of it). Fix anything else that is wrong.
"""


def build_brief(doc_text, round_no):
    """The brief for the agents of a round: the glossary document without its maintenance sections (changelog, observed terms, season steps),
    the version it is, and the output format (plus, from round 2, how to treat `prev`)."""
    version = VERSION_RX.search(doc_text)
    sections = re.split(r"(?m)^(?=## )", doc_text)
    kept = [s for s in sections if not s.startswith("## ") or not any(s[3:].startswith(name) for name in DROPPED_SECTIONS)]
    brief = "".join(kept).rstrip() + "\n"
    brief += f"\n(Glossary document version {version.group(1) if version else 'unknown'}.)\n" + OUTPUT_FORMAT
    if round_no >= 2:
        brief += REVISION_FORMAT
    return brief
