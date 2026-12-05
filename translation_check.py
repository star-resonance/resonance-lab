"""Is what the translation agents wrote complete, clean and in line with the glossary? Pure: rows in, a list of problems out (empty = fine).

Two shapes are checked with the same rules. An agent's OUTPUT row is `{i, ko, terms, flag?}` against its INPUT row `{i, ja, ...}`
(`check_output`: also completeness, the `terms` list and the numbers); a FINAL row is `{i, original, translated, flag?}` (`check_lines`).
A line the agent flagged (`flag` = an English note on its doubt) is exempt from the glossary, number, sign, punctuation and kaomoji rules:
the doubt is the report. Only the kana check applies to every line.

Signs stay the source's (glossary section 2, item 9): a lengthening ー after hiragana or kanji (not one spelling a hiragana word), a wave
dash 〜 ～ ~ and ！ ？ ! ? are kept as the Japanese writes them, never turned into ~ or ! (and a ~ in the Korean takes no sign's place). The
marks 。 、 … ・ ･ 「」 stay too, never turned into . , ... · .. or a quote (a . or , between two digits is no mark). A kaomoji is
copied unchanged: kana inside a face copied from the source is not Japanese left, a face of the source that holds kana must be in the Korean
as it is, and a mark inside a face is the face's.

A name glued to a stage in the source (ティナM14, M6ティナ, ナッポM6) stays glued in the Korean (티나M14, M6티나, 나뽀M6): no space is
added; a space of the source may stay. Full-width digits and Latin letters become ASCII in the Korean (Ｍ１４ -> M14; ＠ is no letter
and stays as written); a kaomoji is the face's business (glossary 2.5.0, Kade's readings of 2026-12-06).
"""

import collections
import json
import re

from glossary import Glossary  # noqa: F401  (the type the checks take)

# Kana and kanji. The katakana middle dot (U+30FB) and the long-vowel mark (U+30FC) are punctuation: kaomoji and bullets copy them from the source.
JAPANESE = re.compile("[ぁ-ゟァ-ヺヽ-ヿㇰ-ㇿ一-鿿]")
FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
SHOWN = 30  # ids listed in one "missing" line

# A run of ー after hiragana (small kana too) or kanji, judged by what follows the whole run: a sign when no hiragana follows, or when the next
# is す い ん (the stretched いきまーす はーい うーん); any other hiragana after it makes it the spelling of a hiragana word (げーむ, ひーらーさん),
# which the Korean need not carry. Inside a katakana word it is no sign.
LENGTHENING = re.compile("(?<=[ぁ-ゟ一-鿿])ー+(?!ー)(?:(?![ぁ-ゟ])|(?=[すいん]))")
TILDES = "〜～~"  # U+301C, U+FF5E, U+007E: three different signs
MARKS = (("！", "!"), ("？", "?"))  # (full width, half width)
# The marks of the Japanese that stay as they are (glossary section 2, item 9), each with the forms agents turn it into.
MARK_FORMS = (("、", (",",)), ("。", (".",)), ("…", ("...",)), ("・", ("·", "･")), ("･", ("·", "・", "..")), ("「」", ('"', "'", "“", "”", "‘", "’", "『", "』")))
DIGIT_SEPARATOR = re.compile(r"(?<=\d)[.,](?=\d)")  # 3.5, 1,000: no mark
DOTS = re.compile(r"\.{3,}")
KAOMOJI = re.compile(r"[ヽヾ]?[(（][^\s()（）]{2,15}[)）][ノﾉｼ]?")
KANJI = re.compile("[一-鿿]")
# A name that is written glued to a stage (`M` and a number), and its Korean (glossary section 2a, 2.5.0).
STAGE_NAMES = (("ティナ", "티나"), ("ナッポ", "나뽀"))
STAGE = "[MＭ][0-9０-９]+"
SPACE = "[ 　]+"
FULLWIDTH_ALNUM = re.compile("[０-９Ａ-Ｚａ-ｚ]")
# The letters of a face that `face_matches` does not cover: outside the brackets (ｍ(_ _)ｍ, ｏｒｚ), between two middle dots
# (・ｘ・, with or without brackets; no Latin letter or digit next to the dots, so a slot list Ｔ・Ｈ・Ｄ is still ASCII) and a thumbs-up right after a face's closing bracket (('ω')ｂ, ・Д・]ｂ): one letter, with no letter or
# digit before the bracket or after the letter (so the slot of (＾ｏ＾)Ｄ２ is still ASCII).
FACE_LETTERS = re.compile(r"ｍ[(（][^()（）]{1,15}[)）]ｍ|ｏｒｚ|ＯＲＺ|ＯＴＬ|ｏｔｌ|(?<![0-9A-Za-z０-９Ａ-Ｚａ-ｚ])[・･][ａ-ｚＡ-Ｚ][・･](?![0-9A-Za-z０-９Ａ-Ｚａ-ｚ])|(?<!\w)[)）\]］][ａ-ｚＡ-Ｚ](?!\w)")
NOT_A_FACE_SYMBOL = re.compile("[A-Za-z0-9０-９Ａ-Ｚａ-ｚ가-힣ぁ-ゟァ-ヺーｦ-ﾟ、。，．！？…・()（）ヽヾノﾉｼ]")


def read_jsonl(path):
    """(rows, problems): the JSON objects of a UTF-8 JSONL file; blank lines are skipped, a line that is not an object is a problem naming it."""
    rows, problems = [], []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as error:
        return [], [f"{path}: cannot be read ({error})"]
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError:
            problems.append(f"line {number}: not valid JSON")
            continue
        if not isinstance(value, dict):
            problems.append(f"line {number}: not a JSON object")
            continue
        rows.append(value)
    return rows, problems


def japanese_left(text):
    return JAPANESE.search(text) is not None


def _blank(text, pattern_or_strings):
    """`text` with each match (a compiled pattern) or each string (a list, longest first) replaced by as many spaces."""
    if hasattr(pattern_or_strings, "sub"):
        return pattern_or_strings.sub(lambda m: " " * len(m.group()), text)
    for s in sorted(pattern_or_strings, key=len, reverse=True):
        text = text.replace(s, " " * len(s))
    return text


def face_matches(text):
    """The kaomoji of `text` as matches: a bracket group of 2 to 15 characters without spaces or kanji (a kanji makes it a comment) holding at
    least 2 symbols (characters that are no letter, digit, kana, Hangeul or ordinary punctuation), with an optional ヽ ヾ before and ノ ﾉ ｼ after."""
    return [m for m in KAOMOJI.finditer(text) if not KANJI.search(m.group()) and len(NOT_A_FACE_SYMBOL.sub("", m.group())) >= 2]


def faces(text):
    """The kaomoji of `text` (`face_matches`) as strings."""
    return [m.group() for m in face_matches(text)]


def _sign_problems(i, ja, ko):
    """The lengthening mark and the wave dashes of the Japanese are in the Korean, and the Korean has no wave dash the Japanese has not."""
    kinds = (["ー"] if LENGTHENING.search(ja) else []) + [t for t in TILDES if t in ja]
    if not kinds:
        return []
    missing = "".join(k for k in kinds if k not in ko)
    added = "".join(t for t in TILDES if t in ko and t not in ja)
    if not (missing or added):
        return []
    said = ", ".join(part for part in (missing and f"missing {missing}", added and f"added {added}") if part)
    return [f"i={i}: sign mismatch (keep the signs of the Japanese, {''.join(kinds)}): {said}, in {ja[:40]!r} -> {ko[:50]!r}"]


def _punctuation_problems(i, ja, ko):
    """！ and ？ keep the width of the Japanese: a mark of the source is in the Korean, and the other width only if the source has it too."""
    missing, added = [], []
    for marks in MARKS:
        missing += [m for m in marks if m in ja and m not in ko]
        added += [m for m in marks if m in ko and m not in ja and any(other in ja for other in marks)]
    if not (missing or added):
        return []
    said = ", ".join(part for part in (missing and f"missing {''.join(missing)}", added and f"added {''.join(added)}") if part)
    return [f"i={i}: punctuation mismatch (keep the width of the Japanese marks): {said}, in {ja[:40]!r} -> {ko[:50]!r}"]


def mark_text(text):
    """`text` without its faces and the . or , between two digits, for the marks rule."""
    return DIGIT_SEPARATOR.sub(" ", _blank(text, faces(text)))


def _has_form(form, text):
    return bool(DOTS.search(text)) if form == "..." else form in text


def _marks_problems(i, ja, ko):
    """Each mark of the Japanese (、 。 … ・ ･ 「 」) is in the Korean, and the Korean has not turned it into a form the Japanese has not."""
    ja_text, ko_text = mark_text(ja), mark_text(ko)
    missing, added = [], []
    for marks, forms in MARK_FORMS:
        if not any(m in ja_text for m in marks):
            continue
        missing += [m for m in marks if m in ja_text and m not in ko_text]
        added += [f for f in forms if _has_form(f, ko_text) and not _has_form(f, ja_text)]
    if not (missing or added):
        return []
    said = ", ".join(part for part in (missing and f"missing {''.join(missing)}", added and f"added {''.join(added)}") if part)
    return [f"i={i}: marks mismatch (keep the marks of the Japanese): {said}, in {ja[:40]!r} -> {ko[:50]!r}"]


def glued_stages(ja, ko):
    """[(the Korean name, "before" or "after": the side of the name the stage is on)]: each place where the Japanese glues a name to a stage and the Korean
    puts more spaces between them than the Japanese does (a space of the source may stay)."""
    found = []
    for name, korean in STAGE_NAMES:
        for side, glued, spaced, ko_spaced in (
                ("after", f"{name}(?={STAGE})", f"{name}{SPACE}(?={STAGE})", f"{korean}{SPACE}(?={STAGE})"),
                ("before", f"{STAGE}{name}", f"{STAGE}{SPACE}{name}", f"{STAGE}{SPACE}{korean}")):
            if re.search(glued, ja) and len(re.findall(ko_spaced, ko)) > len(re.findall(spaced, ja)):
                found.append((korean, side))
    return found


def _stage_problems(i, ja, ko):
    """A name glued to a stage in the Japanese is glued in the Korean too (ティナM14 -> 티나M14, M6ティナ -> M6티나)."""
    return [f"i={i}: '{korean}' is glued to the stage {side} it in the Japanese, the Korean adds a space: "
            f"{ja[:40]!r} -> {ko[:50]!r}" for korean, side in glued_stages(ja, ko)]


def face_spans(ja, ko):
    """The (start, end) spans of `ko` that keep their own width: its faces (`face_matches`), and the face letters (`FACE_LETTERS`) the
    source has as they are."""
    return ([m.span() for m in face_matches(ko)]
            + [m.span() for m in FACE_LETTERS.finditer(ko) if m.group() in ja])


def _width_problems(i, ja, ko):
    """The Korean writes digits and Latin letters in ASCII (Ｍ１４ -> M14); a face keeps its own characters, and so do the letters of a
    face of the source that stand outside its brackets, between its middle dots or right after it (`face_spans`)."""
    kept = {n for start, end in face_spans(ja, ko) for n in range(start, end)}
    wide = sorted({c for n, c in enumerate(ko) if n not in kept and FULLWIDTH_ALNUM.match(c)})
    if not wide:
        return []
    return [f"i={i}: full-width {''.join(wide)} in the Korean (digits and Latin letters are written in ASCII): {ja[:40]!r} -> {ko[:50]!r}"]


def _register_problems(i, ja, ko, terms):
    """A full official Japanese name needs the official Korean name, a players' short form the Korean chat form (guide section 2a).

    The chat forms are searched in the Japanese without its official names (威咲型 is not also a 威咲), and in the Korean without its official
    names (숲의 심판 계열 is not also a 심판). The other register's form is a "register mismatch"; neither form is a missing name.
    """
    ja_chat_text, ko_chat_text = ja, _blank(ko, [t.official for t in terms])
    for t in terms:
        if t.ja_official:
            ja_chat_text = _blank(ja_chat_text, t.ja_official)
    found = []
    for t in terms:
        if t.unless and t.unless.search(ja):
            continue
        said = f"{ja[:40]!r} -> {ko[:50]!r}"
        chat_in_ko = [form for form in t.chat if form in ko_chat_text]
        # a longer official name that contains this one (침식・거탑 유적 holds 거탑 유적) does not stand in for it
        ko_official_text = _blank(ko, [other.official for other in terms if other.official != t.official and t.official in other.official])
        if t.ja_official and t.ja_official.search(ja) and t.official not in ko_official_text:
            if chat_in_ko:
                found.append(f"i={i}: register mismatch: the Japanese has the official name {t.ja_official.pattern!r}, so the Korean needs "
                             f"'{t.official}', not the players' form '{chat_in_ko[0]}': {said}")
            else:
                found.append(f"i={i}: the Japanese has {t.ja_official.pattern!r} but the Korean has no '{t.official}': {said}")
        if t.ja_chat and t.ja_chat.search(ja_chat_text) and not chat_in_ko:
            forms = " / ".join(f"'{form}'" for form in t.chat)
            if t.official in ko:
                found.append(f"i={i}: register mismatch: the Japanese has the players' form {t.ja_chat.pattern!r}, so the Korean needs {forms}, "
                             f"not the official name '{t.official}': {said}")
            else:
                found.append(f"i={i}: the Japanese has {t.ja_chat.pattern!r} but the Korean has no {forms}: {said}")
    return found


def _glossary_problems(i, ja, ko, flagged, glossary):
    found = []
    if japanese_left(_blank(ko, [face for face in faces(ko) if face in ja])):  # a face copied from the source may hold kana
        found.append(f"i={i}: Japanese characters left in the Korean: {ko[:70]!r}")
    for rule in glossary.required:
        if rule.ja.search(ja) and not (rule.unless and rule.unless.search(ja)) and rule.ko not in ko and not flagged:
            found.append(f"i={i}: the Japanese has {rule.ja.pattern!r} but the Korean has no '{rule.ko}': {ja[:40]!r} -> {ko[:50]!r}")
    if not flagged:
        found += _register_problems(i, ja, ko, glossary.terms)
        found += _sign_problems(i, ja, ko) + _punctuation_problems(i, ja, ko) + _marks_problems(i, ja, ko)
        found += _stage_problems(i, ja, ko) + _width_problems(i, ja, ko)
        found += [f"i={i}: kaomoji changed: {face!r} of the Japanese is not in the Korean as it is: {ko[:50]!r}"
                  for face in faces(ja) if japanese_left(face) and face not in ko]
    for rule in glossary.banned:
        if rule.ko in ko and (rule.when is None or rule.when.search(ja)):
            found.append(f"i={i}: contains '{rule.ko}' ({rule.why}): {ko[:60]!r}")
    return found


def check_lines(rows, glossary):
    """Problems of final rows `{i, original, translated, flag?}`: Japanese left, required names missing, a term in the wrong register,
    banned renderings, a sign or mark not kept as in the source, a kaomoji changed."""
    found = []
    for r in rows:
        found += _glossary_problems(r["i"], r["original"], r["translated"], bool(r.get("flag")), glossary)
    return found


def check_output(inputs, outputs, glossary):
    """Problems of an agent's output rows against `inputs` ({i: input row with `ja`}): completeness first, then each row."""
    found, got = [], {}
    for r in outputs:
        i = r.get("i")
        if i in got:
            found.append(f"i={i}: duplicated")
            continue
        got[i] = r
    missing, unknown = sorted(set(inputs) - set(got)), sorted(i for i in got if i not in inputs)
    if missing:
        found.append(f"missing i: {missing[:SHOWN]}{' ...' if len(missing) > SHOWN else ''} ({len(missing)} total)")
    if unknown:
        found.append(f"unknown i: {unknown[:SHOWN]}")
    for i, r in sorted((i, r) for i, r in got.items() if i in inputs):
        ko = r.get("ko")
        if not isinstance(ko, str) or not ko.strip():
            found.append(f"i={i}: needs a non-empty string ko")
            continue
        ja, flagged = inputs[i]["ja"], bool(r.get("flag"))
        found += _glossary_problems(i, ja, ko, flagged, glossary)
        terms = r.get("terms", [])
        if not isinstance(terms, list) or any(not (isinstance(t, list) and len(t) == 2 and all(isinstance(x, str) for x in t)) for t in terms):
            found.append(f"i={i}: terms must be a list of [ja, ko] pairs")
        else:
            found += [f"i={i}: term {ko_term!r} is not verbatim in ko" for _, ko_term in terms if ko_term not in ko]
        # a digit of the Japanese gone from the Korean (the Korean may add digits for kanji numerals)
        lost = collections.Counter(re.findall(r"\d+", ja.translate(FULLWIDTH_DIGITS))) - collections.Counter(re.findall(r"\d+", ko.translate(FULLWIDTH_DIGITS)))
        if lost and not flagged:
            found.append(f"i={i}: the Korean lost number(s) {sorted(lost.elements())} of the Japanese and has no flag: {ja[:40]!r} -> {ko[:40]!r}")
    return found
