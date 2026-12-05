import re

import pytest

import glossary
import translation_assemble as assemble

NO_RULES = glossary.Glossary(season="T", doc_version="1.0.0", required=(), banned=(), fixes=())


def fix(when, old, new, unless=None):
    return glossary.Fix(re.compile(when), re.compile(unless) if unless else None, old, new, "why")


def rules(*fixes):
    return glossary.Glossary(season="T", doc_version="1.0.0", required=(), banned=(), fixes=tuple(fixes))


# --- choosing and batching the lines ---------------------------------------------------------------------------------------


LABELLED = [{"original": f"line{i}", "category": category, "channel": channel} for i, (category, channel) in enumerate([
    ("chat", "PARTY"), ("recruitment/guild", "WORLD"), ("non_japanese", "WORLD"), ("recruitment/party", "WORLD"), ("other/placeholder", "LOCAL")], 1)]


def test_the_lines_to_translate_skip_what_the_maintainer_does_not_want_and_keep_stable_ids():
    selected, skipped = assemble.select_lines(LABELLED)

    assert [r["i"] for r in selected] == [1, 4]  # the position in the labelled file, so the ids survive a change of the skip list
    assert selected[0] == {"i": 1, "ch": "P", "cat": "chat", "ja": "line1"}
    assert skipped == {"recruitment/guild": 1, "non_japanese": 1, "other/placeholder": 1}


def test_a_skip_list_can_be_changed_for_a_run():
    selected, skipped = assemble.select_lines(LABELLED, skip=())

    assert len(selected) == 5 and skipped == {}


def test_a_line_without_text_or_category_is_an_error():
    with pytest.raises(assemble.AssembleError, match="line 2"):
        assemble.select_lines([LABELLED[0], {"category": "chat"}])


def test_batches_are_even_in_size_and_keep_the_order():
    rows = [{"i": n} for n in range(1, 11)]

    batches = assemble.split_batches(rows, 4, "party")

    assert [(name, [r["i"] for r in part]) for name, part in batches] == [
        ("party1", [1, 2, 3, 4]), ("party2", [5, 6, 7]), ("party3", [8, 9, 10])]  # 10 lines, at most 4: three batches of 4, 3, 3


def test_a_batch_size_below_one_is_an_error():
    with pytest.raises(assemble.AssembleError, match="size"):
        assemble.split_batches([{"i": 1}], 0, "b")


# --- the corrections --------------------------------------------------------------------------------------------------------


def test_a_fix_replaces_the_rendering_in_the_text_and_in_the_terms():
    ko, terms, applied = assemble.apply_fixes("ワイプした", "와이프 했다", [["ワイプ", "와이프"]], rules(fix("ワイプ", "와이프", "전멸")))

    assert (ko, terms) == ("전멸 했다", [["ワイプ", "전멸"]]) and applied == ["why"]


def test_a_fix_does_nothing_when_its_condition_is_not_met():
    g = rules(fix("MN", "MN", "NM", unless="NM"))

    assert assemble.apply_fixes("NM MN", "MN", [], g)[0] == "MN"          # the Japanese has NM: unless
    assert assemble.apply_fixes("something", "MN", [], g)[0] == "MN"      # no `when`
    assert assemble.apply_fixes("MN募集", "MN", [], g)[0] == "NM"


def test_the_middle_dot_of_the_source_is_restored_unless_the_source_has_the_other_dots():
    assert assemble.apply_fixes("(・ω・)", "(･ω･)", [], NO_RULES)[0] == "(・ω・)"
    assert assemble.apply_fixes("(･ω･)", "(･ω･)", [], NO_RULES)[0] == "(･ω･)"
    assert assemble.apply_fixes("a・b", "a·b", [], NO_RULES)[0] == "a・b"


def test_an_arrow_of_the_source_stays_an_arrow_not_이상():
    assert assemble.apply_fixes("4500↑ @D2", "4500 이상 @D2", [], NO_RULES)[0] == "4500↑ @D2"
    assert assemble.apply_fixes("4500以上", "4500 이상", [], NO_RULES)[0] == "4500 이상"      # the source said 以上: stays
    assert assemble.apply_fixes("30k↑", "30k 이상", [], NO_RULES)[0] == "30k↑"


def test_the_slot_spacing_follows_the_majority_of_the_lines():
    rows = [{"translated": "@D 많이"}, {"translated": "@D1 많이"}, {"translated": "@T많이"}]

    changed = assemble.normalise_slot_spacing(rows)

    assert changed == 1 and [r["translated"] for r in rows] == ["@D 많이", "@D1 많이", "@T 많이"]


def test_the_slot_spacing_of_a_corpus_without_the_other_form_is_left_alone():
    rows = [{"translated": "@D 많이"}, {"translated": "@H1 많이"}]

    assert assemble.normalise_slot_spacing(rows) == 0


# --- putting the rounds together --------------------------------------------------------------------------------------------


INPUTS = {1: {"i": 1, "ch": "W", "cat": "recruitment/party", "ja": "ワイプ"}, 2: {"i": 2, "ch": "P", "cat": "chat", "ja": "草"}}


def test_the_latest_round_wins_and_the_fixes_run_once_at_the_end():
    round1 = [{"i": 1, "ko": "와이프", "terms": [["ワイプ", "와이프"]]}, {"i": 2, "ko": "ㅋㅋ", "terms": []}]
    round2 = [{"i": 1, "ko": "와이프 났다", "terms": [["ワイプ", "와이프"]], "flag": "check"}]

    rows, applied = assemble.assemble(INPUTS, [round1, round2], rules(fix("ワイプ", "와이프", "전멸")))

    assert [(r["i"], r["translated"]) for r in rows] == [(1, "전멸 났다"), (2, "ㅋㅋ")]
    assert rows[0]["flag"] == "check" and "flag" not in rows[1]
    assert rows[0]["original"] == "ワイプ" and rows[0]["channel"] == "W" and rows[0]["category"] == "recruitment/party"
    assert applied["why"] == 1


def test_a_line_no_round_translated_is_an_error_naming_it():
    with pytest.raises(assemble.AssembleError, match=r"not translated.*2"):
        assemble.assemble(INPUTS, [[{"i": 1, "ko": "전멸", "terms": []}]], NO_RULES)


# --- signs kept as in the source (plan DATA-1d, group G) ---------------------------------------------------------------------


SIGNS = [
    ("ありがとー", "고마워~", "고마워ー"), ("いくよ〜", "가요~", "가요〜"), ("5～10人", "5~10명", "5～10명"), ("ありがとーー", "고마워~~", "고마워ーー"),
    ("ありがとう！", "고마워요!", "고마워요！"), ("本当？！", "정말?!", "정말？！"), ("すごい！！", "대박!!", "대박！！"),
    ("よろしくー、いくよ〜", "잘 부탁해~, 가요~", None),  # two kinds of sign: which tilde is which is not known
    ("ありがとー", "고마워~ 고마워~", None),  # the runs differ
    ("ありがとー", "고마워", None),  # the sign is lost: a revision's work
    ("OK!", "OK!", None), ("やった！OK!", "해냈다! OK!", None),  # a half-width source; both widths in the source
    ("いくよ", "가요~", None), ("いくよ~", "가요~", None),
]


@pytest.mark.parametrize("ja, ko, want", SIGNS)
def test_a_sign_turned_into_a_tilde_or_a_half_width_mark_is_put_back_exactly_or_not_at_all(ja, ko, want):
    assert assemble.keep_source_signs(ja, ko) == (want or ko)


@pytest.mark.parametrize("ja, ko, want", [s for s in SIGNS if s[2]])
def test_keeping_the_signs_is_idempotent_and_its_result_passes_the_check(ja, ko, want):
    import translation_check as check

    assert assemble.keep_source_signs(ja, want) == want
    assert check.check_lines([{"i": 1, "original": ja, "translated": want}], NO_RULES) == []


def test_assemble_keeps_the_signs_in_the_text_and_in_the_terms_and_counts_the_lines():
    inputs = {1: {"i": 1, "ch": "P", "cat": "chat", "ja": "ありがとー"}, 2: {"i": 2, "ch": "P", "cat": "chat", "ja": "本当？"},
              3: {"i": 3, "ch": "P", "cat": "chat", "ja": "草"}}
    outputs = [{"i": 1, "ko": "고마워~", "terms": [["ありがとー", "고마워~"]]}, {"i": 2, "ko": "정말?", "terms": []}, {"i": 3, "ko": "ㅋㅋ", "terms": []}]

    rows, applied = assemble.assemble(inputs, [outputs], NO_RULES)

    assert [r["translated"] for r in rows] == ["고마워ー", "정말？", "ㅋㅋ"]
    assert rows[0]["terms"] == [["ありがとー", "고마워ー"]]
    assert applied["signs kept as in the source"] == 2


# --- the terms --------------------------------------------------------------------------------------------------------------


ROWS = [{"terms": [["継", "계속"], ["火力", "딜"]]}, {"terms": [["継", "계속"], ["火力", "딜러"]]}, {"terms": [["継", "계속"]]}]


def test_the_term_table_counts_every_rendering_and_marks_the_inconsistent_ones():
    table = assemble.term_table(ROWS)

    assert table["継"] == {"계속": 3} and table["火力"] == {"딜": 1, "딜러": 1}
    assert assemble.multiple_renderings(table) == ["火力"]


def test_the_term_tsv_lists_the_most_used_term_first():
    text = assemble.format_terms_tsv(assemble.term_table(ROWS))

    lines = text.splitlines()
    assert lines[0] == "japanese\tuses\trenderings (count)\tconsistent"
    assert lines[1] == "継\t3\t계속 (3)\tyes" and lines[2].startswith("火力\t2\t") and lines[2].endswith("\tNO")


# --- the version guard -------------------------------------------------------------------------------------------------------


def test_batches_prepared_with_the_current_glossary_may_be_assembled():
    assemble.require_current({"doc_version": "1.2.0"}, "1.2.0")


@pytest.mark.parametrize("prepared, now", [("1.0.0", "1.1.0"), ("1.2.0", "1.10.0"), ("2.0.0", "1.9.0")])
def test_a_glossary_that_changed_since_the_batches_were_prepared_refuses_to_assemble(prepared, now):
    with pytest.raises(assemble.StaleBatches, match=rf"{prepared}.*{now}"):
        assemble.require_current({"doc_version": prepared}, now)


def test_the_run_record_names_what_the_batches_were_made_with():
    record = assemble.run_record("S1", "1.0.0", "abc123", batch_size=100, round_no=1, counts={"lines": 5}, batches=["a1"], git_sha="deadbeef")

    assert record["season"] == "S1" and record["doc_version"] == "1.0.0" and record["glossary_sha1"] == "abc123"
    assert record["rounds"] == {"1": ["a1"]} and record["git_sha"] == "deadbeef" and record["counts"] == {"lines": 5}


def test_a_later_round_is_added_to_the_record_and_keeps_the_first():
    first = assemble.run_record("S1", "1.0.0", "abc", batch_size=100, round_no=1, counts={"lines": 5}, batches=["a1"], git_sha="x")

    second = assemble.add_round(first, 2, ["rev1", "rev2"], "1.0.0")

    assert second["rounds"] == {"1": ["a1"], "2": ["rev1", "rev2"]}
    with pytest.raises(assemble.StaleBatches):
        assemble.add_round(first, 2, ["rev1"], "1.1.0")  # a round prepared with another glossary version than the run


# --- the brief the agents get ------------------------------------------------------------------------------------------------


DOC = """# T

**Version:** 1.0.0 · **Season:** S1

## 2. Style rules
Keep numbers.

## 3. Official
트윈 스트라이커

## Updating for a new season
steps

## Changelog
| 1.0.0 | 2026-10-05 | x |

## Observed terms, season 1 (generated, provisional)
| 継 | 218 | 계속 (218) |
"""


def test_the_brief_is_the_document_without_the_maintenance_and_observed_sections_plus_the_output_format():
    brief = assemble.build_brief(DOC, round_no=1)

    assert "트윈 스트라이커" in brief and "Keep numbers." in brief
    assert "Changelog" not in brief and "Observed terms" not in brief and "Updating for a new season" not in brief
    assert '"i"' in brief and '"ko"' in brief and '"terms"' in brief and '"flag"' in brief
    assert "prev" not in brief
    assert "version 1.0.0" in brief.lower()


def test_a_revision_brief_explains_prev():
    brief = assemble.build_brief(DOC, round_no=2)

    assert "prev" in brief and "revision" in brief.lower()


def test_the_output_format_example_uses_the_players_form_of_the_tower():
    assert '["巨塔", "침식 거탑"]' not in assemble.OUTPUT_FORMAT
    assert '["巨塔", "거탑"]' in assemble.OUTPUT_FORMAT


# --- marks kept as in the source (plan DATA-1d A2, group I) -------------------------------------------------------------------


MARKS_KEPT = [
    ("ありがとう。", "고마워요.", "고마워요。"), ("今日は、いくよ", "오늘은, 가요", "오늘은、 가요"), ("えっと…いくよ", "음...가요", "음…가요"),
    ("「いくよ」と言った", '"가요"라고 했다', "「가요」라고 했다"), ("「いくよ」と言った", "“가요”라고 했다", "「가요」라고 했다"),
    ("3.5倍、いくよ", "3.5배, 가요", "3.5배、 가요"),  # the digits' . stays
    ("今日は、いくよ", "오늘은 가요", None),  # nothing to turn back
    ("A、B、C", "A, B", None),  # the runs differ
    ("ええ。…", "네...", None),  # both 。 and …
    ("「あ」", "'아'", None),  # a ' quote
    ("ありがとう。(^.^)", "고마워요 (^.^)", None),  # a . inside a face is the face's
    ("いくよ", "가요.", None),  # no mark in the source
    ("レベル上げ行く。", "Lv. 올리러 가요", None),  # an abbreviation's dot is no sentence end
]


@pytest.mark.parametrize("ja, ko, want", MARKS_KEPT)
def test_a_mark_turned_into_a_dot_comma_or_quote_is_put_back_exactly_or_not_at_all(ja, ko, want):
    assert assemble.keep_source_marks(ja, ko) == (want or ko)


@pytest.mark.parametrize("ja, ko, want", [m for m in MARKS_KEPT if m[2]])
def test_keeping_the_marks_is_idempotent_and_its_result_passes_the_check(ja, ko, want):
    import translation_check as check

    assert assemble.keep_source_marks(ja, want) == want
    assert check.check_lines([{"i": 1, "original": ja, "translated": want}], NO_RULES) == []


def test_a_face_of_the_korean_keeps_its_dot():
    assert assemble.keep_source_marks("ありがとう。(^.^)", "고마워요. (^.^)") == "고마워요。 (^.^)"


def test_the_middle_dot_of_the_source_is_put_back_by_apply_fixes():
    ko, _, applied = assemble.apply_fixes("ネコ・イヌ", "고양이·개", [], NO_RULES)

    assert ko == "고양이・개" and applied == ["restored ・ of the source"]


def test_assemble_keeps_the_marks_in_the_text_and_in_the_terms_and_counts_the_lines():
    inputs = {1: {"i": 1, "ch": "P", "cat": "chat", "ja": "今日は、いくよ"}, 2: {"i": 2, "ch": "P", "cat": "chat", "ja": "ありがとう。"},
              3: {"i": 3, "ch": "P", "cat": "chat", "ja": "ありがとー"}, 4: {"i": 4, "ch": "P", "cat": "chat", "ja": "草"}}
    outputs = [{"i": 1, "ko": "오늘은, 가요", "terms": [["今日は、いくよ", "오늘은, 가요"]]}, {"i": 2, "ko": "고마워요.", "terms": []},
               {"i": 3, "ko": "고마워~", "terms": []}, {"i": 4, "ko": "ㅋㅋ", "terms": []}]

    rows, applied = assemble.assemble(inputs, [outputs], NO_RULES)

    assert [r["translated"] for r in rows] == ["오늘은、 가요", "고마워요。", "고마워ー", "ㅋㅋ"]
    assert rows[0]["terms"] == [["今日は、いくよ", "오늘은、 가요"]]
    assert applied["marks kept as in the source"] == 2 and applied["signs kept as in the source"] == 1


# --- a ー inside a hiragana-spelled word is spelling; ･ is a mark of its own (plan DATA-1e, group I) -----------------------------


@pytest.mark.parametrize("ja, ko, want", [
    ("げーむ", "게~임", None),  # spelling only: no sign, the tilde is not this rule's
    ("げーむしよう、ありがとー", "게임 하자、고마워~", "게임 하자、고마워ー"),  # only the sign's tilde
    ("いきまーす", "갈게요~", "갈게요ー"),
    ("げーむ", "게ー임", None),
])
def test_a_spelling_long_vowel_mark_is_no_sign_to_put_back(ja, ko, want):
    import translation_check as check

    got = assemble.keep_source_signs(ja, ko)
    assert got == (want or ko)
    assert assemble.keep_source_signs(ja, got) == got
    if want:
        assert check.check_lines([{"i": 1, "original": ja, "translated": got}], NO_RULES) == []


HALF_WIDTH_DOTS = [
    ("えっと･･", "음..", "음･･"),
    ("えっと･･･", "음...", "음･･･"),
    ("A･･B･･", "a..b..", "a･･b･･"),
    ("A･･B", "a..b..", None),  # the runs differ
    ("A･･B", "a･･b..", None),  # the Korean already has a ･: left to the check
    ("えっと･･", "Lv.2 음..", None),  # another dot
    ("えっと･･。", "음..", None),  # a 。 is not a dot: which one the dots are is not known
    ("ネコ・イヌ", "고양이..개", None),  # the full-width dot is not this rewrite's
    ("えっと･･(^.^)", "음.. (^.^)", "음･･ (^.^)"),  # a face keeps its dot
]


@pytest.mark.parametrize("ja, ko, want", HALF_WIDTH_DOTS)
def test_dots_for_the_half_width_middle_dot_are_put_back_exactly_or_not_at_all(ja, ko, want):
    import translation_check as check

    got = assemble.keep_source_marks(ja, ko)
    assert got == (want or ko)
    assert assemble.keep_source_marks(ja, got) == got
    if want:
        assert check.check_lines([{"i": 1, "original": ja, "translated": got}], NO_RULES) == []


def test_apply_fixes_keeps_the_half_width_middle_dot_and_still_restores_the_full_width_one():
    assert assemble.apply_fixes("えっと･･", "음..", [], NO_RULES) == ("음･･", [], ["marks kept as in the source"])
    assert assemble.apply_fixes("えっと･･", "음..", [["えっと･･", "음.."]], NO_RULES)[1] == [["えっと･･", "음･･"]]
    ko, _, applied = assemble.apply_fixes("ネコ・イヌ", "고양이･개", [], NO_RULES)
    assert ko == "고양이・개" and applied == ["restored ・ of the source"]


# --- Kade's readings of 2026-12-06 (glossary 2.5.0, plan DATA-1f): the exact rewrites of the shipped season 4 glossary ---------


def _shipped_s4():
    import os

    from config import GLOSSARY_DIR
    return glossary.load_glossary(os.path.join(GLOSSARY_DIR, "s4.json"))


S4 = _shipped_s4()


@pytest.mark.parametrize("ja, ko, fixed", [
    ("銀ナッポ行く", "나뽀・은빛 가요", "은나뽀 가요"), ("金ナッポ行く", "나뽀・금빛 가요", "금나뽀 가요"),  # K
    ("ナイトメア募集", "NM 모집", "나이트메어 모집"), ("ナイトメアは難しい", "NM은 어려워요", "나이트메어는 어려워요"),  # M
    ("メア行く", "NM 가요", "나이트메어 가요"), ("NMナイトメア行く", "NM 가요", "NM 가요"),
    ("ティナM9行く", "침식 티나M9 가요", "티나M9 가요"), ("ナッポM6", "나뽀 M6", "나뽀M6"), ("M6ティナ周回", "M6 티나 돌기", "M6티나 주회"),  # N
    ("ティナ M9", "티나 M9", "티나 M9"), ("ウリボM6", "우리보 M6", "우리보 M6"),
    ("周回行こう", "돌기 가요", "주회 가요"),  # O
    ("Ｍ１４周回", "Ｍ１４ 돌기", "M14 주회"), ("よろしく(＾ｏ＾)Ｄ２", "잘 부탁해(＾ｏ＾)Ｄ２", "잘 부탁해(＾ｏ＾)D2"),
    ("よろしくｍ(_ _)ｍＤ２", "잘 부탁해요ｍ(_ _)ｍＤ２", "잘 부탁해요ｍ(_ _)ｍD2"), ("負けたｏｒｚ", "졌다ｏｒｚ", "졌다ｏｒｚ"),
])
def test_apply_fixes_rewrites_kades_readings_exactly(ja, ko, fixed):
    out, terms, applied = assemble.apply_fixes(ja, ko, [["x", ko]], S4)

    assert out == fixed and terms == [["x", fixed]]
    assert bool(applied) == (fixed != ko)
    assert assemble.apply_fixes(ja, out, [], S4)[0] == out  # idempotent


# --- Faces keep their source letters, the ナッポ spellings (glossary 2.5.1, plan DATA-1f Amendment 1) ------------------------


@pytest.mark.parametrize("ja, ko, fixed", [
    ("かわいい・ｘ・", "귀여워・ｘ・", "귀여워・ｘ・"), ("よろしく(・ｗ・)", "잘 부탁해(・ｗ・)", "잘 부탁해(・ｗ・)"),
    ("いいね('ω')ｂ", "좋아('ω')ｂ", "좋아('ω')ｂ"), ("了解・Д・]ｂ", "알겠어・Д・]ｂ", "알겠어・Д・]ｂ"),
    ("いいね('ω')ｂ Ｄ２", "좋아('ω')ｂ Ｄ２", "좋아('ω')ｂ D2"), ("ティナM１４周回", "티나M１４ 주회", "티나M14 주회"),
    ("かわいい", "귀여워・ｘ・", "귀여워・x・"),  # a face's letter is kept only as the source has it
    ("＠Ｔ・Ｈ・Ｄ募集", "＠Ｔ・Ｈ・Ｄ 모집", "＠T・H・D 모집"),  # a list of slots is no face
    ("金ナポ行く", "나뽀・금빛 가요", "금나뽀 가요"), ("金なっぽ行く", "나뽀・금빛 가요", "금나뽀 가요"),
    ("銀ナポ行く", "나뽀・은빛 가요", "은나뽀 가요"), ("銀なっぽ行く", "나뽀・은빛 가요", "은나뽀 가요"),
    ("金銀ナッポ情報", "나뽀・금빛 나뽀・은빛 정보", "금은나뽀 정보"), ("金ナッポと銀ナッポ", "나뽀・금빛랑 나뽀・은빛", "금나뽀랑 은나뽀"),
])
def test_apply_fixes_keeps_face_letters_and_rewrites_the_nappo_spellings(ja, ko, fixed):
    out, terms, applied = assemble.apply_fixes(ja, ko, [["x", ko]], S4)

    assert out == fixed and terms == [["x", fixed]]
    assert bool(applied) == (fixed != ko)
    assert assemble.apply_fixes(ja, out, [], S4)[0] == out  # idempotent
