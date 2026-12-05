import json
import re

import pytest

import glossary
import translation_check as check

GLOSSARY = glossary.Glossary(
    season="T", doc_version="1.0.0",
    required=(glossary.Required(re.compile("墓"), None, "저주받은 무덤"),
              glossary.Required(re.compile("継"), re.compile("継続"), "계속")),
    banned=(glossary.Banned("와이프", None, "wife"), glossary.Banned("이지만", re.compile("イージー"), "although")),
    fixes=())


def inputs(*pairs):
    return {i: {"i": i, "ja": ja} for i, ja in pairs}


def row(i, ko, terms=(), **extra):
    return {"i": i, "ko": ko, "terms": [list(t) for t in terms], **extra}


def problems(want, got):
    return check.check_output(want, got, GLOSSARY)


# --- a clean output ----------------------------------------------------------------------------------------------------------


def test_a_complete_clean_output_has_no_problems():
    want = inputs((1, "墓M6 5周 ＠D2"), (2, "おつかれさまでした"))

    got = [row(1, "저주받은 무덤 M6 5회 @D2", [("墓", "저주받은 무덤")]), row(2, "수고하셨습니다")]

    assert problems(want, got) == []


# --- completeness ----------------------------------------------------------------------------------------------------------


def test_a_missing_a_duplicate_and_an_unknown_id_are_each_reported():
    want = inputs((1, "a"), (2, "b"), (3, "c"))

    found = problems(want, [row(1, "가"), row(1, "나"), row(9, "다")])

    assert any("missing" in p and "2" in p and "3" in p for p in found)
    assert any("i=1" in p and "duplicated" in p for p in found)
    assert any("unknown" in p and "9" in p for p in found)


@pytest.mark.parametrize("bad", [row(1, ""), row(1, "   "), {"i": 1}, {"i": 1, "ko": 5}])
def test_a_row_needs_a_non_empty_text(bad):
    assert any("i=1" in p and "ko" in p for p in problems(inputs((1, "a")), [bad]))


# --- Japanese left ---------------------------------------------------------------------------------------------------------


def test_kana_and_kanji_left_in_the_korean_are_reported():
    found = problems(inputs((1, "あ")), [row(1, "안녕 こんにちは")])

    assert any("Japanese" in p for p in found)
    assert any("Japanese" in p for p in problems(inputs((1, "あ")), [row(1, "개척 開拓")]))


def test_the_katakana_middle_dot_and_the_long_vowel_mark_of_a_kaomoji_are_not_japanese():
    assert problems(inputs((1, "(・ω・)ー")), [row(1, "(・ω・)ー")]) == []


# --- terms ------------------------------------------------------------------------------------------------------------------


def test_terms_are_pairs_and_the_korean_of_each_is_in_the_text():
    want = inputs((1, "墓"))

    assert any("pairs" in p for p in problems(want, [{"i": 1, "ko": "저주받은 무덤", "terms": ["墓"]}]))
    assert any("verbatim" in p for p in problems(want, [row(1, "저주받은 무덤", [("墓", "묘지")])]))
    assert problems(want, [row(1, "저주받은 무덤", [("墓", "저주받은 무덤")])]) == []


# --- numbers ----------------------------------------------------------------------------------------------------------------


def test_a_number_of_the_japanese_missing_from_the_korean_is_reported_unless_flagged():
    want = inputs((1, "５周 20ch"))

    assert any("number" in p for p in problems(want, [row(1, "5회")]))
    assert problems(want, [row(1, "5회", flag="the channel is unclear")]) == []
    assert problems(want, [row(1, "5회 20채널")]) == []


def test_digits_the_korean_adds_for_a_kanji_numeral_are_fine():
    assert problems(inputs((1, "三種")), [row(1, "3종")]) == []


# --- the glossary -----------------------------------------------------------------------------------------------------------


def test_a_required_name_missing_from_the_korean_is_reported_unless_flagged():
    want = inputs((1, "墓M6"))

    assert any("저주받은 무덤" in p for p in problems(want, [row(1, "무덤 M6")]))
    assert problems(want, [row(1, "무덤 M6", flag="unsure")]) == []


def test_an_unless_pattern_exempts_a_longer_term():
    want = inputs((1, "継NM"), (2, "継続します"))

    assert any("계속" in p and "i=1" in p for p in problems(want, [row(1, "NM"), row(2, "이어서 해요")]))
    assert problems(want, [row(1, "계속 NM"), row(2, "이어서 해요")]) == []


def test_a_banned_rendering_is_reported_and_a_when_pattern_limits_it():
    want = inputs((1, "ワイプ"), (2, "イージーのみ"), (3, "それだけ"))

    assert any("와이프" in p for p in problems(want, [row(1, "와이프"), row(2, "이지 난이도만"), row(3, "그것만")]))
    assert any("이지만" in p and "i=2" in p for p in problems(want, [row(1, "전멸"), row(2, "이지만"), row(3, "그것만")]))
    assert problems(want, [row(1, "전멸"), row(2, "이지 난이도만"), row(3, "해보지만 어렵네")]) == []  # 이지만 inside other words, no イージー: allowed


# --- the final lines ---------------------------------------------------------------------------------------------------------


def test_final_lines_get_the_glossary_and_japanese_checks_by_their_own_field_names():
    rows = [{"i": 1, "original": "墓", "translated": "무덤"}, {"i": 2, "original": "ワイプ", "translated": "와이프"},
            {"i": 3, "original": "あ", "translated": "あ"}, {"i": 4, "original": "墓", "translated": "무덤", "flag": "unsure"}]

    found = check.check_lines(rows, GLOSSARY)

    assert [p.split(":")[0] for p in found if "i=1" in p or "i=2" in p or "i=3" in p or "i=4" in p] == ["i=1", "i=2", "i=3"]


# --- reading ---------------------------------------------------------------------------------------------------------------


def test_reading_a_jsonl_skips_blank_lines_and_names_a_damaged_one(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text('{"i": 1, "ko": "가"}\n\n{not json\n[1, 2]\n', encoding="utf-8")

    rows, found = check.read_jsonl(str(path))

    assert rows == [{"i": 1, "ko": "가"}]
    assert any("line 3" in p for p in found) and any("line 4" in p for p in found)


def test_reading_a_missing_file_is_a_problem_not_a_crash(tmp_path):
    rows, found = check.read_jsonl(str(tmp_path / "none.jsonl"))

    assert rows == [] and "none.jsonl" in found[0]


def test_the_reader_decodes_utf8_whatever_the_platform(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_bytes((json.dumps({"i": 1, "ko": "한국어"}, ensure_ascii=False) + "\n").encode("utf-8"))

    assert check.read_jsonl(str(path))[0][0]["ko"] == "한국어"


# --- the register: the official name for a full Japanese name, the chat form for a short one -----------------------------------


def term(ja_official, ja_chat, official, chat, unless=None):
    return glossary.Term(re.compile(ja_official) if ja_official else None, re.compile(ja_chat) if ja_chat else None, official, tuple(chat),
                         re.compile(unless) if unless else None, "confirmed", "")


REGISTER = glossary.Glossary(
    season="T", doc_version="1.0.0", required=(), banned=(), fixes=(),
    terms=(term("威咲型", "威咲|イサキ", "숲의 심판 계열", ["심판"]),
           term("鷹弓型", "鷹弓", "맹금 조련사 계열", ["매활", "매궁"]),
           term("蝕・巨塔の遺跡", "巨塔", "침식・거탑 유적", ["거탑"]),
           term(None, "月影", "월광의 낫 계열", ["월광"], unless="月影の"),
           # the dungeon and monster entries as configs/glossary/s3.json and s4.json ship them
           term("呪われし煌墓", "墓", "저주받은 무덤", ["무덤"]),
           term(None, "プレデター", "포식 거미게", ["거미게", "포식"]),
           term("霧海の猟場", "霧海", "안개 속 사냥터", ["사냥터", "안개"]),
           term("極限空間", "極限", "극한공간", ["극한"])))


def register(ja, ko, **extra):
    return check.check_output(inputs((1, ja)), [row(1, ko, **extra)], REGISTER)


def test_a_chat_form_in_the_japanese_takes_the_korean_chat_form():
    assert register("威咲どこ？", "심판 어디？") == []


def test_the_official_name_for_a_chat_form_is_a_register_mismatch():
    found = register("威咲どこ？", "숲의 심판 계열 어디？")

    assert len(found) == 1 and "i=1" in found[0] and "register mismatch" in found[0]
    assert "숲의 심판 계열" in found[0] and "심판" in found[0]


def test_an_official_name_in_the_japanese_takes_the_korean_official_name():
    assert register("威咲型が好き", "숲의 심판 계열이 좋아") == []


def test_the_chat_form_for_an_official_name_is_a_register_mismatch():
    found = register("威咲型が好き", "심판이 좋아")

    assert len(found) == 1 and "register mismatch" in found[0] and "숲의 심판 계열" in found[0]


def test_neither_form_is_the_plain_missing_name_problem():
    found = register("威咲型が好き", "좋아")

    assert len(found) == 1 and "no '숲의 심판 계열'" in found[0] and "register" not in found[0]


def test_both_registers_in_one_line_need_both_forms():
    assert register("威咲型と威咲", "숲의 심판 계열이랑 심판") == []
    assert len(register("威咲型と威咲", "숲의 심판 계열이랑 숲의 심판 계열")) == 1


def test_every_chat_form_of_an_entry_is_accepted():
    assert register("イサキ募集", "심판") == []
    assert register("鷹弓どこ", "매궁 어디") == []


def test_a_chat_form_inside_the_official_japanese_name_asks_for_no_chat_form():
    assert register("蝕・巨塔の遺跡M6", "침식・거탑 유적 M6") == []
    assert ["register mismatch" in p for p in register("巨塔M6", "침식・거탑 유적 M6")] == [True]
    assert register("巨塔M6", "거탑 M6") == []


def test_a_flagged_line_is_exempt_from_the_register():
    assert register("威咲どこ？", "숲의 심판 계열 어디？", flag="unsure") == []


def test_an_unless_pattern_exempts_a_term():
    assert register("月影の話", "그 이야기") == []
    assert len(register("月影いる？", "있어？")) == 1


def test_final_lines_get_the_same_register_check():
    rows = [{"i": 1, "original": "威咲どこ？", "translated": "숲의 심판 계열 어디？"}, {"i": 2, "original": "威咲型が好き", "translated": "심판이 좋아"},
            {"i": 3, "original": "威咲どこ？", "translated": "심판 어디？"}, {"i": 4, "original": "威咲型が好き", "translated": "숲의 심판 계열이 좋아"}]

    found = check.check_lines(rows, REGISTER)

    assert [p.split(":")[0] for p in found] == ["i=1", "i=2"] and all("register mismatch" in p for p in found)


@pytest.mark.parametrize("ja, ko, mismatch", [
    ("墓M6", "무덤 M6", False), ("墓M6", "저주받은 무덤 M6", True),
    ("呪われし煌墓M6", "저주받은 무덤 M6", False), ("呪われし煌墓M6", "무덤 M6", True),
    ("プレデター出た", "거미게 나왔다", False), ("プレデター出た", "포식 거미게 나왔다", True),
    ("霧海行く", "사냥터 간다", False), ("霧海行く", "안개 간다", False),
    ("極限空間M6", "극한공간 M6", False), ("極限M6", "극한 M6", False), ("極限M6", "극한공간 M6", True),
])
def test_dungeon_and_monster_short_forms_follow_the_register(ja, ko, mismatch):
    found = register(ja, ko)

    assert ([len(found), all("register mismatch" in p for p in found)] == [1, True]) if mismatch else found == []


def test_a_longer_official_name_does_not_stand_in_for_a_shorter_one_it_contains():
    g = REGISTER._replace(terms=REGISTER.terms + (term("(?<!蝕・)巨塔の遺跡", None, "거탑 유적", ["거탑"]),))

    assert len(check.check_output(inputs((1, "巨塔の遺跡M6")), [row(1, "침식・거탑 유적 M6")], g)) == 1
    assert check.check_output(inputs((1, "巨塔の遺跡M6")), [row(1, "거탑 유적 M6")], g) == []


# --- signs stay the source's: ー 〜 ～ ~ (plan DATA-1d, group A) --------------------------------------------------------------


def one(ja, ko, **extra):
    return problems(inputs((1, ja)), [row(1, ko, **extra)])


@pytest.mark.parametrize("ja, ko, bad", [
    ("ありがとー", "고마워ー", False), ("ありがとー", "고마워~", True), ("ありがとー", "고마워", True),
    ("いくよ〜", "가요〜", False), ("いくよ〜", "가요~", True), ("いくよ〜", "가요～", True),
    ("5～10人", "5～10명", False), ("5～10人", "5~10명", True),
    ("いくよ~", "가요~", False), ("いくよ~", "가요〜", True),
])
def test_a_lengthening_mark_or_wave_dash_keeps_the_sign_of_the_source(ja, ko, bad):
    found = one(ja, ko)

    if bad:
        assert len(found) == 1 and found[0].startswith("i=1:") and "sign mismatch" in found[0]
    else:
        assert found == []


def test_a_sign_turned_into_a_tilde_names_both_signs():
    (found,) = one("ありがとー", "고마워~")

    assert "ー" in found and "~" in found


@pytest.mark.parametrize("ja, ko", [("サポーターです", "서포터예요"), ("ヒーラーお願い", "힐러 부탁")])
def test_the_long_vowel_mark_inside_a_katakana_word_is_no_sign(ja, ko):
    assert one(ja, ko) == []


@pytest.mark.parametrize("text, matches", [
    ("ねー", True), ("了解ー", True), ("っー", True), ("ぁー", True),
    ("ねーー", True), ("ねー！", True), ("ねーA", True), ("ねー、", True), ("ねーバグ", True), ("もみじー前", True),
    ("いきまーす", True), ("はーい", True), ("うーん", True),
    ("ケー", False), ("ッー", False), ("ツッー", False), ("Aー", False), ("1ー", False), ("ねｰ", False),
    ("げーむ", False), ("げーーむ", False), ("ひーらーさん", False), ("あっとまーく", False), ("おっけーです", False),
    ("ありがとーございます", False),
])
def test_a_lengthening_mark_follows_a_hiragana_or_a_kanji(text, matches):
    assert bool(check.LENGTHENING.search(text)) == matches


@pytest.mark.parametrize("ko, missing", [("잘 부탁해ー、가요〜", None), ("잘 부탁해ー、가요~", "〜"), ("잘 부탁해~、가요〜", "ー"),
                                         ("잘 부탁해~、가요~", "ー〜")])
def test_two_kinds_of_sign_in_a_line_give_one_problem_naming_what_is_missing(ko, missing):
    found = one("よろしくー、いくよ〜", ko)

    if missing is None:
        assert found == []
    else:
        assert len(found) == 1 and f"missing {missing}," in found[0]


def test_a_tilde_added_where_the_source_has_no_sign_is_not_this_rule():
    assert one("いくよ", "가요~") == []


def test_a_flagged_line_is_exempt_from_the_sign_rule():
    assert one("ありがとー", "고마워~", flag="unsure") == []
    assert len(one("ありがとー", "고마워~")) == 1


# --- ！ and ？ keep their width (group B) --------------------------------------------------------------------------------------


@pytest.mark.parametrize("ja, ko, bad", [
    ("ありがとう！", "고마워요！", False), ("ありがとう！", "고마워요!", True),
    ("本当？", "정말？", False), ("本当？", "정말?", True),
    ("いくよ！？", "가요！？", False), ("いくよ！？", "가요!?", True),
    ("すごい！！", "대박！！", False), ("すごい！！", "대박!!", True),
    ("OK!", "OK!", False), ("OK!", "OK！", True), ("OK!", "좋아", True), ("いくよ", "가요!", False),
    ("やった！OK!", "해냈다！ OK!", False), ("やった！OK!", "해냈다! OK!", True),
])
def test_an_exclamation_or_question_mark_keeps_the_width_of_the_source(ja, ko, bad):
    found = one(ja, ko)

    if bad:
        assert len(found) == 1 and found[0].startswith("i=1:") and "punctuation mismatch" in found[0]
    else:
        assert found == []


def test_a_punctuation_mismatch_names_the_source_mark_and_the_korean_one():
    (found,) = one("ありがとう！", "고마워요!")
    assert "！" in found and "!" in found
    (found,) = one("いくよ！？", "가요!?")
    assert "！" in found and "？" in found


# --- a kaomoji is copied unchanged (group C) -----------------------------------------------------------------------------------


def test_kana_inside_a_face_copied_from_the_source_is_not_japanese_left():
    assert one("お疲れ(*´ヮ｀*)", "수고(*´ヮ｀*)") == []
    assert any("kaomoji changed" in p for p in one("お疲れ(*´ヮ｀*)", "수고(*´ワ｀*)"))
    (found,) = one("お疲れ(*´ヮ｀*)", "수고")
    assert "kaomoji changed" in found


def test_a_face_that_is_not_in_the_source_gets_no_allowance():
    (found,) = one("お疲れ", "수고(*´ヮ｀*)")

    assert "Japanese characters left" in found


@pytest.mark.parametrize("ja, ko", [("いくよ(^_^)", "가요"), ("ヽ(^∀^)ノ", "ヽ(^∀^)ノ"), ("（休憩あり）", "（휴식 있음）"), ("(はい)", "(네)"),
                                    ("(´ー｀)", "(´ー｀)")])
def test_a_face_without_kana_or_a_comment_in_brackets_is_left_alone(ja, ko):
    assert one(ja, ko) == []


def test_a_flagged_line_may_drop_a_face_but_not_leave_kana():
    assert one("お疲れ(*´ヮ｀*)", "수고", flag="unsure") == []
    assert any("Japanese characters left" in p for p in one("お疲れ(*´ヮ｀*)", "수고ね", flag="unsure"))


# --- what the build driver and `revise` read from a problem (A9, A10) ----------------------------------------------------------


@pytest.mark.parametrize("ja, ko", [("ありがとー", "고마워~"), ("ありがとー", "고마워"), ("いくよ〜", "가요~"), ("よろしくー、いくよ〜", "잘 부탁해~, 가요~"),
                                    ("ありがとう！", "고마워요!"), ("いくよ！？", "가요!?"), ("OK!", "좋아"), ("お疲れ(*´ヮ｀*)", "수고")])
def test_a_new_problem_starts_with_its_id_and_is_no_old_kind(ja, ko):
    for p in one(ja, ko):
        assert re.match(r"^i=\d+:", p)
        assert not any(old in p for old in ("register mismatch", "but the Korean has no", ": contains '"))


@pytest.mark.parametrize("ja, ko", [("ありがとー", "고마워~"), ("ありがとー", "고마워ー"), ("いくよ〜", "가요~"), ("いくよ〜", "가요〜")])
def test_final_lines_get_the_same_sign_check(ja, ko):
    assert check.check_lines([{"i": 1, "original": ja, "translated": ko}], GLOSSARY) == one(ja, ko)


# --- the marks stay the source's: 。 、 … ・ 「」 (plan DATA-1d A2, group H) ------------------------------------------------------


def marks_problem(found):
    assert len(found) == 1 and found[0].startswith("i=1:") and "marks mismatch" in found[0]
    return found[0]


@pytest.mark.parametrize("ja, ko, bad", [
    ("ありがとう。", "고마워요。", False), ("ありがとう。", "고마워요.", True), ("ありがとう。", "고마워요", True),
    ("3.5倍です。", "3.5배예요。", False),
    ("今日は、いくよ", "오늘은、가요", False), ("今日は、いくよ", "오늘은, 가요", True), ("今日は、いくよ", "오늘은 가요", True),
    ("千人、いくよ", "1,000명、가요", False), ("いくよ", "가요, 좋아", False),
    ("えっと…いくよ", "음…가요", False), ("えっと…いくよ", "음...가요", True), ("えっと…いくよ", "음 가요", True), ("えっと...", "음...", False),
    ("ネコ・イヌ", "고양이・개", False), ("ネコ・イヌ", "고양이·개", True), ("ネコ・イヌ", "고양이,개", True), ("ネコ・イヌ", "고양이 개", True),
    ("「いくよ」と言った", "「가요」라고 했다", False), ("「いくよ」と言った", '"가요"라고 했다', True),
    ("「いくよ」と言った", "'가요'라고 했다", True), ("「いくよ」と言った", "“가요”라고 했다", True), ("「いくよ」と言った", "「가요라고 했다", True),
    ("いくよと言った", '"가요"라고 했다', False),
])
def test_a_mark_of_the_source_is_kept_as_it_is(ja, ko, bad):
    found = one(ja, ko)

    if bad:
        marks_problem(found)
    else:
        assert found == []


@pytest.mark.parametrize("ja, ko, named", [
    ("ありがとう。", "고마워요.", ("missing 。", "added .")), ("ありがとう。", "고마워요", ("missing 。",)),
    ("今日は、いくよ", "오늘은, 가요", ("missing 、", "added ,")), ("えっと…いくよ", "음...가요", ("missing …", "added ...")),
    ("ネコ・イヌ", "고양이·개", ("missing ・", "added ·")), ("ネコ・イヌ", "고양이 개", ("missing ・",)),
    ("「いくよ」と言った", '"가요"라고 했다', ("missing 「」", 'added "')), ("「いくよ」と言った", "'가요'라고 했다", ("missing 「」", "added '")),
    ("「いくよ」と言った", "“가요”라고 했다", ("missing 「」", "added “”")), ("「いくよ」と言った", "「가요라고 했다", ("missing 」",)),
])
def test_a_marks_mismatch_names_what_is_missing_and_what_it_was_turned_into(ja, ko, named):
    found = marks_problem(one(ja, ko))

    assert all(part in found for part in named), found


def test_a_mark_inside_a_face_is_the_faces_business():
    assert one("(´・ω・｀)", "가요") == []
    assert one("お疲れ(´・ω・｀)", "수고(´・ω・｀)") == []


def test_a_flagged_line_is_exempt_from_the_marks_rule():
    assert one("今日は、いくよ", "오늘은 가요", flag="unsure") == []
    marks_problem(one("今日は、いくよ", "오늘은 가요"))


def test_two_marks_in_a_line_give_one_problem_naming_both():
    found = marks_problem(one("今日は、いくよ。", "오늘은, 가요."))

    assert "missing 、。" in found and "added ,." in found


@pytest.mark.parametrize("ja, ko", [("ありがとう。", "고마워요."), ("ありがとう。", "고마워요"), ("今日は、いくよ", "오늘은, 가요"), ("えっと…いくよ", "음...가요"),
                                    ("ネコ・イヌ", "고양이·개"), ("「いくよ」と言った", '"가요"라고 했다'), ("今日は、いくよ。", "오늘은, 가요.")])
def test_a_marks_problem_starts_with_its_id_and_is_no_old_kind(ja, ko):
    for p in one(ja, ko):
        assert re.match(r"^i=\d+:", p)
        assert not any(old in p for old in ("register mismatch", "but the Korean has no", ": contains '"))


@pytest.mark.parametrize("ja, ko", [("ありがとう。", "고마워요."), ("ありがとう。", "고마워요。"), ("今日は、いくよ", "오늘은, 가요"), ("今日は、いくよ", "오늘은、가요")])
def test_final_lines_get_the_same_marks_check(ja, ko):
    assert check.check_lines([{"i": 1, "original": ja, "translated": ko}], GLOSSARY) == one(ja, ko)


# --- a ー inside a hiragana-spelled word is spelling; ･ is a mark of its own (plan DATA-1e, group H) -----------------------------


@pytest.mark.parametrize("ja, ko", [("げーむしよう", "게임 하자"), ("げーむしよう", "게ー임 하자"), ("ひーらーさん募集", "힐러님 모집")])
def test_a_long_vowel_mark_spelling_a_hiragana_word_is_not_forced_into_the_korean(ja, ko):
    assert one(ja, ko) == []


@pytest.mark.parametrize("ja, ko", [("いきまーす", "갈게요"), ("はーい", "네"), ("うーん", "음")])
def test_a_stretched_ending_before_su_i_n_stays_a_sign(ja, ko):
    (found,) = one(ja, ko)
    assert "sign mismatch" in found and "ー" in found
    assert one(ja, ko + "ー") == []
    (found,) = one(ja, ko + "~")
    assert "ー" in found and "~" in found


def test_a_word_end_sign_next_to_a_spelling_mark_is_still_required():
    assert len(one("げーむしてるよー", "게임 하고 있어")) == 1
    assert one("げーむしてるよー", "게임 하고 있어ー") == []


@pytest.mark.parametrize("ko, bad, named", [
    ("음･･ 가요", False, ()), ("음.. 가요", True, ("missing ･", "added ..")), ("음・・ 가요", True, ("added ・",)),
    ("음… 가요", True, ("missing ･",)),
])
def test_the_half_width_middle_dot_is_a_mark_of_its_own(ko, bad, named):
    found = one("えっと･･いくよ", ko)

    if bad:
        assert all(part in marks_problem(found) for part in named), found
    else:
        assert found == []


def test_the_half_width_middle_dot_is_exempt_when_flagged_and_inside_a_face():
    assert one("えっと･･", "음..", flag="unsure") == []
    assert one("お疲れ(･ω･)", "수고(･ω･)") == []
    marks_problem(one("A・B", "A･B"))


@pytest.mark.parametrize("ja, ko", [("いきまーす", "갈게요"), ("いきまーす", "갈게요~"), ("はーい", "네"), ("うーん", "음~"),
                                    ("げーむしてるよー", "게임 하고 있어"), ("えっと･･いくよ", "음.. 가요"), ("えっと･･いくよ", "음・・ 가요"),
                                    ("えっと･･いくよ", "음… 가요")])
def test_a_midword_or_half_width_dot_problem_starts_with_its_id_and_is_no_old_kind(ja, ko):
    found = one(ja, ko)
    assert found
    for p in found:
        assert re.match(r"^i=\d+:", p)
        assert not any(old in p for old in ("register mismatch", "but the Korean has no", ": contains '"))


# --- Kade's readings of 2026-12-06 (glossary 2.5.0, plan DATA-1f): the shipped season 4 glossary and the new checks ---------------


def _shipped_s4():
    import os

    from config import GLOSSARY_DIR
    return glossary.load_glossary(os.path.join(GLOSSARY_DIR, "s4.json"))


S4 = _shipped_s4()


def reading(ja, ko, **extra):
    return check.check_lines([{"i": 1, "original": ja, "translated": ko, **extra}], S4)


@pytest.mark.parametrize("ja, ko", [
    ("金ナッポ周回行く", "금나뽀 주회 가요"), ("銀ナッポM6", "은나뽀M6"), ("ナッポどこ", "나뽀 어디"),  # K
    ("Pで大丈夫です", "P로 괜찮아요"), ("Pですヨ", "P예요"), ("PT募集", "파티 모집"), ("[P1]はどこ", "[P1]는 어디"), ("Ｐで行く", "P로 가요"),  # L
    ("ナイトメア行く", "나이트메어 가요"), ("NM行く", "NM 가요"), ("Nm行く", "NM 가요"), ("メア行く", "나이트메어 가요"),  # M
    ("ティナM9周回", "티나M9 주회"), ("M6ティナ周回", "M6티나주회"), ("ティナ M9", "티나 M9"), ("蝕・ティナの精神領域", "침식・티나의 정신 세계"),  # N
    ("ウリボ M6", "우리보 M6"),
    ("周回行こう", "주회 가요"), ("5周する", "5회 해요"), ("同じくお願いします", "동일하게 부탁드려요"), ("同じくらい強い", "비슷하게 강해요"),  # O
    ("重し買った", "재미있었어요"),
    ("Ｍ１４周回", "M14 주회"), ("＠Ｄ２", "@D2"), ("＠Ｄ２", "＠D2"), ("よろしく(＾ｏ＾)", "잘 부탁해(＾ｏ＾)"),
    ("よろしくｍ(_ _)ｍ", "잘 부탁해요ｍ(_ _)ｍ"), ("負けたｏｒｚ", "졌다ｏｒｚ"),  # P: a face's letters outside its brackets
])
def test_kades_readings_of_2026_12_06_pass_the_check(ja, ko):
    assert reading(ja, ko) == []


@pytest.mark.parametrize("ja, ko, named", [
    ("金ナッポ周回行く", "나뽀・금빛 주회 가요", "금나뽀"), ("銀ナッポ行く", "나뽀・은빛 가요", "은나뽀"),  # K
    ("Pで大丈夫です", "패스로 괜찮아요", "'P'"),  # L
    ("ナイトメア行く", "NM 가요", "나이트메어"), ("メア行く", "NM 가요", "나이트메어"),  # M
    ("ティナM9周回", "티나 M9 주회", "티나"), ("M6ティナ周回", "M6 티나주회", "티나"), ("ナッポM6", "나뽀 M6", "나뽀"),  # N
    ("ティナM9行く", "침식 티나M9 가요", "침식 티나"),
    ("周回行こう", "돌기 가요", "주회"), ("同じくお願いします", "마찬가지로 부탁드려요", "동일하게"), ("重し買った", "무거운 걸 샀어요", "재미있었어요"),  # O
    ("Ｍ１４周回", "Ｍ１４ 주회", "Ｍ"),  # P
])
def test_the_old_forms_of_kades_readings_fail_the_check(ja, ko, named):
    found = reading(ja, ko)

    assert found and any(p.startswith("i=1: ") and named in p for p in found), found


def test_a_stage_glued_to_a_name_names_the_space_and_a_flagged_line_is_exempt():
    found = reading("ティナM9周回", "티나 M9 주회")

    assert any("space" in p for p in found)
    assert reading("ティナM9周回", "티나 M9 주회", flag="unsure") == []
    assert reading("Ｍ１４周回", "Ｍ１４ 주회", flag="unsure") == []


def test_a_full_width_letter_or_digit_problem_names_the_width():
    assert any("full-width" in p for p in reading("Ｍ１４周回", "Ｍ１４ 주회"))


# --- Faces keep their source letters, the ナッポ spellings (glossary 2.5.1, plan DATA-1f Amendment 1) ------------------------


@pytest.mark.parametrize("ja, ko", [
    ("かわいい・ｘ・", "귀여워・ｘ・"), ("よろしく(・ｗ・)", "잘 부탁해(・ｗ・)"),  # a letter inside a face, with or without brackets
    ("いいね('ω')ｂ", "좋아('ω')ｂ"), ("了解・Д・]ｂ", "알겠어・Д・]ｂ"),  # a thumbs-up right after a face's closing bracket
    ("金ナポ行く", "금나뽀 가요"), ("金なっぽ行く", "금나뽀 가요"), ("銀ナポ行く", "은나뽀 가요"), ("銀なっぽ行く", "은나뽀 가요"),
    ("金銀ナッポ情報", "금은나뽀 정보"), ("金ナッポと銀ナッポ", "금나뽀랑 은나뽀"),
])
def test_faces_with_source_letters_and_the_nappo_spellings_pass_the_check(ja, ko):
    assert reading(ja, ko) == []


@pytest.mark.parametrize("ja, ko, named", [
    ("ティナM１４周回", "티나M１４ 주회", "full-width"), ("いいね('ω')ｂ ｇｂ", "좋아('ω')ｂ ｇｂ", "full-width ｂｇ"),
    ("いいね", "좋아('ω')ｂ", "full-width ｂ"), ("かわいい", "귀여워・ｘ・", "full-width ｘ"),  # a face's letter only as the source has it
    ("ｘ印つけた", "ｘ 표시했어", "full-width ｘ"),
    ("＠Ｔ・Ｈ・Ｄ募集", "＠T・Ｈ・D 모집", "full-width Ｈ"),  # a list of slots is no face
    ("金ナポ行く", "나뽀・금빛 가요", "금나뽀"), ("銀なっぽ行く", "나뽀・은빛 가요", "은나뽀"), ("金銀ナッポ情報", "나뽀・금빛 은나뽀 정보", "금은나뽀"),
])
def test_a_letter_outside_a_face_and_the_old_nappo_forms_fail_the_check(ja, ko, named):
    found = reading(ja, ko)

    assert found and any(p.startswith("i=1: ") and named in p for p in found), found
