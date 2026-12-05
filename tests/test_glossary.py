import json
import os

import pytest

import glossary
from config import GLOSSARY_DIR, GLOSSARY_DOC
from glossary import GlossaryError

SEASONS = sorted(name[:-5] for name in os.listdir(GLOSSARY_DIR) if name.endswith(".json"))


def write(tmp_path, **fields):
    data = {"version": 1, "season": "T", "doc_version": "1.0.0", "required": [], "banned": [], "fixes": []}
    data.update(fields)
    path = tmp_path / "t.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


# --- loading ---------------------------------------------------------------------------------------------------------------


def test_a_glossary_loads_its_rules_with_compiled_patterns(tmp_path):
    path = write(tmp_path, required=[{"ja": "継", "unless": "継続", "ko": "계속"}], banned=[{"ko": "계승", "why": "x"}],
                 fixes=[{"when": "ワイプ", "old": "와이프", "new": "전멸", "why": "wife"}])

    g = glossary.load_glossary(path)

    assert (g.season, g.doc_version) == ("T", "1.0.0")
    assert g.required[0].ko == "계속" and g.required[0].ja.search("継") and g.required[0].unless.search("継続")
    assert g.banned[0].when is None and g.fixes[0].when.search("ワイプ")


def test_a_missing_file_is_an_error_naming_it(tmp_path):
    with pytest.raises(GlossaryError, match="nowhere.json"):
        glossary.load_glossary(str(tmp_path / "nowhere.json"))


@pytest.mark.parametrize("fields, message", [
    ({"required": [{"ja": "(", "ko": "x"}]}, "required"),          # not a regex
    ({"required": [{"ja": "a"}]}, "ko"),
    ({"banned": [{"why": "x"}]}, "ko"),
    ({"fixes": [{"when": "a", "old": "b"}]}, "new"),
    ({"fixes": [{"when": "a", "old": "b", "new": "b"}]}, "same"),   # a fix that changes nothing
    ({"doc_version": "1.0"}, "doc_version"),
    ({"season": ""}, "season"),
])
def test_a_malformed_glossary_says_what_is_wrong(tmp_path, fields, message):
    with pytest.raises(GlossaryError, match=message):
        glossary.load_glossary(write(tmp_path, **fields))


# --- terms: the official name and the players' chat form --------------------------------------------------------------------


def test_a_term_loads_the_official_name_the_chat_forms_and_both_japanese_patterns(tmp_path):
    path = write(tmp_path, terms=[{"ja_official": "威咲型", "ja_chat": "威咲|イサキ", "official": "숲의 심판 계열", "chat": ["심판"]}])

    term = glossary.load_glossary(path).terms[0]

    assert term.official == "숲의 심판 계열" and term.chat == ("심판",) and term.status == "confirmed"
    assert term.ja_official.search("威咲型") and term.ja_chat.search("イサキ")


def test_a_term_can_be_unconfirmed_and_a_file_without_terms_has_none(tmp_path):
    term = {"ja_official": "狼弓型", "ja_chat": "狼弓", "official": "야수 조련사 계열", "chat": ["늑대활"], "status": "unconfirmed"}

    assert glossary.load_glossary(write(tmp_path, terms=[term])).terms[0].status == "unconfirmed"
    assert glossary.load_glossary(write(tmp_path)).terms == ()


TERM = {"ja_official": "威咲型", "ja_chat": "威咲", "official": "숲의 심판 계열", "chat": ["심판"]}


@pytest.mark.parametrize("change, message", [
    ({"ja_official": None, "ja_chat": None}, "ja_official"),
    ({"chat": None}, "chat"),
    ({"official": None}, "official"),
    ({"official": "심판"}, "same"),
    ({"status": "maybe"}, "status"),
    ({"chat": "심판"}, "chat"),
    ({"ja_chat": "("}, "terms"),
    ({"note": 5}, "note"),
])
def test_a_malformed_term_says_what_is_wrong(tmp_path, change, message):
    term = {key: value for key, value in {**TERM, **change}.items() if value is not None}

    with pytest.raises(GlossaryError, match=message) as error:
        glossary.load_glossary(write(tmp_path, terms=[term]))
    assert "t.json" in str(error.value) and "terms[0]" in str(error.value)


# --- the document's version ------------------------------------------------------------------------------------------------


def test_the_version_is_read_from_the_header_of_the_document(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("# T\n\n**Version:** 1.12.3 · **Season:** S1 (2026-10)\n", encoding="utf-8")

    assert glossary.doc_version(str(doc)) == "1.12.3"


def test_a_document_without_a_version_is_an_error(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("# T\n", encoding="utf-8")

    with pytest.raises(GlossaryError, match="Version"):
        glossary.doc_version(str(doc))


@pytest.mark.parametrize("a, b, expected", [("1.0.0", "1.0.1", -1), ("1.10.0", "1.9.0", 1), ("2.0.0", "2.0.0", 0)])
def test_versions_compare_as_numbers_not_text(a, b, expected):
    assert glossary.compare_versions(a, b) == expected


def test_the_sha_of_a_glossary_file_changes_with_its_content(tmp_path):
    a = write(tmp_path, season="A")
    first = glossary.file_sha1(a)
    write(tmp_path, season="B")

    assert first != glossary.file_sha1(a) and len(first) == 40


# --- the shipped glossary and the document agree -----------------------------------------------------------------------------


@pytest.mark.parametrize("season", SEASONS)
def test_the_shipped_glossary_was_written_for_the_current_version_of_the_document(season):
    g = glossary.load_glossary(os.path.join(GLOSSARY_DIR, season + ".json"))

    assert g.doc_version == glossary.doc_version(GLOSSARY_DOC), (
        "docs/translation-glossary.md changed: update configs/glossary/<season>.json to match it, then set its doc_version")


@pytest.mark.parametrize("season", SEASONS)
def test_every_official_korean_name_of_the_rules_is_in_the_document(season):
    g = glossary.load_glossary(os.path.join(GLOSSARY_DIR, season + ".json"))
    with open(GLOSSARY_DOC, encoding="utf-8") as f:
        doc = f.read()

    missing = [rule.ko for rule in g.required if rule.ko not in doc]

    assert not missing, f"the rules require names the document never mentions: {missing}"


# --- the shipped terms: the official client name and the players' chat form (plan DATA-1c) --------------------------------------

U = "unconfirmed"
# (ja_official, ja_chat, official, chat, status): S3 holds all but the two S4-only monsters at the end
TERMS = [
    ("狼弓型", "狼弓", "야수 조련사 계열", ("늑대활",), U),
    ("鷹弓型", "鷹弓", "맹금 조련사 계열", ("매활",), "confirmed"),
    ("霜天型", "霜天", "레이 계열", ("얼음빔",), U),
    ("氷牙型", "氷牙", "스피어 계열", ("얼음창",), U),
    ("月影型", "月影", "월광의 낫 계열", ("월광",), "confirmed"),
    ("剛身型", "剛身", "암석 방패 계열", ("방패",), U),
    ("光砕型", "光砕", "신성한 방패 계열", ("방패",), U),
    ("光盾型", "光盾", "광휘의 축복 계열", ("광휘",), "confirmed"),
    ("威咲型", "威咲|イサキ|いさき", "숲의 심판 계열", ("심판",), "confirmed"),
    ("森癒型", "森癒", "숲의 치유 계열", ("치유",), "confirmed"),
    ("蝕・巨塔の遺跡", "巨塔", "침식・거탑 유적", ("거탑",), "confirmed"),
    ("(?<!蝕・)巨塔の遺跡", None, "거탑 유적", ("거탑",), "confirmed"),
    ("(?:蝕・)?ティナの精神領域", None, "침식・티나의 정신 세계", ("티나",), U),
    ("双炎型", "双炎", "무상 계열", ("무상",), "confirmed"),
    ("炎舞型", "炎舞", "적홍 계열", ("적홍",), "confirmed"),
    ("雷刃型", "雷刃", "발도 계열", ("발도",), "confirmed"),
    ("烈風型", "烈風", "질풍 계열", ("질풍",), "confirmed"),
    ("乱風型", "乱風", "난무 계열", ("난무",), "confirmed"),
    ("剛守型", "剛守", "가드 계열", ("가드",), "confirmed"),
    ("狂音型", "狂音", "음파 계열", ("음파",), "confirmed"),
    ("響奏型", "響奏|協奏|きょうそう", "협주 계열", ("협주",), "confirmed"),
    ("呪われし煌墓", "墓", "저주받은 무덤", ("무덤",), "confirmed"),
    ("機械化工場", "工場", "기계화 처리소", ("기계화",), "confirmed"),
    ("霧海の猟場", "霧海", "안개 속 사냥터", ("사냥터", "안개"), "confirmed"),
    ("珊瑚岩の谷", "珊瑚", "환해 암초 지대", ("환해 암초",), U),
    ("極限空間", "極限", "극한공간", ("극한",), "confirmed"),
    ("迷妄の森", "迷森", "미망의 숲", ("미망",), "confirmed"),
    ("ワールドレイド", "ワルレ", "월드 보스", ("월보",), "confirmed"),
    (None, "プレデター", "포식 거미게", ("거미게", "포식"), "confirmed"),
    (None, "クロックゲイザー", "공허 감시자", ("감시자",), "confirmed"),
    ("レグディニス遺跡46層", "レグディニス", "시디문 유적 46층", ("시디문",), "confirmed"),
    (None, "ブラッドバウル", "흡혈 모구", ("모구",), "confirmed"),
    (None, "フレイムオーガ", "화염 오우거", ("화염",), "confirmed"),
    (None, "コインランチャー", "코인 발사기", ("코인",), "confirmed"),
    (None, "迷妄ダスト", "미망의 먼지", ("먼지",), "confirmed"),
    (None, "フロストオーガ", "서리 오우거", ("서리",), "confirmed"),
    ("遠天の神檻", "神檻", "먼 하늘의 신단", ("신단",), "confirmed"),
]
# Kade's decisions of 2026-12-05 (plan DATA-1d A2): bare フロスト and 牙 alone, in both seasons
DECIDED_TERMS = [
    (None, "フロスト(?!オーガ|メイジ)", "프로스트 메이지", ("프로스트",), "confirmed"),
    ("鉄牙", "(?<![一-鿿ぁ-ゟ])牙", "무쇠 이빨", ("이빨",), "confirmed"),
]
SEASON_TERMS = {"S3": TERMS[:35] + DECIDED_TERMS, "S4": TERMS + DECIDED_TERMS}
MIGRATED = {"威咲|イサキ|いさき", "森癒", "鷹弓", "狼弓", "巨塔", "狂音", "響奏|協奏|きょうそう", "墓", "工場", "霧海", "珊瑚", "極限", "迷妄の森|迷森",
            "ワルレ|ワールドレイド", "プレデター", "クロックゲイザー", "レグディニス遺跡46層", "ブラッドバウル", "フレイムオーガ", "コインランチャー", "迷妄ダスト",
            "フロストオーガ", "遠天の神檻"}


def shipped(season):
    return glossary.load_glossary(os.path.join(GLOSSARY_DIR, season.lower() + ".json"))


def document():
    with open(GLOSSARY_DOC, encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("season", ["S3", "S4"])
def test_the_shipped_terms_are_the_official_names_and_chat_forms_of_the_plan(season):
    got = [(t.ja_official and t.ja_official.pattern, t.ja_chat and t.ja_chat.pattern, t.official, t.chat, t.status) for t in shipped(season).terms]

    assert got == SEASON_TERMS[season]


@pytest.mark.parametrize("season, count", [("S3", 29), ("S4", 34)])  # 2.5.0: + ナイトメア, メア, 周回, 同じく, 重し買った; 2.5.1: + 金銀ナッポ
def test_a_name_with_two_registers_is_a_term_and_no_longer_a_required_rule(season, count):
    g = shipped(season)

    assert [rule.ja.pattern for rule in g.required if rule.ja.pattern in MIGRATED] == []
    assert len(g.required) == count
    assert [rule.ko for rule in g.required if rule.ko not in document()] == []


def test_season_1_keeps_its_own_rules_and_has_no_terms():
    g = shipped("S1")

    assert g.terms == () and len(g.required) == 16


def found_in(season, ja, ko):
    import translation_check as check

    return check.check_lines([{"i": 1, "original": ja, "translated": ko}], shipped(season))


def test_season_1_takes_거탑_for_the_tower_as_the_document_does():
    g = shipped("S1")

    assert [rule.ko for rule in g.required if rule.ja.pattern == "巨塔"] == ["거탑"]
    assert "침식 거탑" in [rule.ko for rule in g.banned]
    assert len(found_in("S1", "巨塔M6", "침식 거탑 M6")) == 1
    assert found_in("S1", "巨塔M6", "거탑 M6") == []


def test_the_full_name_of_the_season_4_raid_takes_the_official_name_and_its_short_form_the_chat_form():
    assert found_in("S4", "遠天の神檻M6", "먼 하늘의 신단 M6") == []
    assert len(found_in("S4", "遠天の神檻M6", "신단 M6")) == 1
    assert found_in("S4", "神檻M6", "신단 M6") == []
    assert not [t for t in shipped("S3").terms if t.official == "먼 하늘의 신단"]


def test_the_season_4_place_of_the_data_table_is_required():
    assert [rule.ko for rule in shipped("S4").required if rule.ja.pattern == "アステリア平原"] == ["아스테리아 평원"]


@pytest.mark.parametrize("season", ["S3", "S4"])
def test_every_official_name_and_chat_form_is_in_the_document_and_4b_marks_the_unconfirmed_ones(season):
    doc = document()
    section = doc.split("\n## 4b.", 1)[1].split("\n## ", 1)[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| ") and "---" not in line][1:]

    for t in shipped(season).terms:
        assert t.official in doc and all(form in doc for form in t.chat), t.official
        row = [r for r in rows if t.official in [name.strip() for name in r[1].split(",")]]
        assert len(row) == 1, t.official
        assert ("unconfirmed" in " ".join(row[0])) == (t.status == "unconfirmed"), t.official


@pytest.mark.parametrize("season", ["S3", "S4"])
def test_the_old_season_1_rendering_of_the_tower_is_banned(season):
    import translation_check as check

    g = shipped(season)

    def found(ja, ko):
        return check.check_lines([{"i": 1, "original": ja, "translated": ko}], g)

    assert found("巨塔M6", "침식 거탑 M6") != []
    assert found("巨塔M6", "거탑 M6") == []
    assert found("蝕・巨塔の遺跡M6", "침식・거탑 유적 M6") == []


# --- Kade's decisions of 2026-12-05: P, 新品, 海, 金ウリボ, bare フロスト, 牙 alone (plan DATA-1d A2, group J) ------------------------


@pytest.mark.parametrize("season", ["S3", "S4"])
@pytest.mark.parametrize("ja, ko, bad", [
    ("新品です", "신품이에요", 0), ("新品です", "새거예요", 1),
    ("海3を持ってる", "바다 3 가졌어", 0), ("海3を持ってる", "해 3 가졌어", 1),
    ("金ウリボ", "금우리보", 0), ("金ウリボ", "우리보", 1),
    ("Pで抜ける", "P로 나가요", 0), ("Pで抜ける", "패스로 나가요", 1),
    ("フロストで行く", "프로스트로 가요", 0), ("フロストメイジ募集", "프로스트 메이지 모집", 0),
    ("牙で行く", "이빨로 가요", 0), ("牙で行く", "송곳니로 가요", 1),
    ("峠の牙", "산등엄니", 0), ("峠の牙", "이빨", 1),
    ("鉄牙", "무쇠 이빨", 0),
])
def test_the_maintainers_readings_are_required(season, ja, ko, bad):
    assert len(found_in(season, ja, ko)) == bad


@pytest.mark.parametrize("season", ["S3", "S4"])
@pytest.mark.parametrize("ja, ko", [("フロストで行く", "프로스트 메이지로 가요"), ("鉄牙", "이빨")])
def test_bare_frost_and_the_iron_fang_follow_the_register(season, ja, ko):
    (found,) = found_in(season, ja, ko)

    assert "register mismatch" in found


@pytest.mark.parametrize("season", ["S3", "S4"])
@pytest.mark.parametrize("ja", ["霧海", "海外", "PT募集", "P2", "フロストオーガ", "フロストメイジ", "氷牙", "峠の牙"])
def test_a_decided_name_inside_another_word_is_not_matched(season, ja):
    g = shipped(season)
    decided = [rule for rule in g.required if rule.ko in ("바다", "P")]
    terms = [t for t in g.terms if t.official in ("프로스트 메이지", "무쇠 이빨")]

    assert len(decided) == 2 and len(terms) == 2
    assert not [rule for rule in decided if rule.ja.search(ja) and not (rule.unless and rule.unless.search(ja))]
    assert not [t for t in terms if t.ja_chat.search(ja) and not (t.unless and t.unless.search(ja))]


@pytest.mark.parametrize("season", ["S3", "S4"])
def test_the_decided_names_leave_the_term_hints_readable(season):
    entries = glossary.hint_entries(shipped(season))  # PRM-1: every hinted entry must be literal text

    assert entries and not [e for e in entries if e.ko in ("바다", "P", "프로스트", "이빨")]  # one character, or an `unless`: no hint


@pytest.mark.parametrize("season", ["S3", "S4"])
def test_assemble_turns_a_bare_frost_back_to_its_chat_form(season):
    import translation_assemble

    g = shipped(season)

    assert translation_assemble.apply_fixes("フロストで行く", "프로스트 메이지로 가요", [], g)[0] == "프로스트로 가요"
    assert translation_assemble.apply_fixes("フロストメイジ募集", "프로스트 메이지 모집", [], g)[0] == "프로스트 메이지 모집"


# --- term hints: the glossary as literal ja -> ko entries, matched in a line (PRM-1) ---------------------------------

# Made-up names in the shapes of the shipped glossary; the Korean is invented too.
HINT_TERMS = [
    {"ja_official": "星詠型", "ja_chat": "星詠|ホシヨミ|ほしよみ", "official": "별읽기 계열", "chat": ["별읽기", "별점"]},
    {"ja_official": "蝕・月塔の遺跡", "ja_chat": "月塔", "official": "침식・달탑 유적", "chat": ["달탑"]},
    {"ja_official": "(?<!蝕・)月塔の遺跡", "official": "달탑 유적", "chat": ["달탑"]},
    {"ja_official": "(?:蝕・)?ルナの夢領域", "official": "침식・루나의 꿈", "chat": ["침식 루나"], "status": "unconfirmed"},
    {"ja_chat": "カニグモ", "official": "거미 게", "chat": ["게거미"]},
]
HINT_REQUIRED = [
    {"ja": "ルナ", "ko": "루나"},
    {"ja": "続", "unless": "継続", "ko": "계속"},
    {"ja": "金ポコ", "ko": "포코・금빛"},
    {"ja": "ポコ", "ko": "포코"},
    {"ja": "アマネ", "unless": "アマネ様", "ko": "아마네"},
]


def hint_glossary(tmp_path, terms=HINT_TERMS, required=HINT_REQUIRED):
    return glossary.load_glossary(write(tmp_path, terms=terms, required=required))


def hints(line, g, cap=5):
    return [(h.ja, h.ko) for h in glossary.match_hints(line, glossary.hint_entries(g), cap=cap)]


def test_alternations_lookbehinds_and_optional_prefixes_expand_to_literals(tmp_path):
    entries = glossary.hint_entries(hint_glossary(tmp_path))
    by_ja = {e.ja: e.ko for e in entries}

    assert {"星詠", "ホシヨミ", "ほしよみ"} <= set(by_ja) and by_ja["ほしよみ"] == "별읽기"
    assert by_ja["月塔の遺跡"] == "달탑 유적" and by_ja["蝕・月塔の遺跡"] == "침식・달탑 유적"
    assert {"蝕・ルナの夢領域", "ルナの夢領域"} <= {e.ja for e in entries}


@pytest.mark.parametrize("pattern", ["月塔.*", "[星月]詠", "星詠+", "(星詠)", "^星詠", "星詠{2}", "(?=星)詠"])
def test_a_pattern_the_app_could_not_match_as_literals_is_refused(tmp_path, pattern):
    g = hint_glossary(tmp_path, terms=[{"ja_official": pattern, "official": "별읽기 계열"}], required=[])

    with pytest.raises(GlossaryError, match="literal"):
        glossary.hint_entries(g)


def test_each_japanese_form_hints_the_korean_of_its_own_register(tmp_path):
    g = hint_glossary(tmp_path)

    assert hints("星詠型どこ", g) == [("星詠型", "별읽기 계열")]  # official name -> official Korean
    assert hints("星詠どこ", g) == [("星詠", "별읽기")]  # players' form -> its first chat form
    assert hints("カニグモ行く", g) == [("カニグモ", "게거미")]  # a term with a chat form only
    assert hints("ポコいる", g) == [("ポコ", "포코")]  # required -> its Korean


def test_unless_one_character_and_unconfirmed_entries_give_no_hint(tmp_path):
    g = hint_glossary(tmp_path)

    assert hints("続けて", g) == []  # one character
    assert hints("アマネいる", g) == []  # an entry with `unless`
    assert hints("ルナの夢領域いく", g) == []  # unconfirmed: no hint, and its ルナ is not hinted either


def test_the_longest_name_wins_over_the_shorter_one_inside_it(tmp_path):
    g = hint_glossary(tmp_path)

    assert hints("蝕・月塔の遺跡いく", g) == [("蝕・月塔の遺跡", "침식・달탑 유적")]
    assert hints("月塔の遺跡いく", g) == [("月塔の遺跡", "달탑 유적")]
    assert hints("金ポコとポコ", g) == [("金ポコ", "포코・금빛"), ("ポコ", "포코")]


def test_a_name_twice_in_a_line_is_one_hint(tmp_path):
    assert hints("星詠と星詠", hint_glossary(tmp_path)) == [("星詠", "별읽기")]


def test_halfwidth_katakana_matches_and_the_hint_shows_the_normalised_form(tmp_path):
    assert hints("ﾎｼﾖﾐ募集", hint_glossary(tmp_path)) == [("ホシヨミ", "별읽기")]


def test_a_line_without_a_name_has_no_hints(tmp_path):
    assert glossary.match_hints("こんばんは", glossary.hint_entries(hint_glossary(tmp_path))) == ()


def test_the_cap_keeps_the_longest_names_and_lists_them_in_line_order(tmp_path):
    required = [{"ja": ja, "ko": ko} for ja, ko in
                [("アカ", "가"), ("イイイ", "나"), ("ウウウウ", "다"), ("エエエエエ", "라"), ("オオオオオオ", "마"), ("カカカカカカカ", "바")]]
    g = hint_glossary(tmp_path, terms=[], required=required)
    line = "カカカカカカカ アカ オオオオオオ イイイ エエエエエ ウウウウ"

    assert hints(line, g) == [("カカカカカカカ", "바"), ("オオオオオオ", "마"), ("イイイ", "나"), ("エエエエエ", "라"), ("ウウウウ", "다")]
    assert hints(line, g, cap=2) == [("カカカカカカカ", "바"), ("オオオオオオ", "마")]
    assert hints(line, g) == hints(line, g)  # a pure function of line and dictionary


def test_the_shipped_season_4_glossary_expands_to_literal_hints():
    entries = glossary.hint_entries(glossary.load_glossary(os.path.join(GLOSSARY_DIR, "s4.json")))

    assert entries and all(len(e.ja) > 1 for e in entries)
    assert len({e.ja for e in entries}) == len(entries)  # one Korean per Japanese form


# --- term hints: does the Korean say what the hints say ------------------------------------------------------------


def problems(line, ko, g):
    return glossary.hint_problems(glossary.match_hints(line, glossary.hint_entries(g)), ko, g)


def test_hints_whose_korean_is_in_the_target_pass(tmp_path):
    g = hint_glossary(tmp_path)

    assert problems("星詠型と金ポコ", "별읽기 계열이랑 포코・금빛", g) == []
    assert problems("星詠いる？", "별점 있어?", g) == []  # any chat form of the term


def test_an_official_hint_with_only_the_players_form_in_the_target_fails(tmp_path):
    assert problems("星詠型いる？", "별읽기 있어?", hint_glossary(tmp_path))


def test_a_players_form_hint_with_only_the_official_name_in_the_target_fails(tmp_path):
    assert problems("星詠いる？", "별읽기 계열 있어?", hint_glossary(tmp_path))


def test_a_required_hint_missing_from_the_target_fails(tmp_path):
    assert problems("ポコいる", "있어", hint_glossary(tmp_path))


def test_a_longer_official_name_does_not_stand_in_for_the_shorter_one(tmp_path):
    g = hint_glossary(tmp_path)

    assert problems("月塔の遺跡いく", "침식・달탑 유적 가자", g)
    assert problems("月塔の遺跡いく", "달탑 유적 가자", g) == []


# --- Kade's readings of 2026-12-06 in the hints (glossary 2.5.0, plan DATA-1f) ---------------------------------------------------


def test_the_season_4_hints_carry_kades_readings_of_2026_12_06():
    s4 = glossary.load_glossary(os.path.join(GLOSSARY_DIR, "s4.json"))
    entries = glossary.hint_entries(s4)
    by_ja = {e.ja: e.ko for e in entries}

    for ja, ko in (("ナイトメア", "나이트메어"), ("メア", "나이트메어"), ("周回", "주회"), ("重し買った", "재미있었어요"),
                   ("金ナッポ", "금나뽀"), ("銀ナッポ", "은나뽀")):
        assert by_ja.get(ja) == ko, ja
    assert "P" not in by_ja and "同じく" not in by_ja  # both carry an `unless`: the check enforces them, no hint
    assert [(h.ja, h.ko) for h in glossary.match_hints("ナイトメア3種行く", entries)] == [("ナイトメア", "나이트메어")]
    assert [(h.ja, h.ko) for h in glossary.match_hints("金ナッポ", entries)] == [("金ナッポ", "금나뽀")]


def test_the_season_4_hints_carry_the_nappo_spellings_and_the_contracted_form():
    s4 = glossary.load_glossary(os.path.join(GLOSSARY_DIR, "s4.json"))
    entries = glossary.hint_entries(s4)
    by_ja = {e.ja: e.ko for e in entries}

    for ja, ko in (("金ナポ", "금나뽀"), ("金なっぽ", "금나뽀"), ("銀ナポ", "은나뽀"), ("銀なっぽ", "은나뽀"), ("金銀ナッポ", "금은나뽀")):
        assert by_ja.get(ja) == ko, ja
    assert [(h.ja, h.ko) for h in glossary.match_hints("金銀ナッポ情報", entries)] == [("金銀ナッポ", "금은나뽀")]
