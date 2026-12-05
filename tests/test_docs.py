"""The two glossary documents in docs/ are versioned, and the labeling guide stays in step with the taxonomy.

The translation glossary and the labeling guide are read by people and given to translation / labelling agents; a new season edits them,
so each carries a version header and a changelog, and the guide names every category the taxonomy has (a category added there but
missing in the guide fails here).
"""

import os
import re

import pytest

from config import BASE_DIR
from taxonomy import load_taxonomy

DOCS = os.path.join(BASE_DIR, "docs")
GUIDES = ["translation-glossary.md", "labeling-guide.md"]


def read(name):
    with open(os.path.join(DOCS, name), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("name", GUIDES)
def test_a_guide_has_a_version_a_season_and_a_changelog(name):
    text = read(name)

    assert re.search(r"^\*\*Version:\*\* \d+\.\d+\.\d+ · \*\*Season:\*\* \S+", text, re.M), "header: **Version:** X.Y.Z · **Season:** S1 (...)"
    assert re.search(r"^## Changelog$", text, re.M)
    assert re.search(r"^\| \d+\.\d+\.\d+ \| \d{4}-\d{2}-\d{2} \|", text, re.M), "the changelog table needs a row: | X.Y.Z | YYYY-MM-DD | what changed |"


def test_the_changelog_names_the_version_of_the_header():
    for name in GUIDES:
        text = read(name)
        version = re.search(r"\*\*Version:\*\* (\d+\.\d+\.\d+)", text).group(1)

        assert re.search(rf"^\| {re.escape(version)} \|", text, re.M), f"{name}: the header version {version} has no changelog row"


def test_the_labeling_guide_names_every_category_of_the_taxonomy():
    text = read("labeling-guide.md")

    missing = [path for path in load_taxonomy().paths if f"`{path}`" not in text]

    assert not missing, f"configs/category_taxonomy.json has categories the guide does not describe: {missing}"


def test_the_translation_glossary_holds_the_official_class_names():
    text = read("translation-glossary.md")

    for korean in ("트윈 스트라이커", "스톰 블레이드", "윈드 나이트", "프로스트 메이지", "디바인 아처", "헤비 가디언", "실드 나이트", "실반 오라클", "비트 퍼포머"):
        assert korean in text


def test_the_guides_hold_no_chat_lines_only_terms():
    """No data in git: a glossary cell is a term or a short example, never a pasted message (a chat line is a long run of Japanese)."""
    longest = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]{25,}")
    for name in GUIDES:
        for number, line in enumerate(read(name).splitlines(), 1):
            assert not longest.search(line), f"{name}:{number}: 25+ Japanese characters in a row look like a chat line"


def test_the_translation_glossary_has_the_register_rule_and_the_table_of_official_names_and_chat_forms():
    import translation_assemble

    text = read("translation-glossary.md")
    sections = {s.split("\n", 1)[0]: s for s in re.split(r"(?m)^## ", text)}
    register = next(s for title, s in sections.items() if title.startswith("2a."))
    names = next(s for title, s in sections.items() if title.startswith("4b."))
    rows = [line for line in names.splitlines() if line.startswith("| ") and "---" not in line][1:]

    assert "official name" in register and "chat form" in register
    assert len(rows) == 40
    brief = translation_assemble.build_brief(text, round_no=1)
    assert "## 2a." in brief and "## 4b." in brief


def test_the_translation_glossary_says_signs_stay_the_source_s_with_made_up_examples():
    import translation_assemble

    text = read("translation-glossary.md")
    style = re.split(r"(?m)^## ", text.split("\n## 2. ", 1)[1])[0]
    item = style.split("\n9. ", 1)[1]

    assert re.search(r"^\| 2\.2\.0 \| ", text, re.M)
    assert item.startswith("**Signs stay the source's.**")
    for example in ("`ありがとー` → `고마워ー`", "`いくよ〜` → `가요〜`", "`5～10人` → `5～10명`", "`ありがとう！` → `고마워요！`", "`本当？` → `정말？`",
                    "`OK!` → `OK!`", "`サポーター` → `서포터`"):
        assert example in item, example
    brief = translation_assemble.build_brief(text, round_no=1)
    assert "## 2. Style rules" in brief and "`げーむ` → `게임`" in brief


def section(text, number):
    return re.split(r"(?m)^## ", text.split(f"\n## {number} ", 1)[1])[0]


def test_the_translation_glossary_says_marks_stay_the_source_s_with_made_up_examples():
    import translation_assemble

    text = read("translation-glossary.md")
    style = section(text, "2.")
    item = style.split("\n9. ", 1)[1]

    assert re.search(r"^\*\*Version:\*\* 2\.5\.1 ", text, re.M)
    assert all(re.search(rf"^\| {v} \| ", text, re.M) for v in (r"2\.5\.1", r"2\.5\.0", r"2\.4\.0", r"2\.3\.0", r"2\.2\.0"))
    assert item.startswith("**Signs stay the source's.**")
    for example in ("`今日は、いくよ` → `오늘은、가요`", "`ありがとう。` → `고마워요。`", "`えっと…` → `음…`", "`ネコ・イヌ` → `고양이・개`",
                    "`「いくよ」と言った` → `「가요」라고 했다`", "`ありがとー` → `고마워ー`", "`げーむ` → `게임`", "`いきまーす` → `갈게요ー`",
                    "`えっと･･` → `음･･`"):
        assert example in item, example
    brief = translation_assemble.build_brief(text, round_no=1)
    assert "## 2. Style rules" in brief and "`げーむ` → `게임`" in brief and "`えっと･･` → `음･･`" in brief


def test_the_maintainers_readings_of_2026_12_05_left_the_open_questions():
    text = read("translation-glossary.md")
    fixed, open_questions = section(text, "5."), section(text, "7.")
    names, client = section(text, "4b."), section(text, "4a.")

    for ja, ko in (("P", "P"), ("新品", "신품"), ("海", "바다"), ("金ウリボ", "금우리보")):
        assert re.search(rf"\| {ja} [^|]*\| {ko}", fixed), ja
    for gone in ("| 新品 |", "| 海 + number |", "| 金ウリボ |", "| 牙 alone |", "| P alone |", "フロスト"):
        assert gone not in open_questions, gone
    assert "| オラクル alone |" in open_questions
    assert "| — | 프로스트 메이지 | フロスト alone | 프로스트 |" in names
    assert "| 鉄牙 | 무쇠 이빨 | 牙 | 이빨 |" in names
    assert "| 鉄牙 | 무쇠 이빨 |" in client


def test_the_maintainers_readings_of_2026_12_06_are_in_the_glossary():
    text = read("translation-glossary.md")
    style, convention, client = section(text, "2."), section(text, "6."), section(text, "4a.")

    assert re.search(r"^\| 2\.5\.0 \| 2026-12-06 \| Kade's readings of 2026-12-06", text, re.M)
    assert "`重し買った` → `재미있었어요`" in style.split("\n8. ", 1)[1].split("\n9. ", 1)[0]
    assert "`Ｍ１４` → `M14`" in style.split("\n3. ", 1)[1].split("\n4. ", 1)[0]
    assert "| ナイトメア / メア | 나이트메어 |" in convention and "| 周回 | 주회 (5周 → 5회) |" in convention
    assert "| 同じく | 동일하게 |" in convention
    assert "| 金ナッポ | 금나뽀 |" in client and "| 銀ナッポ | 은나뽀 |" in client
    assert "| 金銀ナッポ | 금은나뽀 |" in client and "金ナポ" in client and "銀なっぽ" in client  # 2.5.1
    assert re.search(r"^\| 2\.5\.1 \| 2026-12-06 \| ", text, re.M)
    assert "`・ｘ・`" in style.split("\n3. ", 1)[1].split("\n4. ", 1)[0]  # 2.5.1: a face keeps its source letters
    assert "침식 티나" not in text.split("\n## Changelog", 1)[0].replace("`침식 티나`", "")  # named only as the old form
