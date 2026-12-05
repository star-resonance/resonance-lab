"""The hint table resonance-stream copies (configs/hints/s4.json) and its golden cases (s4.cases.json): regenerated from the
glossary byte for byte, and pinned by sha256 here and in .memory/active-issues/stream-contract.md section 0.

A glossary change fails these tests until `python scripts/export_hint_table.py --glossary configs/glossary/s4.json` is run
and the two constants below are set to the hashes the failure prints, in the same PR.
"""

import hashlib
import json
import os
import unicodedata

import pytest

import export_hint_table
import glossary
from config import BASE_DIR, GLOSSARY_DIR, HINT_DIR

S4 = os.path.join(GLOSSARY_DIR, "s4.json")
TABLE = os.path.join(HINT_DIR, "s4.json")
CASES = os.path.join(HINT_DIR, "s4.cases.json")

HINT_TABLE_SHA256 = "4689b3e081e2c4a3cd275ddc8870628eee4f677a4e66b7f977664e92446b621b"
HINT_CASES_SHA256 = "c7412485ae940452fb0e9210cb406d27888f1aca3acde84837f0026f08a2fa2c"


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def s4():
    return glossary.load_glossary(S4)


@pytest.fixture(scope="module")
def table(s4):
    return glossary.hint_table(s4)


@pytest.fixture(scope="module")
def cases():
    with open(CASES, encoding="utf-8") as f:
        return {case["name"]: case for case in json.load(f)["cases"]}


# --- the table -----------------------------------------------------------------------------------------------------


def test_the_table_is_the_glossary_s_hint_entries_with_its_season_version_and_cap(s4, table):
    assert table["format"] == 1 and table["glossary_season"] == "S4" and table["glossary_doc_version"] == s4.doc_version
    assert table["cap"] == glossary.HINT_CAP == 5
    entries = glossary.hint_entries(s4)
    assert sorted((e["ja"], e["ko"], e["kind"], e["quiet"]) for e in table["entries"]) == sorted(
        (e.ja, e.ko, e.kind, e.quiet) for e in entries)
    assert all(set(e) == {"ja", "ko", "kind", "quiet"} for e in table["entries"])


def test_the_entries_are_sorted_unique_nfkc_two_characters_or_more_and_hold_no_hy_token(table):
    ja = [e["ja"] for e in table["entries"]]
    assert ja == sorted(ja) and len(ja) == len(set(ja))
    for e in table["entries"]:
        assert unicodedata.normalize("NFKC", e["ja"]) == e["ja"] and len(e["ja"]) >= 2
        assert e["kind"] in ("official", "chat", "required") and isinstance(e["quiet"], bool)
        assert not any(token in e["ja"] + e["ko"] for token in export_hint_table.HY_TOKENS)


def test_the_committed_table_is_the_export_byte_for_byte_and_its_hash_is_pinned(s4):
    data = export_hint_table.table_text(s4).encode("utf-8")
    assert data.endswith(b"}\n") and b"\r" not in data
    assert _bytes(TABLE) == data, "configs/hints/s4.json is stale: run scripts/export_hint_table.py"
    assert _sha(data) == HINT_TABLE_SHA256, f"the table changed: HINT_TABLE_SHA256 = {_sha(data)!r} (and contract section 0)"


# --- the cases -----------------------------------------------------------------------------------------------------


def test_the_committed_cases_are_the_export_byte_for_byte_and_their_hash_is_pinned(s4):
    data = export_hint_table.cases_text(s4).encode("utf-8")
    assert _bytes(CASES) == data, "configs/hints/s4.cases.json is stale: run scripts/export_hint_table.py"
    assert _sha(data) == HINT_CASES_SHA256, f"the cases changed: HINT_CASES_SHA256 = {_sha(data)!r} (and contract section 0)"


def test_every_case_s_hints_are_match_hints_of_its_line(s4, cases):
    entries = glossary.hint_entries(s4)
    for case in cases.values():
        assert case["hints"] == [[h.ja, h.ko] for h in glossary.match_hints(case["line"], entries)], case["name"]


def _names_in(line, s4, quiet=None):
    """Every entry whose Japanese occurs in the line (NFKC), overlaps and all."""
    text = unicodedata.normalize("NFKC", line)
    return [e for e in glossary.hint_entries(s4) if e.ja in text and (quiet is None or e.quiet == quiet)]


def test_each_case_shows_what_it_is_named_for(s4, cases):
    assert cases["plain"]["hints"] == [] and not _names_in(cases["plain"]["line"], s4)
    assert len(cases["one"]["hints"]) == 1

    two = cases["two"]
    assert len(two["hints"]) == 2
    assert [two["line"].index(ja) for ja, _ in two["hints"]] == sorted(two["line"].index(ja) for ja, _ in two["hints"])
    assert two["hints"] != sorted(two["hints"])  # line order, not the table's

    official = cases["official over its short form"]
    (ja, _), = official["hints"]
    shorter = [e.ja for e in _names_in(official["line"], s4) if e.ja != ja and e.ja in ja]
    assert shorter and all(s not in [h[0] for h in official["hints"]] for s in shorter)

    twice = cases["the same name twice"]
    (ja, _), = twice["hints"]
    assert twice["line"].count(ja) == 2

    six = cases["six names"]
    shown = {e.ja for e in _names_in(six["line"], s4, quiet=False)}
    assert len(six["hints"]) == 5 and len(shown) >= 6
    dropped = shown - {ja for ja, _ in six["hints"]}
    assert all(len(d) <= min(len(ja) for ja, _ in six["hints"]) for d in dropped)
    assert any(len(d) == min(len(ja) for ja, _ in six["hints"]) for d in dropped)  # a tie, broken leftmost

    half = cases["half-width katakana"]
    assert unicodedata.normalize("NFKC", half["line"]) != half["line"] and len(half["hints"]) == 1
    assert half["hints"][0][0] not in half["line"]

    assert "[P0]" in cases["a placeholder and a name"]["line"] and len(cases["a placeholder and a name"]["hints"]) == 1

    quiet = cases["an unconfirmed name"]
    assert quiet["hints"] == [] and _names_in(quiet["line"], s4, quiet=True)

    covered = cases["a name inside an unconfirmed one"]
    assert covered["hints"] == [] and _names_in(covered["line"], s4, quiet=False)

    beside = cases["a name beside a [P1]"]
    assert "[P1]" in beside["line"] and len(beside["hints"]) == 1


def test_the_two_prompt_goldens_are_the_trained_text_between_the_hy_tokens(cases):
    bos, user, assistant, _ = export_hint_table.HY_TOKENS
    plain, hinted = cases["plain"], cases["two"]
    assert plain["prompt"] == (
        bos + user + "Translate the following text into Korean. Note that you should only output the translated result "
        "without any additional explanation:\n\n" + plain["line"] + assistant)
    listed = "".join(f"{ja} translates to {ko}\n" for ja, ko in hinted["hints"])
    assert hinted["prompt"] == (
        bos + user + "Reference the following translations:\n" + listed + "\nTranslate the following text into Korean. "
        "Note that you must ONLY output the translated result without any additional explanation:\n\n" + hinted["line"] + assistant)
    assert [name for name, case in cases.items() if "prompt" in case] == ["plain", "two"]


def test_the_lines_are_made_up_from_glossary_names_not_chat(cases):
    assert len(cases) == 11 and all(len(case["line"]) <= 40 for case in cases.values())


# --- the script ----------------------------------------------------------------------------------------------------


FIXTURE = {
    "season": "S9", "doc_version": "1.0.0",
    "required": [{"ja": "ナッポ", "ko": "나뽀"}],
    "terms": [{"ja_official": "月影型", "ja_chat": "月影", "official": "월광의 낫 계열", "chat": ["월광"]}],
}


def _write(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False)


def test_the_script_writes_both_files_and_check_fails_once_the_glossary_changes(tmp_path, capsys):
    source, out = tmp_path / "s9.json", tmp_path / "hints"
    _write(source, FIXTURE)
    assert export_hint_table.main(["--glossary", str(source), "--out", str(out)]) == 0
    table = json.loads((out / "s9.json").read_text(encoding="utf-8"))
    assert [e["ja"] for e in table["entries"]] == sorted(["ナッポ", "月影", "月影型"])
    assert (out / "s9.cases.json").exists()
    assert export_hint_table.main(["--glossary", str(source), "--out", str(out), "--check"]) == 0

    _write(source, {**FIXTURE, "required": [{"ja": "ナッポ", "ko": "나포"}]})
    assert export_hint_table.main(["--glossary", str(source), "--out", str(out), "--check"]) == 1
    assert "s9.json" in capsys.readouterr().out


def test_check_fails_when_the_files_are_missing(tmp_path):
    source = tmp_path / "s9.json"
    _write(source, FIXTURE)
    assert export_hint_table.main(["--glossary", str(source), "--out", str(tmp_path / "none"), "--check"]) == 1


def test_the_committed_files_pass_check():
    assert export_hint_table.main(["--glossary", S4, "--out", HINT_DIR, "--check"]) == 0
    assert os.path.relpath(HINT_DIR, BASE_DIR) == os.path.join("configs", "hints")


def test_a_glossary_whose_forms_clash_is_refused_with_a_message(tmp_path, capsys):
    source = tmp_path / "s9.json"
    _write(source, {**FIXTURE, "required": [{"ja": "月影", "ko": "달그림자"}]})
    assert export_hint_table.main(["--glossary", str(source), "--out", str(tmp_path / "hints")]) == 1
    assert "月影" in capsys.readouterr().out and not (tmp_path / "hints").exists()
