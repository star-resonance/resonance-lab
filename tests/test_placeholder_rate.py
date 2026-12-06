"""scripts/placeholder_rate.py: the port of the app's masking, restore, prompt and request (proven equal to the app by the
fixtures in tests/fixtures/placeholder_rate/), the classifier of what a model hands back, the statistics and report, and the
server handling (with a fake process). No GPU, no server."""

import json
import os
import subprocess

import pytest

import placeholder_rate as pr

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "placeholder_rate")


def _load(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def golden():
    return _load("app_golden.json")


@pytest.fixture(scope="module")
def run_lines():
    return _load("app_run_lines.json")


# --- masking = the app -----------------------------------------------------------------------------------------------


def test_masking_equals_the_apps_shielding_golden(golden):
    dictionary = pr.dictionary_from_pairs(golden["dictionary"])
    for row in golden["shielding"]:
        shield = pr.mask(row["line"], dictionary, golden["nicknames"])
        assert shield.masked == row["masked"], row["line"]
        assert shield.replacements == row["replacements"], row["line"]


def test_masking_examples_from_the_plan():
    dictionary = pr.dictionary_from_pairs({"火力": "딜러", "アリス": "앨리스", "アリスボブ": "앨리스밥"})
    assert pr.mask("3人で2周、5回、1種", dictionary, {}).masked == "[P0]で[P1]、[P2]、[P3]"
    assert pr.mask("火力火力火力", dictionary, {}).masked == "[P0][P0][P0]"
    assert pr.mask("アリスボブとアリスで行く", dictionary, {}).masked == "[P0]と[P1]で行く"
    typed = pr.mask("[1]という文字列そのもの", dictionary, {})
    assert typed.masked == "[P0]という文字列そのもの" and typed.replacements == {"[P0]": "[1]"}
    assert pr.mask("［2］", dictionary, {}).masked == "[P0]"


def test_masking_equals_the_apps_code_on_the_run_lines(run_lines):
    dictionary = pr.dictionary_from_pairs(run_lines["dictionary"])
    for row in run_lines["lines"]:
        shield = pr.mask(row["line"], dictionary, run_lines["nicknames"])
        assert shield.masked == row["masked"], row["id"]
        assert shield.replacements == row["replacements"], row["id"]


def test_a_dictionary_sorts_by_utf8_bytes_not_characters():
    # 4 characters of 3 bytes (12 bytes) against 5 ASCII characters (5 bytes): characters say the ASCII one is longer.
    pairs = {"abcde": "x", "あいうえ": "y", "あい": "z"}
    assert [ja for ja, _ in pr.dictionary_from_pairs(pairs)] == ["あいうえ", "あい", "abcde"]
    # 3 characters / 9 bytes against 8 characters / 8 bytes of ASCII
    pairs = {"abcdefgh": "x", "あいう": "y"}
    assert [ja for ja, _ in pr.dictionary_from_pairs(pairs)] == ["あいう", "abcdefgh"]


def test_the_dictionary_json_drops_empty_keys_brackets_and_non_string_values():
    data = {"chat": {"": "x", "【": "y", "「」": "z", "たくさん": "많이", "n": 3}, "bad": "not an object", "game": {"周回": "주회"}}
    assert sorted(pr.dictionary_from_json(data)) == [("たくさん", "많이"), ("周回", "주회")]


def test_a_unicode_digit_makes_a_number_unit_placeholder():
    shield = pr.mask("＠２人", pr.dictionary_from_pairs({"＠": "＠"}), {})
    assert shield.masked == "[P0][P1]" and shield.replacements["[P1]"] == "２인"


def test_a_recruit_tag_and_nicknames_are_masked_in_the_apps_order():
    shield = pr.mask("アズルルさんと@Bob12で行く", pr.dictionary_from_pairs({}), {"アズルル": "Azururu", "アズ": "Az"})
    assert shield.masked == "[P0]さんと[P1]で行く"
    assert [p.kind for p in shield.placeholders] == ["nickname", "recruit"]


# --- restore = the app -----------------------------------------------------------------------------------------------


def test_restore_equals_the_apps_restoring_golden(golden):
    issued = golden["restoring"]["issued"]
    for row in golden["restoring"]["rows"]:
        assert pr.restore(row["model"], issued) == row["final"], row["model"]


# --- prompt and request = the app ------------------------------------------------------------------------------------


def test_prompt_equals_the_apps_prompts(golden):
    for case in golden["prompts"]:
        assert pr.prompt_for(case["line"]) == case["prompt"], case["name"]


def test_prompt_equals_the_apps_prompts_on_the_run_lines(run_lines):
    for row in run_lines["lines"]:
        assert pr.prompt_for(row["masked"]) == row["prompt"], row["id"]
        assert [list(h) for h in pr.hints_for(row["masked"])] == row["hints"], row["id"]


def test_the_hint_table_cases_are_reproduced():
    from config import HINT_DIR

    with open(os.path.join(HINT_DIR, "s4.cases.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    assert len(cases) == 11
    for case in cases:
        assert [list(h) for h in pr.hints_for(case["line"])] == case["hints"], case["name"]
        if "prompt" in case:
            assert pr.prompt_for(case["line"]) == case["prompt"], case["name"]


def test_a_forced_plain_prompt_has_no_hints():
    assert "Reference the following translations" in pr.prompt_for("今日は月影で行く")
    assert "Reference the following translations" not in pr.prompt_for("今日は月影で行く", hinted=False)


def test_the_request_has_exactly_the_apps_keys_plus_the_seed():
    body = pr.request_body("今日はどこ行く？", seed=3)
    assert set(body) == {"max_tokens", "n_predict", "prompt", "seed", "stop", "stream", "temperature"}
    assert body["temperature"] == 0.1 and body["stream"] is False and body["seed"] == 3
    assert body["stop"] == ["<｜hy_place▁holder▁no▁2｜>"]
    assert body["n_predict"] == body["max_tokens"] == pr.output_token_limit("今日はどこ行く？")


def test_the_output_limit_is_clamped_like_the_apps(golden):
    assert pr.output_token_limit("あ" * 5) == 64
    assert pr.output_token_limit("あ" * 200) == 512
    assert pr.output_token_limit("あ" * 20) == 92
    for row in golden["requests"]:
        assert pr.output_token_limit(row["text"]) == row["n_predict"]


# --- the line set ----------------------------------------------------------------------------------------------------

EXPECTED = {
    "d1": (["dict"], ["start"], ("plain",)),
    "d2": (["dict"], ["end"], ("plain", "hinted")),
    "d3": (["dict", "dict"], ["start", "middle"], ("plain",)),
    "a1": (["at"], ["start"], ("plain",)),
    "a2": (["at"], ["middle"], ("plain", "hinted")),
    "n1": (["numunit"], ["end"], ("plain",)),
    "n2": (["numunit"], ["start"], ("plain", "hinted")),
    "n3": (["numunit"] * 4, ["start", "middle", "middle", "end"], ("plain",)),
    "k1": (["nickname"], ["start"], ("plain",)),
    "k2": (["nickname"], ["middle"], ("plain", "hinted")),
    "m1": (["nickname", "dict", "at", "numunit", "numunit"], ["start", "middle", "middle", "middle", "end"], ("plain",)),
    "m2": (["nickname", "dict", "at", "numunit", "numunit"], ["middle", "middle", "middle", "middle", "end"], ("plain", "hinted")),
}


def test_every_made_up_line_has_the_kinds_positions_and_prompts_of_the_plan(run_lines):
    dictionary = pr.dictionary_from_pairs(run_lines["dictionary"])
    assert [row["id"] for row in pr.MADE_UP_LINES] == list(EXPECTED)
    for row in pr.MADE_UP_LINES:
        shield = pr.mask(row["line"], dictionary, run_lines["nicknames"])
        kinds, positions, prompts = EXPECTED[row["id"]]
        assert [p.kind for p in sorted(shield.placeholders, key=lambda p: p.id)] == kinds, row["id"]
        assert [p.position for p in sorted(shield.placeholders, key=lambda p: p.id)] == positions, row["id"]
        assert tuple(pr.prompts_of(shield.masked)) == prompts, row["id"]
        assert any(c not in "wｗ草ー" for c in row["line"])  # not laughter-only
        assert row["prompts"] == prompts


# --- the classifier --------------------------------------------------------------------------------------------------

MASKED = "[P0]という[P1]で"


def _shield(masked=MASKED, replacements=None):
    return pr.Shield.from_masked(masked, replacements or {"[P0]": "딜러", "[P1]": "3인"})


def _labels(raw, shield=None):
    result = pr.classify(shield or _shield(), raw)
    return result, [result.labels[i] for i in sorted(result.labels)]


def test_exact_is_clean():
    result, labels = _labels("[P0]という[P1]で")
    assert labels == ["exact", "exact"] and result.restores and result.clean


def test_bare_is_restored_by_the_app_but_counted():
    result, labels = _labels("[0]という[1]で")
    assert labels == ["bare", "bare"] and result.restores
    assert "딜러" in result.restored and "3인" in result.restored


def test_a_p_with_spaces_case_or_full_width_is_tolerant():
    assert _labels("[ p0 ]と［P1］")[1] == ["tolerant", "tolerant"]
    assert _labels("[P 0]と[p1]")[1] == ["tolerant", "tolerant"]


def test_forms_the_app_does_not_read_are_other_and_not_restored():
    result, labels = _labels("(P0)という[1]")
    assert labels == ["other", "bare"] and not result.restores
    assert _labels("【P0】と<P1>")[1] == ["other", "other"]
    assert _labels("[P0と[P1]")[1] == ["other", "exact"]


def test_a_p_number_without_brackets_is_other_and_the_other_is_dropped():
    result, labels = _labels("P1で")
    assert result.labels == {0: "dropped", 1: "other"} and not result.restores


def test_dropped_counts_the_replacement_text_that_is_still_there():
    result, labels = _labels("という")
    assert labels == ["dropped", "dropped"] and result.dropped_text == set()
    result, labels = _labels("딜러という3인で")
    assert labels == ["dropped", "dropped"] and result.dropped_text == {0, 1}


def test_a_repeated_placeholder_is_duplicated():
    result, _ = _labels("[P0][P0]")
    assert result.duplicated and not result.clean and not result.restores  # [P1] is gone


def test_swapped_restores_but_is_not_clean():
    result, labels = _labels("[P1]という[P0]")
    assert labels == ["exact", "exact"] and result.swapped and result.restores and not result.clean


def test_a_number_never_issued_is_foreign_and_left_in_the_text():
    result, _ = _labels("[P0]という[P1]で[P7]")
    assert result.foreign and not result.clean and not result.restores
    result, labels = _labels("[P0]という[P1]で[3]")
    assert result.foreign and labels == ["exact", "exact"]


def test_a_p10_is_not_a_p1():
    result = pr.classify(_shield("[P1]", {"[P1]": "x"}), "[P10]")
    assert result.labels == {1: "dropped"} and result.foreign


def test_one_id_issued_three_times_counts_once():
    shield = _shield("[P0][P0][P0]", {"[P0]": "딜러"})
    result = pr.classify(shield, "[0][0][0]")
    assert result.labels == {0: "bare"} and not result.duplicated and result.restores


def test_the_apps_own_cleanup_comes_first():
    result = pr.classify(_shield(), "<think>[P7]</think> [P0]という[P1]<｜hy_place▁holder▁no▁2｜>")
    assert result.clean


def test_the_limit_flag_is_carried():
    assert pr.classify(_shield(), "[P0]という[P1]で", limit=True).limit


# --- statistics and the report ---------------------------------------------------------------------------------------


def test_wilson_intervals():
    lo, hi = pr.wilson(0, 20)
    assert lo == 0 and hi == pytest.approx(0.161, abs=0.001)
    lo, hi = pr.wilson(20, 20)
    assert lo == pytest.approx(0.839, abs=0.001) and hi == 1
    lo, hi = pr.wilson(5, 20)
    assert (lo, hi) == (pytest.approx(0.112, abs=0.001), pytest.approx(0.469, abs=0.001))
    assert pr.wilson(0, 0) == (0.0, 1.0)


def _rows():
    shield = pr.Shield.from_masked("[P0]と[P1]", {"[P0]": "딜러", "[P1]": "3인"}, kinds={0: "dict", 1: "numunit"})
    outputs = ["[P0]と[P1]", "[0]と[1]", "딜러と3인"]
    rows = [pr.make_row("r3", "x1", "plain", seed, shield, out, "eos") for seed, out in enumerate(outputs)]
    rows.append(pr.make_row("r2", "x1", "plain", 0, shield, "[ P0 ]と[1]", "eos"))
    return rows


def test_aggregate_gives_the_hand_counted_table():
    summary = pr.aggregate(_rows())
    cell = summary["by_kind"][("r3", "plain", "dict")]
    assert cell == {"issued": 3, "exact": 1, "tolerant": 0, "bare": 1, "other": 0, "dropped": 1, "dropped_text": 1, "restored": 2}
    cell = summary["by_kind"][("r2", "plain", "numunit")]
    assert cell["issued"] == 1 and cell["bare"] == 1 and cell["restored"] == 1
    assert summary["by_kind"][("r2", "plain", "dict")]["tolerant"] == 1
    line = summary["by_line"][("r3", "plain", "x1")]
    assert line["runs"] == 3 and line["all_exact"] == 1 and line["any_bare"] == 1 and line["restores"] == 2 and line["clean"] == 2  # a bare form restores, so it is clean
    assert summary["by_position"][("r3", "plain", "start")]["issued"] == 3


def test_the_report_has_one_row_per_kind_prompt_and_model_and_n_a_for_an_empty_cell():
    text = pr.render_markdown(pr.aggregate(_rows()), {"seeds": 20})
    table_a = text.split("## Table A")[1].split("## Table B")[0]
    rows = [line for line in table_a.splitlines() if line.startswith("| ") and "---" not in line][1:]
    assert len(rows) == 4 * 2 * 2  # dict, at, numunit, nickname x plain, hinted x r3, r2
    hinted = [line for line in rows if "| hinted |" in line and "| dict |" in line]
    assert hinted and all("n/a" in line for line in hinted)


def test_the_report_names_no_real_line_text():
    row = pr.make_row("r3", "R1", "plain", 0, _shield(), "[0]と[1]", "eos")
    text = pr.render_markdown(pr.aggregate([row]), {})
    assert "R1" in text and "という" not in text and "[0]と[1]" not in text.split("## Raw outputs")[-1]


# --- the server ------------------------------------------------------------------------------------------------------


def test_the_server_argv_is_the_apps_plus_the_device():
    argv = pr.server_argv("llama-server.exe", "m.gguf", 51234)
    assert argv == ["llama-server.exe", "-m", "m.gguf", "--port", "51234", "-dev", "Vulkan0", "-ngl", "99", "-c", "1536",
                    "-b", "64", "-ub", "64", "-t", "4", "--parallel", "1"]


def test_the_port_is_free_and_not_8080():
    for _ in range(5):
        port = pr.free_port()
        assert port != 8080 and 1024 < port < 65536


class FakeProc:
    def __init__(self, pid=4242, stubborn=False):
        self.pid, self.stubborn, self.calls, self.dead = pid, stubborn, [], False

    def terminate(self):
        self.calls.append("terminate")
        self.dead = not self.stubborn

    def kill(self):
        self.calls.append("kill")
        self.dead = True

    def wait(self, timeout=None):
        if not self.dead:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return 0

    def poll(self):
        return 0 if self.dead else None


def test_stop_terminates_its_own_process_and_kills_only_when_it_stays():
    proc = FakeProc()
    pr.stop_server(proc, 4242)
    assert proc.calls == ["terminate"]
    proc = FakeProc(stubborn=True)
    pr.stop_server(proc, 4242)
    assert proc.calls == ["terminate", "kill"]


def test_stop_refuses_a_pid_that_is_not_the_handles():
    proc = FakeProc(pid=4242)
    with pytest.raises(ValueError):
        pr.stop_server(proc, 1111)
    assert proc.calls == []


def test_a_kill_command_names_the_pid_never_an_image():
    command = pr.kill_command(4242)
    assert command[command.index("/PID") + 1] == "4242" and "/IM" not in command and all("llama" not in c for c in command)


def test_free_vram_under_2300_is_blocked():
    with pytest.raises(pr.Blocked, match=r"GPU holds 10,000 MiB, need 2,300 MiB free"):
        pr.check_free_vram(2299, 10000)
    pr.check_free_vram(2300, 10000)
    assert pr.parse_nvidia_smi("3420, 12626\n") == (3420, 12626)
