"""Export the glossary's term hints as resonance-stream copies them: the table and its golden cases.

    python scripts/export_hint_table.py --glossary configs/glossary/s4.json [--out configs/hints] [--check]

Writes <out>/<season file>.json (glossary.hint_table) and <out>/<season file>.cases.json (made-up lines built from
glossary names, their hints by glossary.match_hints, and the two full prompts the app sends: plain and hinted). With
--check, writes nothing and exits 1 when either file differs from what the glossary gives. Both files are pinned by sha256
in tests/test_hint_table.py and in .memory/active-issues/stream-contract.md section 0.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glossary
import prompts
from config import HINT_DIR

# Hy-MT3-1.8B's special token texts around the prompt (MT3-4's /props): BOS, User, Assistant, and the eos it ends with.
HY_BOS = "<｜hy_begin▁of▁sentence｜>"
HY_USER = "<｜hy_User｜>"
HY_ASSISTANT = "<｜hy_Assistant｜>"
HY_EOS = "<｜hy_place▁holder▁no▁2｜>"
HY_TOKENS = (HY_BOS, HY_USER, HY_ASSISTANT, HY_EOS)

CASES_FORMAT = 1

# Made-up lines from glossary names (never chat): (name, line, with the full prompt).
CASE_LINES = (
    ("plain", "今日はどこ行く？", True),
    ("one", "月影で行く", False),
    ("two", "今日は月影と光盾で行く", True),
    ("official over its short form", "光盾型募集", False),
    ("the same name twice", "ナッポ狩り、ナッポまだ？", False),
    ("six names", "月影とデバフとワールドレイド、光盾と機械化工場と迷妄の森", False),
    ("half-width katakana", "ﾅｯﾎﾟいた", False),
    ("a placeholder and a name", "[P0]と月影で行く", False),
    ("an unconfirmed name", "氷牙いる？", False),
    ("a name inside an unconfirmed one", "ティナの精神領域行く", False),
    ("a name beside a [P1]", "[P1]光盾型", False),
)


def app_prompt(line, hints):
    """The whole string the app sends for `line` with its (ja, ko) hints: the plain prompt without any, the hinted with some."""
    return HY_BOS + HY_USER + prompts.build_prompt("hy-term", "ja-ko", line, terms=hints) + HY_ASSISTANT


def _text(data):
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def table_text(g):
    return _text(glossary.hint_table(g))


def cases_text(g):
    entries = glossary.hint_entries(g)
    cases = []
    for name, line, with_prompt in CASE_LINES:
        hints = [[h.ja, h.ko] for h in glossary.match_hints(line, entries)]
        case = {"name": name, "line": line, "hints": hints}
        if with_prompt:
            case["prompt"] = app_prompt(line, hints)
        cases.append(case)
    return _text({"format": CASES_FORMAT, "cases": cases})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--glossary", required=True, help="the glossary JSON (configs/glossary/<season>.json)")
    parser.add_argument("--out", default=HINT_DIR, help=f"the folder of the two files (default {HINT_DIR})")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 when a file differs from the export")
    args = parser.parse_args(argv)
    stem = os.path.splitext(os.path.basename(args.glossary))[0]
    try:
        g = glossary.load_glossary(args.glossary)
        files = {os.path.join(args.out, f"{stem}.json"): table_text(g), os.path.join(args.out, f"{stem}.cases.json"): cases_text(g)}
    except glossary.GlossaryError as error:
        print(f"export_hint_table: {error}")
        return 1
    if args.check:
        stale = []
        for path, text in files.items():
            try:
                with open(path, encoding="utf-8", newline="") as f:
                    same = f.read() == text
            except OSError:
                same = False
            if not same:
                stale.append(path)
        for path in stale:
            print(f"export_hint_table: {path} differs from {args.glossary}: run scripts/export_hint_table.py --glossary {args.glossary}")
        return 1 if stale else 0
    os.makedirs(args.out, exist_ok=True)
    for path, text in files.items():
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"export_hint_table: wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
