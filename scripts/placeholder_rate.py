"""How often a quantized Hy-MT3 (r3, r2) hands a placeholder back without its `P` (`[P1]` -> `[1]`), per placeholder kind,
plain and hinted prompt, with the app's own sampling. F-PRATE, star-resonance/tasks#93.

    python scripts/placeholder_rate.py run    --out outputs/placeholder-rate/<stamp> --server <llama-server.exe> \\
        --gguf r3=<path> --gguf r2=<path> [--dict <custom_dict.json>] [--kade-lines <json>] [--seeds 20] [--smoke]
    python scripts/placeholder_rate.py report --in outputs/placeholder-rate/<stamp> [--out <markdown>]

`run` is the model part (Windows + GPU): it starts its OWN llama-server (the app's b8157 binary, a free port, never 8080),
sends the app's request body plus a seed, and appends one JSON line per request to `raw-<model>.jsonl` (a restarted run
skips what is done). `report` and everything else here is pure and tested (tests/test_placeholder_rate.py).

The masking, restore, prompt and request are a PORT of resonance-stream@adea0c39 (crates/core/src/text.rs, hints.rs), proven
equal to the app's code by tests/fixtures/placeholder_rate/ (the app's golden snapshots, and its own output on the 12 made-up
lines). When the app's masking changes, regenerate the two fixtures (a scratch example that prints preprocess_text,
match_hints, translation_prompt and completion_request; its source is inside app_run_lines.json).
"""

import argparse
import functools
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from typing import NamedTuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import export_hint_table  # noqa: E402
import glossary  # noqa: E402

EOS = "<｜hy_place▁holder▁no▁2｜>"
STREAM_SHA = "adea0c39b78a41d3565ff9840b13f5d43871f06e"
PLAIN, HINTED = "plain", "hinted"
KINDS = ("dict", "at", "numunit", "nickname")
KADE_IDS = ("R1", "R2")
MIN_VRAM_FREE_MIB = 2300
HEALTH_TIMEOUT_S = 120  # the app waits 90 s (workers.rs SERVER_START_TIMEOUT); a cold load of the GGUF may be slower
REQUEST_TIMEOUT_S = 120
EXPECTED_GGUF_SHA256 = {
    "r3": "667a0a96f1707898e2ba6a341fd4c0735ce7424bb188f25098c91a42a4b5ff2b",
    "r2": "0e4cc3c2d8e2938178496bd19cb467f09f2b254f05c974208fe5fa187b4b8ce2",
}
SERVER_EXE_SHA256 = "cf47cb082d5811763d61acc9e6274f196d1d93e6dd5793c92d994977e696eb85"  # the app's pin: b8157 llama-server.exe
FIXTURE_DIR = os.path.join(config.BASE_DIR, "tests", "fixtures", "placeholder_rate")
NICKNAMES = {"アズルル": "Azururu", "アズ": "Az"}  # made up

MADE_UP_LINES = tuple(
    {"id": i, "line": line, "prompts": prompts}
    for i, line, prompts in (
        ("d1", "ギルド行きませんか", (PLAIN,)),
        ("d2", "今日は月影で募集", (PLAIN, HINTED)),
        ("d3", "ダンジョンのクリア行きませんか", (PLAIN,)),
        ("a1", "＠お願いします", (PLAIN,)),
        ("a2", "月影、＠お願いします", (PLAIN, HINTED)),
        ("n1", "今日は2周", (PLAIN,)),
        ("n2", "3人で月影行きます", (PLAIN, HINTED)),
        ("n3", "3人で2周、5回、1種", (PLAIN,)),
        ("k1", "アズルルさん、こんばんは", (PLAIN,)),
        ("k2", "今日はアズルルさんと月影で行きます", (PLAIN, HINTED)),
        ("m1", "アズルルさんと3人でダンジョンへ、＠２人", (PLAIN,)),
        ("m2", "月影のアズルルさんと3人で周回、＠２人", (PLAIN, HINTED)),
    )
)


class Blocked(Exception):
    """The run cannot start (the GPU is too full, a hash differs): reported as `BLOCKED F-PRATE: ...`, nothing touched."""


# --- masking: a port of text.rs preprocess_with_nicknames -----------------------------------------------------------------

PLACEHOLDER_PATTERN = re.compile(r"[\[［]\s*(?:[Pp]\s*)?(\d+)\s*[\]］]")
RECRUIT_PATTERN = re.compile(r"@[A-Za-z0-9]+")
NUM_UNIT_PATTERN = re.compile(r"(\d+)(種|人|周|回)")  # \d is Unicode in Python and in Rust alike: ５周 matches
THINK_PATTERN = re.compile(r"(?s)<think>.*?</think>\s*")
HY_TOKEN_PATTERN = re.compile(r"<｜hy_[^｜<>]{1,64}｜>")
SPACE_BEFORE_PUNCT = re.compile(r"\s+([.!?,~])")
EXTRA_SPACES = re.compile(r"\s+")
JP_BRACKETS = ("【", "】", "「", "」", "『", "』", "（", "）", "〈", "〉", "《", "》", "［", "］")
EMOTE_TOKENS = ("[스티커]", "[이모지]")
IGNORED_BRACKETS = "【】「」『』（）〈〉《》"
UNIT_KO = {"種": "종", "人": "인", "周": "주"}  # anything else is 回 -> 회


def dictionary_from_pairs(mapping):
    """The app's `Dictionary::from(HashMap)`: longest key first by UTF-8 BYTES (not characters), then by key."""
    entries = [(ja, ko) for ja, ko in mapping.items() if ja]
    entries.sort(key=lambda e: (-len(e[0].encode("utf-8")), e[0]))
    return entries


def dictionary_from_json(data):
    """The app's `Dictionary::from_json_str` on a parsed `{category: {ja: ko}}`: drops empty keys, the brackets, non-string values."""
    flat = {}
    for inner in data.values():
        if not isinstance(inner, dict):
            continue
        for ja, ko in inner.items():
            if ja and ja not in IGNORED_BRACKETS and isinstance(ko, str):
                flat[ja] = ko
    return dictionary_from_pairs(flat)


class Placeholder(NamedTuple):
    id: int
    token: str
    kind: str  # dict, at, numunit, nickname, recruit, bracket, emote, typed
    replacement: str
    position: str  # start, middle or end of the masked line (its first occurrence)


@dataclass
class Shield:
    masked: str
    replacements: dict
    placeholders: tuple = field(default_factory=tuple)

    @classmethod
    def from_masked(cls, masked, replacements, kinds=None):
        """A shield for a masked line written by hand (tests, rows read back from a file); `kinds` maps id -> kind (default dict)."""
        ids = sorted({int(n) for n in re.findall(r"\[P(\d+)\]", masked)})
        kinds = kinds or {}
        return cls(masked, dict(replacements), tuple(
            Placeholder(i, f"[P{i}]", kinds.get(i, "dict"), replacements.get(f"[P{i}]", ""), _position(masked, f"[P{i}]")) for i in ids))


def _position(masked, token):
    at = masked.find(token)
    if at == 0:
        return "start"
    return "end" if at + len(token) == len(masked) else "middle"


class _Masker:
    def __init__(self, text):
        self.pieces = [("t", text)]
        self.replacements, self.kinds = {}, {}

    def _new(self, replacement, kind):
        token = f"[P{len(self.replacements)}]"
        self.replacements[token] = replacement
        self.kinds[token] = kind
        return token

    def literal(self, target, replacement, kind):
        if not target or not any(k == "t" and target in v for k, v in self.pieces):
            return
        token = self._new(replacement, kind)
        out = []
        for k, v in self.pieces:
            if k != "t":
                out.append((k, v))
                continue
            parts = v.split(target)
            for n, part in enumerate(parts):
                if part:
                    out.append(("t", part))
                if n < len(parts) - 1:
                    out.append(("p", token))
        self.pieces = out

    def regex(self, pattern, replace, kind):
        out = []
        for k, v in self.pieces:
            if k != "t":
                out.append((k, v))
                continue
            last = 0
            for m in pattern.finditer(v):
                if v[last:m.start()]:
                    out.append(("t", v[last:m.start()]))
                out.append(("p", self._new(replace(m), kind)))
                last = m.end()
            if v[last:]:
                out.append(("t", v[last:]))
        self.pieces = out

    def finish(self):
        masked = "".join(v for _, v in self.pieces)
        placeholders = tuple(
            Placeholder(int(t[2:-1]), t, self.kinds[t], r, _position(masked, t)) for t, r in self.replacements.items())
        return Shield(masked, self.replacements, placeholders)


def nicknames_in(message, cache):
    """The cached nicknames found in `message`, longest first by UTF-8 bytes (the app's `nicknames_in`)."""
    found = [(ja, romaji) for ja, romaji in cache.items() if ja in message]
    found.sort(key=lambda e: (-len(e[0].encode("utf-8")), e[0]))
    return found


def mask(line, dictionary, nicknames):
    """The app's `preprocess_text`, step for step and in its order: a typed placeholder, emote tokens, the Japanese brackets,
    nicknames, ASCII recruit tags, dictionary terms (longest first), number+unit. `dictionary` is a sorted list of (ja, ko)
    pairs (dictionary_from_pairs / _json), `nicknames` a {ja: romaji} cache."""
    m = _Masker(line)
    m.regex(PLACEHOLDER_PATTERN, lambda c: c.group(0), "typed")
    for token in EMOTE_TOKENS:
        m.literal(token, token, "emote")
    for bracket in JP_BRACKETS:
        m.literal(bracket, bracket, "bracket")
    for ja, romaji in nicknames_in(line, nicknames):
        m.literal(ja, romaji, "nickname")
    tags = RECRUIT_PATTERN.findall(line)
    for n, tag in enumerate(tags):  # `dedup` drops only consecutive duplicates
        if n == 0 or tags[n - 1] != tag:
            m.literal(tag, tag, "recruit")
    for ja, ko in dictionary:
        m.literal(ja, ko, "at" if ja == "＠" else "dict")
    m.regex(NUM_UNIT_PATTERN, lambda c: f"{c.group(1)}{UNIT_KO.get(c.group(2), '회')}", "numunit")
    return m.finish()


def clean_output(text):
    """The first two steps of the app's `postprocess_text`: strip <think>..</think> and every Hy special token."""
    return HY_TOKEN_PATTERN.sub("", THINK_PATTERN.sub("", text))


def restore(text, replacements):
    """The app's `postprocess_text` (v0.7.1): a placeholder with or without its P, any spacing, case or width, is replaced when
    this line issued its number, else left as written; then the spacing clean-up."""
    text = PLACEHOLDER_PATTERN.sub(lambda c: replacements.get(f"[P{c.group(1)}]", c.group(0)), clean_output(text))
    return EXTRA_SPACES.sub(" ", SPACE_BEFORE_PUNCT.sub(r"\1", text)).strip()


# --- prompt and request: a port of text.rs translation_prompt / completion_request ------------------------------------------


class HintTable(NamedTuple):
    entries: tuple
    cap: int


@functools.lru_cache(maxsize=None)
def load_hint_table(path=None):
    with open(path or os.path.join(config.HINT_DIR, "s4.json"), encoding="utf-8") as f:
        data = json.load(f)
    entries = tuple(glossary.HintEntry(e["ja"], e["ko"], e["kind"], (), e["quiet"]) for e in data["entries"])
    return HintTable(entries, data["cap"])


def sanitize_input(text):
    """Chat text must not carry a Hy special token: removed until nothing changes."""
    while True:
        cleaned = HY_TOKEN_PATTERN.sub("", text)
        if cleaned == text:
            return text
        text = cleaned


def hints_for(line, table=None):
    """The app's `match_hints` on the (masked) line: a tuple of (ja, ko)."""
    table = table or load_hint_table()
    return tuple((h.ja, h.ko) for h in glossary.match_hints(sanitize_input(line), table.entries, table.cap))


def prompt_for(line, hinted=True, table=None):
    """The whole string the app sends for the masked `line`; `hinted=False` forces the plain prompt (no hints)."""
    line = sanitize_input(line)
    return export_hint_table.app_prompt(line, list(hints_for(line, table)) if hinted else [])


def prompts_of(masked, table=None):
    return (PLAIN, HINTED) if hints_for(masked, table) else (PLAIN,)


def output_token_limit(masked):
    return min(512, max(64, len(masked) * 3 + 32))


def request_body(masked, seed, hinted=True, table=None):
    """The app's `/completion` body for the masked line, plus the seed (the one addition)."""
    limit = output_token_limit(masked)
    return {"prompt": prompt_for(masked, hinted, table), "stream": False, "temperature": 0.1, "n_predict": limit,
            "max_tokens": limit, "stop": [EOS], "seed": seed}


# --- the classifier ----------------------------------------------------------------------------------------------------------

_SCAN = re.compile(
    r"(?P<read>[\[［]\s*(?:[Pp]\s*)?(?P<rn>\d+)\s*[\]］])"  # what the app reads
    r"|(?P<wrap>[(（【〈<＜{｛]\s*[Pp]?\s*(?P<wn>\d+)\s*[)）】〉>＞}｝])"  # other brackets: not read
    r"|(?P<open>[\[［]\s*[Pp]\s*(?P<on>\d+))"  # `[P1` never closed
    r"|(?<![A-Za-z0-9])(?P<bare>[Pp]\s*(?P<bn>\d+))"  # `P1` without brackets
)


@dataclass
class Classification:
    labels: dict  # issued id -> exact | tolerant | bare | other | dropped (of its first occurrence)
    dropped_text: set  # the dropped ids whose replacement text is still in the output
    duplicated: bool
    foreign: bool
    swapped: bool
    limit: bool
    restores: bool  # the v0.7.1 app shows every term right
    clean: bool
    restored: str


def _events(raw):
    """Every number-bearing form in the cleaned output, in order: (form, digits)."""
    found = []
    for m in _SCAN.finditer(clean_output(raw)):
        if m.group("read"):
            text, digits = m.group("read"), m.group("rn")
            form = "exact" if text == f"[P{digits}]" else "tolerant" if re.search(r"[Pp]", text) else "bare"
        else:
            form, digits = "other", m.group("wn") or m.group("on") or m.group("bn")
        found.append((form, digits))
    return found


def classify(shield, raw, limit=False):
    """What the model did with each placeholder this line issued, and line flags (see the report's legend)."""
    events = _events(raw)
    issued = [p.id for p in shield.placeholders]
    labels, dropped_text = {}, set()
    for p in shield.placeholders:
        mine = [form for form, digits in events if digits == str(p.id)]
        labels[p.id] = mine[0] if mine else "dropped"
        if not mine and p.replacement and p.replacement in clean_output(raw):
            dropped_text.add(p.id)
    reads = [digits for form, digits in events if form != "other"]
    foreign = any(d not in {str(i) for i in issued} for d in reads)
    duplicated = any(sum(digits == str(p.id) for _, digits in events) > shield.masked.count(p.token) for p in shield.placeholders)
    order = sorted(issued, key=lambda i: shield.masked.find(f"[P{i}]"))
    seen = [int(d) for d in reads if d in {str(i) for i in issued}]
    swapped = len(seen) == len(set(seen)) == len(issued) and set(seen) == set(issued) and seen != order
    restores = not foreign and all(label in ("exact", "tolerant", "bare") for label in labels.values())
    clean = restores and not duplicated and not swapped
    return Classification(labels, dropped_text, duplicated, foreign, swapped, limit, restores, clean,
                          restore(raw, shield.replacements))


# --- statistics and the report ----------------------------------------------------------------------------------------------


def wilson(k, n, z=1.959964):
    """The Wilson score interval of k of n, 95 % by default."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def make_row(model, line_id, prompt, seed, shield, output, stop):
    """One request's raw record: enough to classify it again from the file alone."""
    return {"model": model, "line": line_id, "prompt": prompt, "seed": seed, "masked": shield.masked,
            "placeholders": [p._asdict() for p in shield.placeholders], "output": output, "stop": stop}


def shield_of_row(row):
    ps = tuple(Placeholder(**p) for p in row["placeholders"])
    return Shield(row["masked"], {p.token: p.replacement for p in ps}, ps)


COUNT_KEYS = ("issued", "exact", "tolerant", "bare", "other", "dropped", "dropped_text", "restored")
LINE_KEYS = ("runs", "all_exact", "any_bare", "restores", "clean", "duplicated", "swapped", "foreign", "limit", "retrainable")


def _add(table, key, label, dropped_text):
    cell = table.setdefault(key, dict.fromkeys(COUNT_KEYS, 0))
    cell["issued"] += 1
    cell[label] += 1
    cell["dropped_text"] += dropped_text
    cell["restored"] += label in ("exact", "tolerant", "bare")


def aggregate(rows):
    """Counts per (model, prompt, kind), per position, per line, and the pooled numbers; raw rows in, plain dicts out."""
    out = {"by_kind": {}, "by_position": {}, "by_line": {}, "pooled": {}, "samples": {}, "models": []}
    for row in rows:
        shield, model, prompt = shield_of_row(row), row["model"], row["prompt"]
        result = classify(shield, row["output"], row["stop"] == "limit")
        if model not in out["models"]:
            out["models"].append(model)
        several = len(shield.placeholders) >= 3
        for p in shield.placeholders:
            label, text = result.labels[p.id], p.id in result.dropped_text
            _add(out["by_kind"], (model, prompt, p.kind), label, text)
            _add(out["by_position"], (model, prompt, p.position), label, text)
            if several:
                _add(out["by_position"], (model, prompt, "several"), label, text)
            if row["line"] not in KADE_IDS:
                out["samples"].setdefault(label, (model, row["line"], prompt, row["seed"], shield.masked, row["output"]))
        labels = result.labels.values()
        line = out["by_line"].setdefault((model, prompt, row["line"]), dict.fromkeys(LINE_KEYS, 0))
        line["runs"] += 1
        line["all_exact"] += all(v == "exact" for v in labels)
        line["any_bare"] += "bare" in labels
        line["restores"] += result.restores
        line["clean"] += result.clean
        line["duplicated"] += result.duplicated
        line["swapped"] += result.swapped
        line["foreign"] += result.foreign
        line["limit"] += result.limit
        hard = bool({"other", "dropped"} & set(labels)) or result.duplicated or result.swapped or result.foreign
        line["retrainable"] += hard
        pooled = out["pooled"].setdefault((model, prompt), dict.fromkeys(("runs", "retrainable", "issued", "bare"), 0))
        pooled["runs"] += 1
        pooled["retrainable"] += hard
        pooled["issued"] += len(shield.placeholders)
        pooled["bare"] += sum(v == "bare" for v in labels)
    out["models"].sort(key=lambda m: (["r3", "r2"].index(m) if m in ("r3", "r2") else 9, m))
    return out


def _pct(k, n):
    return "n/a" if not n else f"{100 * k / n:.1f}"


def _ci(k, n):
    lo, hi = wilson(k, n)
    return "n/a" if not n else f"{_pct(k, n)} ({100 * lo:.1f}-{100 * hi:.1f})"


def _count_row(head, cell):
    if not cell or not cell["issued"]:
        return f"| {head} | " + " | ".join(["n/a"] * 8) + " |"
    c = cell
    return (f"| {head} | {c['issued']} | {c['exact']} | {c['tolerant']} | {c['bare']} | {c['other']} | "
            f"{c['dropped']} ({c['dropped_text']}) | {_ci(c['bare'], c['issued'])} | {_pct(c['restored'], c['issued'])} |")


COUNT_HEAD = ("| placeholders | exact | tolerant | bare | other | dropped (Korean still there) | bare % (95 % CI) | restores % |\n"
              "|---|---|---|---|---|---|---|---|")


def render_markdown(summary, setup):
    """The report: setup, Tables A (kind), B (position), C (line), the reading, a raw output per label (made-up lines only)."""
    models = summary["models"]
    prompts = (PLAIN, HINTED)
    kinds = list(KINDS) + sorted({k[2] for k in summary["by_kind"]} - set(KINDS))
    lines = ["# Placeholder P rate: Hy-MT3 r3 and r2, q4_k_m, the app's sampling", ""]
    lines += ["## Setup", ""] + [f"- {k}: {v}" for k, v in (setup or {}).items()] + [""]
    lines += ["Labels, per issued placeholder (first occurrence in the output): `exact` = `[Pn]`; `tolerant` = the app's pattern with a P "
              "but not exact (`[ p1 ]`, `［P1］`); `bare` = the pattern without the P (`[1]`), restored by the app since v0.7.1; "
              "`other` = a form the app does not read (`(P1)`, `P1`, `[P1`); `dropped` = the number is nowhere. `restores %` = "
              "placeholders labelled exact, tolerant or bare (what the v0.7.1 app shows right).", ""]
    lines += ["## Table A: per placeholder kind", "", "| model | prompt | kind " + COUNT_HEAD]
    for model in models:
        for prompt in prompts:
            for kind in kinds:
                lines.append(_count_row(f"{model} | {prompt} | {kind}", summary["by_kind"].get((model, prompt, kind))))
    lines += ["", "## Table B: per position, and lines with 3 or more placeholders", "", "| model | prompt | position " + COUNT_HEAD]
    for model in models:
        for prompt in prompts:
            for pos in ("start", "middle", "end", "several"):
                lines.append(_count_row(f"{model} | {prompt} | {pos}", summary["by_position"].get((model, prompt, pos))))
    lines += ["", "## Table C: per line (R1, R2: counts only)", "",
              "| model | prompt | line | runs | all exact | any bare | restores | clean | duplicated | swapped | foreign | limit |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (model, prompt, line), c in sorted(summary["by_line"].items(), key=lambda kv: (models.index(kv[0][0]), kv[0][1], kv[0][2])):
        lines.append(f"| {model} | {prompt} | {line} | {c['runs']} | {c['all_exact']} | {c['any_bare']} | {c['restores']} | "
                     f"{c['clean']} | {c['duplicated']} | {c['swapped']} | {c['foreign']} | {c['limit']} |")
    lines += ["", "## Reading", ""]
    for model in models:
        pooled = [summary["pooled"].get((model, p)) for p in prompts]
        issued, bare = sum(p["issued"] for p in pooled if p), sum(p["bare"] for p in pooled if p)
        runs, hard = sum(p["runs"] for p in pooled if p), sum(p["retrainable"] for p in pooled if p)
        lines.append(f"- {model}: bare {bare} of {issued} placeholders ({_ci(bare, issued)} %); runs with a form the app cannot "
                     f"restore, a drop, a duplicate, a swap or a foreign number (what a retrain could still buy): {hard} of {runs} "
                     f"({_pct(hard, runs)} %)")
        for prompt, p in zip(prompts, pooled):
            if p:
                lines.append(f"  - {prompt}: bare {p['bare']} of {p['issued']} ({_ci(p['bare'], p['issued'])} %), "
                             f"{p['retrainable']} of {p['runs']} runs not recoverable")
    by_line = summary["by_line"]
    for model in models:
        paired = [line for (m, p, line) in by_line if m == model and p == HINTED]
        if paired:
            lines.append(f"- {model}, the same line plain / hinted (runs with a bare form, of 20): " + ", ".join(
                f"{line} {by_line[(model, PLAIN, line)]['any_bare']}/{by_line[(model, HINTED, line)]['any_bare']}" for line in sorted(paired)))
        top = sorted(((c["any_bare"] / c["runs"], line, prompt) for (m, prompt, line), c in by_line.items() if m == model), reverse=True)[:3]
        lines.append(f"- {model}, the lines with the most runs holding a bare form: " + ", ".join(
            f"{line} {prompt} {_pct(round(share * by_line[(model, prompt, line)]['runs']), by_line[(model, prompt, line)]['runs'])} %"
            for share, line, prompt in top))
    lines += ["", "Caveat: at temperature 0.1 the 20 seeds of one line mostly repeat each other (a line is nearly all or nothing), so the "
              "intervals above treat them as independent and are narrower than the uncertainty over lines: there are only "
              f"{len({line for _, _, line in by_line})} lines."]
    lines += ["", "## Raw outputs", "", "One per label, made-up lines only (masked line, then the model's raw output).", ""]
    for label in ("exact", "tolerant", "bare", "other", "dropped"):
        if label in summary["samples"]:
            model, line, prompt, seed, masked, output = summary["samples"][label]
            lines.append(f"- {label}: {model} {prompt} `{line}` seed {seed}: `{masked}` -> `{output}`")
    return "\n".join(lines) + "\n"


# --- the server: its own process, killed by its own pid only ------------------------------------------------------------------


def server_argv(exe, gguf, port):
    """The app's flags (server_manager.rs) at the top GPU tier, plus `-dev Vulkan0` (selects the 4080; no sampling change)."""
    return [exe, "-m", gguf, "--port", str(port), "-dev", "Vulkan0", "-ngl", "99", "-c", "1536", "-b", "64", "-ub", "64",
            "-t", "4", "--parallel", "1"]


def free_port():
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != 8080:
            return port


def parse_nvidia_smi(text):
    used, free = (int(x) for x in text.strip().splitlines()[0].split(","))
    return used, free


def read_vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return parse_nvidia_smi(out)


def check_free_vram(free, used):
    if free < MIN_VRAM_FREE_MIB:
        raise Blocked(f"GPU holds {used:,} MiB, need {MIN_VRAM_FREE_MIB:,} MiB free")


def kill_command(pid):
    """Last resort only, by pid: never by image name (the app may be running its own llama-server)."""
    return ["taskkill", "/PID", str(pid), "/F"]


def stop_server(proc, pid):
    """Stop the process this script started: terminate, then kill after 10 s. Refuses a pid that is not the handle's."""
    if proc.pid != pid:
        raise ValueError(f"refusing to stop pid {pid}: the server this run started has pid {proc.pid}")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out.split()


# --- the driver (model part: needs the GPU) -------------------------------------------------------------------------------------


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def call(port, path, body=None, timeout=REQUEST_TIMEOUT_S):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(port, proc):
    deadline = time.time() + HEALTH_TIMEOUT_S
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.poll()} before it was healthy")
        try:
            if call(port, "/health", timeout=5).get("status") == "ok":
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server was not healthy in time")


def check_bos_once(port, prompt):
    """The GGUF adds no BOS and the prompt carries the literal one: exactly one BOS id, first."""
    bos = call(port, "/tokenize", {"content": "<｜hy_begin▁of▁sentence｜>", "add_special": False, "parse_special": True})["tokens"][0]
    ids = call(port, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
    assert ids[0] == bos and ids.count(bos) == 1, f"BOS is not exactly once: {ids[:4]}"


def build_cells(dictionary, nicknames, kade_lines, table=None):
    """(line id, shield, prompts) for the 12 made-up lines and, when given, Kade's two (asserted against the masked form
    the app made, which is in the file next to the line)."""
    cells = []
    for item in MADE_UP_LINES:
        shield = mask(item["line"], dictionary, nicknames)
        assert prompts_of(shield.masked, table) == item["prompts"], item["id"]
        cells.append((item["id"], shield, item["prompts"]))
    for line_id, item in sorted((kade_lines or {}).items()):
        shield = mask(item["line"], dictionary, nicknames)
        assert shield.masked == item["masked"], f"{line_id}: the port masks it differently from the app"
        cells.append((line_id, shield, prompts_of(shield.masked, table)))
    return cells


def _done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["line"], r["prompt"], r["seed"]) for r in map(json.loads, filter(None, f.read().splitlines()))}


def run_model(name, gguf, args, cells, meta, out_dir):
    if name in EXPECTED_GGUF_SHA256:
        actual = sha256_file(gguf)
        if actual != EXPECTED_GGUF_SHA256[name]:
            raise Blocked(f"{name}: {gguf} has sha256 {actual}, expected {EXPECTED_GGUF_SHA256[name]}")
    used, free = read_vram()
    check_free_vram(free, used)
    port = free_port()
    log = open(os.path.join(out_dir, f"server-{name}.log"), "wb")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(server_argv(args.server, gguf, port), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    entry = meta.setdefault("models", {}).setdefault(name, {})
    entry.update(gguf_sha256=EXPECTED_GGUF_SHA256.get(name, "unchecked")[:12], pid=proc.pid, port=port, vram_before_mib=[used, free])
    with open(os.path.join(out_dir, "server.pid"), "w") as f:
        f.write(str(proc.pid))
    started = time.time()
    try:
        wait_health(port, proc)
        entry["props_default_generation_settings"] = call(port, "/props").get("default_generation_settings")
        probe = request_body(cells[0][1].masked, 0, False)  # the same line and seed twice: reported, not blocking
        entry["deterministic"] = call(port, "/completion", probe)["content"] == call(port, "/completion", probe)["content"]
        raw_path = os.path.join(out_dir, f"raw-{name}.jsonl")
        done, count, failures = _done_keys(raw_path), 0, 0
        for line_id, shield, prompts in cells:
            for prompt in prompts:
                check_bos_once(port, prompt_for(shield.masked, prompt == HINTED))
                for seed in range(args.seeds):
                    if (line_id, prompt, seed) in done:
                        continue
                    try:
                        r = call(port, "/completion", request_body(shield.masked, seed, prompt == HINTED))
                    except OSError as error:
                        failures += 1
                        if failures >= 3:
                            raise RuntimeError(f"3 failed requests in a row: {error}") from error
                        continue
                    failures = 0
                    row = make_row(name, line_id, prompt, seed, shield, r["content"].strip(), r.get("stop_type", ""))
                    with open(raw_path, "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        entry["requests"] = count
        wanted = sum(len(prompts) for _, _, prompts in cells) * args.seeds
        entry["missing"] = wanted - len(_done_keys(raw_path))  # a failed request is skipped, so say when any is missing
        if entry["missing"]:
            print(f"{name}: {entry['missing']} of {wanted} requests are missing: run again to fill them")
    finally:
        stop_server(proc, proc.pid)
        log.close()
        entry["seconds"] = round(time.time() - started)
        entry["pid_gone"] = not pid_alive(proc.pid)
        entry["vram_after_mib"] = list(read_vram())
        print(f"{name}: pid {proc.pid} gone={entry['pid_gone']} vram after {entry['vram_after_mib']}")


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(FIXTURE_DIR, "app_run_lines.json"), encoding="utf-8") as f:
        fixture = json.load(f)
    if args.dict:
        with open(args.dict, encoding="utf-8") as f:
            dictionary = dictionary_from_json(json.load(f))
    else:
        dictionary = dictionary_from_pairs(fixture["dictionary"])
    kade = None
    if args.kade_lines:
        with open(args.kade_lines, encoding="utf-8") as f:
            kade = json.load(f)
    cells = build_cells(dictionary, NICKNAMES, kade)
    models = [g.split("=", 1) for g in args.gguf]
    if args.smoke:
        cells, models, args.seeds = [c for c in cells if c[0] == "d1"], models[:1], 3
    meta_path = os.path.join(args.out, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    meta.update(seeds=args.seeds, server_sha256=sha256_file(args.server)[:12], stream_sha=STREAM_SHA[:12],
                hint_table_sha256=sha256_file(os.path.join(config.HINT_DIR, "s4.json"))[:12],
                dictionary_sha256=sha256_file(args.dict)[:12] if args.dict else "fixture subset",
                flags=" ".join(server_argv("llama-server.exe", "<gguf>", "<port>")[3:]),
                lab_sha=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    if sha256_file(args.server) != SERVER_EXE_SHA256:
        raise Blocked("llama-server.exe is not the app's pinned b8157 binary")
    for name, gguf in models:
        try:
            run_model(name, gguf, args, cells, meta, args.out)
        finally:  # what was learned about the server is kept even when the model's run stops
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
    if args.smoke:
        with open(os.path.join(args.out, f"raw-{models[0][0]}.jsonl"), encoding="utf-8") as f:
            print(f.readline().strip())


def cmd_report(args):
    rows = []
    for name in sorted(os.listdir(args.input)):
        if name.startswith("raw-") and name.endswith(".jsonl"):
            with open(os.path.join(args.input, name), encoding="utf-8") as f:
                rows += [json.loads(line) for line in f if line.strip()]
    meta_path = os.path.join(args.input, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    setup = {k: v for k, v in meta.items() if k != "models"}
    for name, entry in meta.get("models", {}).items():
        setup[f"model {name}"] = json.dumps({k: v for k, v in entry.items() if k != "props_default_generation_settings"})
    props = next((e.get("props_default_generation_settings") for e in meta.get("models", {}).values()), None)
    setup["requests"] = len(rows)
    if props:
        setup["server defaults (not sent)"] = json.dumps(
            {k: v for k, v in (props.get("params") or props).items() if k in ("top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n")})
    text = render_markdown(aggregate(rows), setup)
    out = args.out or os.path.join(config.BASE_DIR, ".memory", "reference", f"placeholder-p-rate-{time.strftime('%Y-%m')}.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="start its own llama-server per model and send every request")
    run.add_argument("--out", required=True)
    run.add_argument("--server", required=True, help="the app's b8157 llama-server.exe")
    run.add_argument("--gguf", action="append", required=True, metavar="NAME=PATH", help="r3=<path>, then r2=<path>")
    run.add_argument("--dict", help="the app's custom_dict.json (default: the fixture's subset)")
    run.add_argument("--kade-lines", help='{"R1": {"line": ..., "masked": ...}, ...}: real lines, never committed')
    run.add_argument("--seeds", type=int, default=20)
    run.add_argument("--smoke", action="store_true", help="line d1, 3 seeds, the first model only; prints one raw row")
    run.set_defaults(func=cmd_run)
    rep = sub.add_parser("report", help="write the markdown report from the raw files")
    rep.add_argument("--in", dest="input", required=True)
    rep.add_argument("--out", help="default .memory/reference/placeholder-p-rate-<YYYY-MM>.md")
    rep.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Blocked as blocked:
        print(f"BLOCKED F-PRATE: {blocked}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
