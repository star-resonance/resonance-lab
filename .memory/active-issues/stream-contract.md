# Contract with resonance-stream

**Decision (maintainer, 2026-10-01): this repo owns the prompt.** resonance-stream changes
its `translation_prompt` (`crates/core/src/text.rs`) to whatever this repo trains on, in
its own PR, after the training format is settled here.
Current model Hy-MT3-1.8B: section 0 is the pinned prompt; sections 1-2 are TranslateGemma history.

## 0 · Hy-MT3-1.8B: what the app sends

Pinned 2026-12-05 (MT3-5, star-resonance/tasks#63; maintainer's picks in tasks#55: no `[P0]` rule, temperature 0.1).
resonance-stream copies this section (MT3-6), never decides it.

**The two strings** (`\n` = newline, `{line}` = the line after the app's shield and `sanitize_input`; no trailing newline):

Plain, for a line with no hint (and the fallback when the table is missing):
```
<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following text into Korean. Note that you should only output the translated result without any additional explanation:\n\n{line}<｜hy_Assistant｜>
```
Hinted, for a line with 1 to 5 hints, one `{ja} translates to {ko}` line each, a blank line after them ("must ONLY"):
```
<｜hy_begin▁of▁sentence｜><｜hy_User｜>Reference the following translations:\n{ja1} translates to {ko1}\n{ja2} translates to {ko2}\n\nTranslate the following text into Korean. Note that you must ONLY output the translated result without any additional explanation:\n\n{line}<｜hy_Assistant｜>
```
Made-up example, line `今日は月影と光盾で行く` (case `two` of `configs/hints/s4.cases.json`, which holds it as `prompt`):
```
<｜hy_begin▁of▁sentence｜><｜hy_User｜>Reference the following translations:\n月影 translates to 월광\n光盾 translates to 광휘\n\nTranslate the following text into Korean. Note that you must ONLY output the translated result without any additional explanation:\n\n今日は月影と光盾で行く<｜hy_Assistant｜>
```
The text between `<｜hy_User｜>` and `<｜hy_Assistant｜>` is `prompts.build_prompt("hy", "ja-ko", line)` (plain) and
`prompts.build_prompt("hy-term", "ja-ko", line, terms=hints)` (hinted): the single source, what training saw (PRM-1: matched rows
hinted except 25 % kept plain by `sha256(line) mod 100 < 25`; unmatched rows plain). `scripts/export_hint_table.app_prompt` builds
the whole string. No system prompt. The app has no 25 % rule: a line with a hint always gets the hinted string.

| piece | text | id |
|---|---|---|
| BOS | `<｜hy_begin▁of▁sentence｜>` | 120000 |
| User | `<｜hy_User｜>` | special |
| Assistant | `<｜hy_Assistant｜>` | special |
| eos | `<｜hy_place▁holder▁no▁2｜>` | 120020 |
| pad | — | 120002 |

Source: llama-server `/props` of the Hy-MT3-1.8B GGUF (MT3-4, resonance-stream#271).

**When each is sent (the matching rule, in the app's order).**
1. The app's shield first (`preprocess_text`: emotes, brackets, nicknames, recruit tags, the app's own dictionary
   `metadata/custom_dict.json` plus the user's edits, number units): shielded names are `[Pn]` placeholders in the masked line.
2. `sanitize_input`: strip the four Hy token strings (BOS, User, Assistant, eos of the table above).
3. Match on the sanitized masked line, **NFKC for matching only** (the line in the prompt stays as it is): plain substring search
   over the hint table; longest match first, then leftmost, no overlaps; one entry once per line; `quiet` entries cover their span
   but are never shown; more than 5 shown -> the 5 longest (ties: leftmost); printed in order of first appearance. This is
   `glossary.match_hints` (cap 5), ported exactly; `s4.cases.json` holds its expected output on 11 made-up lines.
4. No hint -> plain string; 1 to 5 hints -> hinted string.

The app's dictionary always wins for the names it holds (they are gone from the line before matching); a hint appears only for a
glossary name the dictionary does not shield. Both forms are in distribution (training had names in the open). The hint cache key
stays the masked line: hints are a pure function of it and of the table.

**The hint table and how the repositories stay in sync.**
- Source of truth: the shipped glossary `configs/glossary/s4.json` (doc version 2.5.1), never the user's dictionary.
- `python scripts/export_hint_table.py --glossary configs/glossary/s4.json` (`--check` compares) writes
  `configs/hints/s4.json` (format 1: `glossary_season`, `glossary_doc_version`, `cap` 5, `entries` of `ja` (NFKC), `ko`, `kind`
  official|chat|required, `quiet`, sorted by `ja` code point; 103 entries, 89 shown, 14 quiet; 2.5.0 added ナイトメア, メア, 周回, 重し買った and changed 金ナッポ → 금나뽀, 銀ナッポ → 은나뽀; 2.5.1 added 金ナポ, 金なっぽ, 銀ナポ, 銀なっぽ, 金銀ナッポ → 금은나뽀) and `configs/hints/s4.cases.json`
  (format 1: `cases` of `name`, `line`, `hints` [[ja, ko], ...], and `prompt` on `plain` and `two`). UTF-8, LF, 1-space indent,
  trailing newline. A reader refuses any other format number.
- sha256 of each file's bytes, pinned in `tests/test_hint_table.py`:
  - `configs/hints/s4.json`: `25c94116170d9314be3c9c90117f47330adc17facdc5a052aba2b2e4990be8c2`
  - `configs/hints/s4.cases.json`: `c7412485ae940452fb0e9210cb406d27888f1aca3acde84837f0026f08a2fa2c`
- Sync rule: a PR that changes `configs/glossary/*.json` regenerates both files and the two constants in the same PR (the test
  fails until it does and prints the new hashes), updates the hashes here, and names them in its description; the dispatcher then
  opens a resonance-stream task. resonance-stream copies both files unchanged, `include_str!`s them, pins the same two hashes and
  runs every case through its matcher. NOT VERIFIED: that the two repositories agree is checked by hand through these hashes,
  not by a cross-repository test.

**BOS.** Once, from the client, as the literal text at the start. The GGUF has no `tokenizer.ggml.add_bos_token` key (Tencent's
says `add_bos_token = false`), so llama-server adds none. MT3-4 asserted via `/tokenize` that BOS is the first token exactly once.

**Stop.** eos 120020 (the server's EOG; every MT3-4 check line ended `stop_type eos` with no stop strings). A `stop` list of
exactly `["<｜hy_place▁holder▁no▁2｜>"]` is allowed, not needed. The Gemma strings (`<end_of_turn>`, `<eos>`) go. The load-log
warning `special_eos_id is not in special_eog_ids` is expected and harmless.

**Sanitize.** Strip `<｜hy_begin▁of▁sentence｜>`, `<｜hy_User｜>`, `<｜hy_Assistant｜>`, `<｜hy_place▁holder▁no▁2｜>` from the line.
The hint table needs none: `tests/test_hint_table.py` asserts no entry holds a Hy token string.

**Sampling.** `temperature 0.1`, no `top_p`, `top_k` or `repeat_penalty`; `n_predict` from `output_token_limit` (64..512). Every
check (MT3-4, temperature 0.1) and eval (MT3-2, resonance-lab#130, PRM-1: greedy) ran so. Tencent's card sampling (0.7 / top_p
0.6 / top_k 20 / repetition_penalty 1.05; its `generation_config.json` says top_p 0.8) is not used. NOT VERIFIED: Tencent's
sampling on the fine-tuned model.

**`[P0]`.** No placeholder rule in either prompt (maintainer, tasks#55, option A): the app sends what training saw. 2 of 2
made-up check lines kept `[P0]`/`[P1]` without it (MT3-4, plain prompt). Since v0.7.1 (resonance-stream#458, tasks#90) the app's
restore, `PLACEHOLDER_PATTERN` = `[\[［]\s*(?:[Pp]\s*)?(\d+)\s*[\]］]` in `crates/core/src/text.rs`, reads `[P 0]`, `[p0]`, `［P0］` and a
bare `[0]` / `［0］` / `[ 0 ]` as the placeholder of that number when the line issued it (v0.7.0 read only the form with a `P`); a
number it never issued (`[99]`, `[P99]`, `[01]`, `[１]`) is left as written, and a bare `[n]` the player typed is shielded first, as
a typed `[P0]` always was. The app still sends `[P<n>]`. r3 q4_k_m hands back the bare form for 133 of 780 placeholders (17.1 %),
r2 for 0; all restored: `.memory/reference/placeholder-p-rate-2026-12.md`. A later loss is fixed by retraining with
placeholder lines, not by a prompt rule. NOT VERIFIED: a hinted line that also holds a `[Pn]` (re-check after MT3-3b).

**Server.** `llama.cpp b8157 (2943210c1)`, `-c 1536 -b 64 -ub 64 -t 4 --parallel 1`, no `--jinja`, `/completion` with the whole
string. Size: the hinted prompt with the table's 5 longest shown entries and an empty line is 538 UTF-8 bytes (plain: 201), so
at most 538 tokens for a byte-level tokenizer (PRM-1 measured at most 34 tokens a hint); with the 512-token output that leaves
at least 486 tokens of 1536 for the line. Every case of `s4.cases.json` fits.

**What MT3-6 copies.** MT3-6a (plain): `translation_prompt(line)` = the plain string with `sanitize_input(line)`, goldens for a
plain line and one with `[P0]` (whole string, BOS first, `\n\n` before the line, `<｜hy_Assistant｜>` last); `sanitize_input`
strips the four Hy strings; `completion_request` with temperature 0.1 only, `n_predict` from `output_token_limit`, the stop
above or none, the Gemma strings gone; BOS once (a `/tokenize` check as MT3-4); `postprocess_text` strips the Hy specials, the
`[P0]` restore stays (since v0.7.1 it also reads a bare `[0]`, see the `[P0]` paragraph above); no `[P0]` rule; D-29 amended. MT3-6b (hints): the matcher equal to `glossary.match_hints`, a copy of
both files with the two hashes, every case of `s4.cases.json` and its two prompt goldens. MT3-8: the table hash and the glossary
doc version belong to "an app that speaks this prompt".

**Not verified.** The model inside the app (no app run); the `[P0]` rule on a hinted line (after MT3-3b); Tencent's sampling on
the fine-tuned model; that the hint table and the stream copy agree (pinned hash only); the hinted prompt on any model (MT3-3b
trains it).

## 1 · TranslateGemma-4B (superseded, history)

**Correction.** This section used to say the shipped model was trained on the raw Japanese line. That was read from
`experiment/translategemma`'s yaml and dataset names (`bp_translation_nosystem` = "no system prompt"), without the data file.
The maintainer's sample of the file the branch actually trained on (`raw/bp-training-dataset-final.jsonl`, hand-made, **not**
the output of that branch's `preprocess.py`) shows:

- `original` already holds the **TranslateGemma instruction + the line**; `translated` is the answer. So the user turn was
  (gemma3 template, LLaMA-Factory adds BOS once):

```
<start_of_turn>user
You are a professional Japanese (ja) to Korean (ko) translator. Your goal is to accurately convey the meaning and nuances of the original Japanese text while adhering to Korean grammar, vocabulary, and cultural sensitivities.
Produce only the Korean translation, without any additional explanations or commentary. Please translate the following Japanese text into Korean:
{line}<end_of_turn>
<start_of_turn>model
{korean}<end_of_turn>
```
- The file is **bidirectional**: every pair also appears reversed (ko→ja, instruction "...Korean (ko) to Japanese (ja)
  translator ... Please translate the following Korean text into Japanese:", answer = the Japanese line). Both directions
  are in the same file, doubling the rows.
- That instruction is the text TranslateGemma's own chat template builds from language codes, so `eval.py --prompt chat-template`
  for TG-4B **is** its training prompt: the baseline in `roadmap/zero-shot-results-2026-10-01.md` is like-for-like, and
  `--prompt training` (raw line) was never TG's training format.

The app sends (`translation_prompt`, pinned by `translation_prompt_is_pinned` there): `<bos><start_of_turn>user\n` + the
same instruction + the `[P0]` placeholder rule + the line. Remaining differences from training:

- the `[P0]` placeholder rule was never in training;
- the literal `<bos>` plus llama-server's own BOS is very likely a double BOS training never had — resonance-stream's open item **A4**
  (still unchecked);
- `main`'s Qwen3 pipeline (ChatML + Korean `config.INSTRUCTION`) is a third format; it is not what ships.

**This repo now builds that file's rows (2026-10-01):** `preprocess.py --format pair --prompt auto [--reverse]`, instruction
texts in `prompts.py` (TranslateGemma's copied from the maintainer's sample, Hy's = its documented default prompt), pinned in
`tests/test_prompts.py`. The pipeline's Preprocessing stage runs `--prompt auto` (style from `--model`'s template), no `--reverse`.
**Reverse rule (found 2026-10-01 in `experiment/translategemma` commit `aab6b66`, "process bidirectual training", pushed late):**
the ko→ja row is tried only for a row whose ja→ko direction passed, with its own filters, counted separately, sharing the
`seen_inputs` set: Korean (the input) must hold no kana/kanji, Japanese (the answer) no Hangeul — both can never fire after the
forward filters passed —, answer not 10x longer than the input, no recruitment spam (>150 chars, 2+ `ID:`), and the Korean input
must not already be a seen input. `preprocess.py --reverse` now does exactly that. The same commit raised `cutoff_len` 128 → 256
(our `translategemma-4b` profile had copied the older 128; fixed). The maintainer's sample, though, had a long recruitment line
without a reverse partner, which this rule would write: the sample was probably trimmed — unconfirmed.
Hy's ko→ja prompt is derived (README template, target "Japanese"), unverified.

**Next:** decide per model the exact prompt (instruction text, directions, `[P0]`), build it in a data-part stage (test first), pin
one sample's full text here, then resonance-stream copies it.

Superseded by section 0.

## 2 · Untranslated rows crashed the data stages — fixed on `main`

The app writes `translated: null` for lines never translated. `main`'s `preprocess.py`
copies the `null` into `output`, and `split_dataset.py` then fails
(`None.strip()` → `AttributeError`, reproduced 2026-10-01). `experiment/translategemma`'s
`preprocess.py` has the same bug (`data.get("translated", "").strip()` on `null`).
**Fixed on `main` (2026-10-01):** `preprocess.py` skips rows whose `original` or
`translated` is missing, `null` or blank and reports how many (tests in
`tests/test_preprocess.py`). `experiment/translategemma` still has it.
