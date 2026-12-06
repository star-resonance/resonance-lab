# Placeholder P rate: Hy-MT3 r3 and r2, q4_k_m, the app's sampling

## Setup

- seeds: 20
- server_sha256: cf47cb082d58
- stream_sha: adea0c39b78a
- hint_table_sha256: 25c94116170d
- dictionary_sha256: 438d0fe1aae1
- flags: --port <port> -dev Vulkan0 -ngl 99 -c 1536 -b 64 -ub 64 -t 4 --parallel 1
- lab_sha: dff1258
- model r3: {"gguf_sha256": "667a0a96f170", "pid": 53836, "port": 2352, "vram_before_mib": [3686, 12360], "deterministic": true, "requests": 380, "seconds": 25, "pid_gone": true, "vram_after_mib": [3451, 12595]}
- model r2: {"gguf_sha256": "0e4cc3c2d8e2", "pid": 53060, "port": 2812, "vram_before_mib": [3451, 12595], "deterministic": true, "requests": 380, "seconds": 25, "pid_gone": true, "vram_after_mib": [3402, 12644]}
- requests: 760
- server defaults (not sent): {"top_k": 40, "top_p": 0.949999988079071, "min_p": 0.05000000074505806, "repeat_last_n": 64, "repeat_penalty": 1.0}

Labels, per issued placeholder (first occurrence in the output): `exact` = `[Pn]`; `tolerant` = the app's pattern with a P but not exact (`[ p1 ]`, `［P1］`); `bare` = the pattern without the P (`[1]`), restored by the app since v0.7.1; `other` = a form the app does not read (`(P1)`, `P1`, `[P1`); `dropped` = the number is nowhere. `restores %` = placeholders labelled exact, tolerant or bare (what the v0.7.1 app shows right).

## Table A: per placeholder kind

| model | prompt | kind | placeholders | exact | tolerant | bare | other | dropped (Korean still there) | bare % (95 % CI) | restores % |
|---|---|---|---|---|---|---|---|
| r3 | plain | dict | 160 | 117 | 0 | 43 | 0 | 0 (0) | 26.9 (20.6-34.2) | 100.0 |
| r3 | plain | at | 120 | 85 | 0 | 35 | 0 | 0 (0) | 29.2 (21.8-37.8) | 100.0 |
| r3 | plain | numunit | 240 | 205 | 0 | 35 | 0 | 0 (0) | 14.6 (10.7-19.6) | 100.0 |
| r3 | plain | nickname | 80 | 80 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-4.6) | 100.0 |
| r3 | hinted | dict | 40 | 20 | 0 | 20 | 0 | 0 (0) | 50.0 (35.2-64.8) | 100.0 |
| r3 | hinted | at | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |
| r3 | hinted | numunit | 60 | 60 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-6.0) | 100.0 |
| r3 | hinted | nickname | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |
| r2 | plain | dict | 160 | 160 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-2.3) | 100.0 |
| r2 | plain | at | 120 | 120 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.1) | 100.0 |
| r2 | plain | numunit | 240 | 240 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-1.6) | 100.0 |
| r2 | plain | nickname | 80 | 80 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-4.6) | 100.0 |
| r2 | hinted | dict | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |
| r2 | hinted | at | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |
| r2 | hinted | numunit | 60 | 60 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-6.0) | 100.0 |
| r2 | hinted | nickname | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |

## Table B: per position, and lines with 3 or more placeholders

| model | prompt | position | placeholders | exact | tolerant | bare | other | dropped (Korean still there) | bare % (95 % CI) | restores % |
|---|---|---|---|---|---|---|---|
| r3 | plain | start | 140 | 140 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-2.7) | 100.0 |
| r3 | plain | middle | 360 | 260 | 0 | 100 | 0 | 0 (0) | 27.8 (23.4-32.6) | 100.0 |
| r3 | plain | end | 100 | 87 | 0 | 13 | 0 | 0 (0) | 13.0 (7.8-21.0) | 100.0 |
| r3 | plain | several | 360 | 300 | 0 | 60 | 0 | 0 (0) | 16.7 (13.2-20.9) | 100.0 |
| r3 | hinted | start | 20 | 20 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-16.1) | 100.0 |
| r3 | hinted | middle | 120 | 120 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.1) | 100.0 |
| r3 | hinted | end | 40 | 20 | 0 | 20 | 0 | 0 (0) | 50.0 (35.2-64.8) | 100.0 |
| r3 | hinted | several | 100 | 100 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.7) | 100.0 |
| r2 | plain | start | 140 | 140 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-2.7) | 100.0 |
| r2 | plain | middle | 360 | 360 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-1.1) | 100.0 |
| r2 | plain | end | 100 | 100 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.7) | 100.0 |
| r2 | plain | several | 360 | 360 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-1.1) | 100.0 |
| r2 | hinted | start | 20 | 20 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-16.1) | 100.0 |
| r2 | hinted | middle | 120 | 120 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.1) | 100.0 |
| r2 | hinted | end | 40 | 40 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-8.8) | 100.0 |
| r2 | hinted | several | 100 | 100 | 0 | 0 | 0 | 0 (0) | 0.0 (0.0-3.7) | 100.0 |

## Table C: per line (R1, R2: counts only)

| model | prompt | line | runs | all exact | any bare | restores | clean | duplicated | swapped | foreign | limit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r3 | hinted | a2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | hinted | d2 | 20 | 0 | 20 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | hinted | k2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | hinted | m2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | hinted | n2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | R1 | 20 | 0 | 20 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | R2 | 20 | 5 | 15 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | a1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | a2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | d1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | d2 | 20 | 7 | 13 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | d3 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | k1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | k2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | m1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | m2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | n1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | n2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r3 | plain | n3 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | hinted | a2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | hinted | d2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | hinted | k2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | hinted | m2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | hinted | n2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | R1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | R2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | a1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | a2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | d1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | d2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | d3 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | k1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | k2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | m1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | m2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | n1 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | n2 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| r2 | plain | n3 | 20 | 20 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |

## Reading

- r3: bare 133 of 780 placeholders (17.1 (14.6-19.9) %); runs with a form the app cannot restore, a drop, a duplicate, a swap or a foreign number (what a retrain could still buy): 0 of 380 (0.0 %)
  - plain: bare 113 of 600 (18.8 (15.9-22.2) %), 0 of 280 runs not recoverable
  - hinted: bare 20 of 180 (11.1 (7.3-16.5) %), 0 of 100 runs not recoverable
- r2: bare 0 of 780 placeholders (0.0 (0.0-0.5) %); runs with a form the app cannot restore, a drop, a duplicate, a swap or a foreign number (what a retrain could still buy): 0 of 380 (0.0 %)
  - plain: bare 0 of 600 (0.0 (0.0-0.6) %), 0 of 280 runs not recoverable
  - hinted: bare 0 of 180 (0.0 (0.0-2.1) %), 0 of 100 runs not recoverable
- r3, the same line plain / hinted (runs with a bare form, of 20): a2 0/0, d2 13/20, k2 0/0, m2 0/0, n2 0/0
- r3, the lines with the most runs holding a bare form: d2 hinted 100.0 %, R1 plain 100.0 %, R2 plain 75.0 %
- r2, the same line plain / hinted (runs with a bare form, of 20): a2 0/0, d2 0/0, k2 0/0, m2 0/0, n2 0/0
- r2, the lines with the most runs holding a bare form: n3 plain 0.0 %, n2 plain 0.0 %, n2 hinted 0.0 %

Caveat: at temperature 0.1 the 20 seeds of one line mostly repeat each other (a line is nearly all or nothing), so the intervals above treat them as independent and are narrower than the uncertainty over lines: there are only 14 lines.

## Raw outputs

One per label, made-up lines only (masked line, then the model's raw output).

- exact: r2 plain `d1` seed 0: `[P0]行きませんか` -> `[P0] 가지 않으실래요`
- bare: r3 plain `d2` seed 0: `今日は月影で[P0]` -> `오늘은 달빛으로 [0]`
