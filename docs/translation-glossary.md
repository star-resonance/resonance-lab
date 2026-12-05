# Translation glossary — Japanese chat → Korean

**Version:** 2.5.1 · **Season:** S3+S4 (2026-12)

How Japanese *Blue Protocol: Star Resonance* chat is translated into Korean for resonance-lab's data. Read by people and given
as the brief to translation agents. It holds terms and rules only — never chat lines (no data in git, `tests/test_docs.py`).

**Authority** — when two entries disagree, the higher one wins:

1. **Official** — the game's own Korean names, supplied by the maintainer (or the S4 client names, sections 4a and 4b). Never varied. Players' short
   forms are the chat forms of section 4b (and of section 3's Korean column): which one a line takes is section 2a.
2. **Maintainer-fixed** — decided by the maintainer for the app's Korean players.
3. **Convention** — decided while translating season 1; stable, but open to change (a changelog row says when).
4. **Observed** — the generated table at the end: what the first pass used, with counts. A guess until promoted.

Companion: [`labeling-guide.md`](labeling-guide.md) (which category a line belongs to). Season procedure: [Updating for a new season](#updating-for-a-new-season).

## 1. The setting every translator is told

Every line is a real chat message from the Japanese server of the game, written by Japanese players for other players. Channels: `WORLD`
(everyone), `PARTY` (the players in your party, usually inside a raid), `LOCAL` (nearby), `BEGINNER`. Almost everything is about game content:
raids and difficulties, dungeons with tiers (`M6`, `M15`), party recruitment in slot notation, boss and channel calls, raid mechanics, ordinary
player talk. The readers of the translation are **Korean players of the same game** — write what they would type in their own chat.
Guild adverts (`recruitment/guild`) are **not translated by default** (the maintainer's guild is Korean): `scripts/translate_agents.py prepare` skips them, `--include-guild` overrides.
Season 1 translated them anyway (60 lines, the first batches did not skip them): the rows carry their category, drop them there if unwanted.

## 2. Style rules

1. **Meaning-faithful, natural chat.** Not literal, not formal prose. Keep the politeness register (not the name register of section 2a): polite Japanese (です/ます) → 해요체 or 합쇼체; casual → 반말.
   Keep the tone and the emoticons. Add nothing, drop nothing, explain nothing (no 구함/모집 if the source has no such word).
2. **Laughter and reactions:** `ｗ` `w` `草` `笑` → `ㅋㅋ` (as many as the source suggests); `泣` → `ㅠㅠ`; short reactions (すご, えぐ, やば) → 대박, 미쳤다, 헐…
   Greetings and farewells → the Korean game-chat formula (안녕하세요, 수고하셨습니다, 잘 부탁드립니다).
3. **Kept unchanged:** numbers, IDs, channel numbers (`48ch` → `48채널`, number kept), `@` `＠` `↑` `～`, Latin symbols (`M6`, `S3`, `NM`, `EH`, `BS`, `MS`,
   `k`, `T`/`H`/`D`, `PT`), kaomoji (copied as they are, kana, `・` and `ー` inside them included: item 9), placeholders `[이모지]` `[스티커]`.
   Counts are written in Arabic numerals (一周 → 1회). Digits and Latin letters are written in ASCII in the Korean, whatever their width in the
   source: `Ｍ１４` → `M14`, `Ｄ２` → `D2`, `ＭＭ` → `MM`; `@` and `＠` stay as the source writes them (a kaomoji keeps its own characters, and so does a face's letter the source writes full width: between its middle dots `・ｘ・`, with or without brackets, a thumbs-up right after its closing bracket `('ω')ｂ`, and the letters outside its brackets `ｍ(_ _)ｍ` `ｏｒｚ`). The signs `ー` `〜` `～` `！` `？` and the marks `。` `、` `…` `・` `･` `「」` follow item 9.
4. **Slot notation stays as letters:** `@T1`, `@D2H1`, `T1H3D12`, `@TDDH` keep `T` `H` `D` and the numbers; words around them are translated
   (`@たくさん/いっぱい/沢山` → `@많이`, `@誰でも` → `@누구나`, `@T〆` → `@T 마감`, `自認D` → `딜러 자처`). The *word* DPS becomes 딜러 (`@DPS2` → `@딜러2`).
5. **No Japanese left:** no kana, no kanji in the Korean. A katakana name that is not listed is transliterated by sound; a kanji term that is not listed
   gets its Sino-Korean reading or a natural descriptive word, and is reported as a term. Player nicknames inside a line are transliterated by sound.
6. **Nothing to translate** (symbols, emoticons, Latin letters, numbers only) → copied unchanged.
7. **Garbled, cut off or ambiguous** → best reading plus a short English `flag`; never skip a line.
8. **Typos of the poster are read correctly:** `MN` → `NM`; `NA始` → `NM 시작`; `重し買った` → `재미있었어요` (面白かった mistyped).
9. **Signs stay the source's.** A lengthening mark, a wave dash and an exclamation or question mark are kept as the Japanese writes them,
   never turned into `~` or `!`: `ありがとー` → `고마워ー` (never `고마워~`), `いくよ〜` → `가요〜`, `5～10人` → `5～10명`, `ありがとう！` → `고마워요！`,
   `本当？` → `정말？`, `OK!` → `OK!`. `〜` `～` `~` are three signs, and `！` `？` keep their width. The `ー` inside a katakana word is no sign
   (`サポーター` → `서포터`), nor is the `ー` inside a word spelled in hiragana, which a hiragana after it shows (other than す, い, ん):
   `げーむ` → `게임`, `ひーらーさん` → `힐러님`, `あっとまーく` → `앳마크`; the Korean is not made to carry it. A `ー` that ends a word is a sign
   (`ありがとー`, `ねー`), and so is the stretched ending (`いきまーす` → `갈게요ー`, `はーい` → `네ー`). Known cost: a stretched sound with more
   hiragana after it and no space (`ありがとーございます`) is not checked, and a hiragana loanword whose `ー` ends it or stands before
   す, い, ん or a kanji (`ぷりーす`) is still read as a sign. A sign the Korean drops is a failure, and the Korean adds no `~` in a sign's place. A kaomoji is copied unchanged,
   kana inside it included. The marks follow: `。` `、` `…` `・` `「」` are kept as the Japanese writes them, never turned into `.` `,` `...`
   `·` or a quote: `今日は、いくよ` → `오늘은、가요` (never `오늘은, 가요`), `ありがとう。` → `고마워요。`, `えっと…` → `음…`,
   `ネコ・イヌ` → `고양이・개`, `「いくよ」と言った` → `「가요」라고 했다`. `･` (half width) is a mark of its own: `えっと･･` → `음･･` (never
   `음..`). A mark inside a kaomoji is the face's; a `.` or `,` between two digits
   (`3.5`, `1,000`) is no mark. `translation_check.py` checks this (sign, punctuation, marks and kaomoji rules).

## 2a. Register: the official name or the players' form

Players shorten names. A game name has two Korean forms: the **official name** of the client (sections 4a, 4b) and the **chat form**
Korean players type (sections 3, 4b). The translation follows the Japanese:

1. A full official Japanese name → the official name: 威咲型 → 숲의 심판 계열, 呪われし煌墓 → 저주받은 무덤.
2. A short Japanese form → the chat form: 威咲 → 심판, 墓 → 무덤, 巨塔 → 거탑. A katakana name written the same in both (プレデター) is a short form → 거미게.
3. The other way round is wrong: 威咲 → 숲의 심판 계열 and 威咲型 → 심판 are each a **register mismatch** (`translation_check.py` fails the line; a flagged line is exempt).
4. A chat form keeps the distinctive word of the official name (숲의 **심판** 계열 → 심판, 저주받은 **무덤** → 무덤); section 4b gives the origin
   of each. A name not listed follows the same rule and is reported as a term. A chat form marked `unconfirmed` is used as listed.

## 3. Official: classes and subclasses

Players often write only the subclass, or a one-kanji short form. The Korean column holds the players' chat forms; the client names
(… 계열, used for the 型 names) are in section 4b.

| Class (Korean) | Class (Japanese) | Subclass (Korean) | Subclass (Japanese) |
|---|---|---|---|
| 트윈 스트라이커 | ツインストライカー | 무상 / 적홍 | 双炎 / 炎舞 |
| 스톰 블레이드 | ストームブレイド | 발도 / 월광 | 雷刃 / 月影 |
| 윈드 나이트 | ゲイルランサー | 질풍 / 난무 | 烈風 / 乱風 |
| 프로스트 메이지 | フロストメイジ | 얼음창 / 얼음빔 | 氷牙 / 霜天 |
| 디바인 아처 | ディバインアーチャー | 늑대활 / 매활 | 狼弓 / 鷹弓 |
| 헤비 가디언 | ヘヴィガーディアン | 방패 / 가드 | 剛身 / 剛守 |
| 실드 나이트 | シールドファイター | 방패 / 광휘 | 光砕 / 光盾 |
| 실반 오라클 | ヴァーダントオラクル | **심판** / **치유** | 威咲 (= イサキ = いさき) / 森癒 |
| 비트 퍼포머 | ビートパフォーマー | **음파** / **협주** | 狂音 / 響奏 |

Short forms seen in chat:

| Written | Korean |
|---|---|
| 威咲, イサキ, いさき, 威 | 심판 |
| 森癒, 森 (as a healer subclass) | 치유 |
| 狂音, 狂 | 음파 |
| 響奏, 協奏, 響, 奏, きょうそう | 협주 |
| 鷹弓, 鷹 | 매활 |
| 狼弓, 狼 | 늑대활 |
| 威狂, 威咲か狂音 | 심판 / 음파 (both names) |
| 咲狂 | 심판·음파 |
| オラクル alone | the full class name (실반 오라클) |
| フロスト alone | 프로스트 (never 프로스트 메이지; フロストメイジ stays 프로스트 메이지; a term, section 4b) |

`森` inside `迷妄の森` / `迷森` is the dungeon (미망의 숲 / 미망, section 4b), never the healer subclass. `ギター` ("guitar healer") is probably 음파 or 협주: with only
`ギター` written, keep 기타 and flag it (open question below).

## 4. Official: content

| Korean | Japanese | Note |
|---|---|---|
| 개척 | 開拓 | 開拓局 → 개척국, 開拓依頼 → 개척 의뢰 (개척국 is a convention, see open questions) |
| 불안정 | 不安定 | 不安定な空間 → 불안정한 공간 |
| 월드 보스 | ワールドレイド | the short form ワルレ is 월보 (section 4b) |
| 극한공간 | 極限空間 | the short form 極限 is 극한 (section 4b) |
| 우리보 | ウリボ, ウリ坊 | ウリボ箱 → 우리보 상자 |
| 미망의 숲 | 迷妄の森 | the short form 迷森 is 미망 (section 4b); 迷妄クエスト → 미망 퀘스트 |
| 환상꿈 레이드 | 幻夢レイド | stages below |

**환상꿈 레이드 stages:** 시작 = 始 · **계속 = 継** (not 계승) · 종결 = 終. 継NM → `계속 NM`, 始継NM → `시작·계속 NM`, 終NM → `종결 NM`, 始継終 → `시작·계속·종결`.

**극한공간 dungeons** — the official name for the full Japanese name, the players' chat form for a short one (section 2a; origins in 4b):

| Korean official | Japanese official | Short forms → Korean chat form |
|---|---|---|
| 저주받은 무덤 | 呪われし煌墓 | 墓, お墓, 煌墓 → 무덤 |
| 기계화 처리소 | 機械化工場 | 工場 → 기계화 |
| 침식・티나의 정신 세계 | 蝕・ティナの精神領域 | ティナ, **the dungeon too** (ティナM6, ティナ周回, ティナ14強度, a dungeon list) → 티나, never `침식 티나`; glued to its stage as the source writes it (ティナM14 → 티나M14, M6ティナ周回 → M6티나주회, ティナ M9 → 티나 M9) |
| 안개 속 사냥터 | 霧海の猟場 | 霧海, 猟場, 狩場 → 사냥터 or 안개 |
| 침식・거탑 유적 (巨塔の遺跡: 거탑 유적) | 蝕・巨塔の遺跡 | 巨塔, 塔 (as a dungeon short form) → 거탑 (never 침식 거탑) |
| 환해 암초 지대 | 珊瑚岩の谷 | 珊瑚, 珊瑚岩 → 환해 암초; nickname ナッポ → 나뽀, glued to its stage as the source writes it (ナッポM6 → 나뽀M6); 金ナッポ → 금나뽀, 銀ナッポ → 은나뽀 (also spelled 金ナポ, 金なっぽ, 銀ナポ, 銀なっぽ); the contracted 金銀ナッポ → 금은나뽀 |

`티나` is the character / Imagine ティナ (`T1:ティナアル`, `ティナ5凸`, `ティナしかない`) and the dungeon alike; only the full official name
蝕・ティナの精神領域 takes 침식・티나의 정신 세계. `translation_check.py` fails a name glued to a stage in the source that the Korean spaces apart.

## 4a. Official: season 4 client names (and what S3 used)

These names are the Korean text of the season 4 game client, looked up in a third-party extract of its data table (not part of this
repository; names only). Where they and sections 3, 4 or 6 name the same thing, this table wins: e.g. 呪われし煌墓 is 저주받은 무덤. The
names marked `a term` have a players' short form too: a short Japanese form takes it (section 2a), e.g. プレデター → 거미게, not 포식 거미게 or 프레데터.
`enforced in` says which season's glossary file (`configs/glossary/s3.json`, `s4.json`) requires the name; `not enforced` rows are
the official name all the same, only not checked (an ordinary word, or a short name that also occurs inside other words).

| Japanese | Korean | enforced in |
|---|---|---|
| ティナ | 티나 | S3, S4 |
| ナッポ | 나뽀 | S3, S4 |
| 金銀ナッポ | 금은나뽀 | S3, S4 |
| 銀ナッポ | 은나뽀 | S3, S4 |
| 金ナッポ | 금나뽀 | S3, S4 |
| 金ナポ, 金なっぽ, 銀ナポ, 銀なっぽ | 금나뽀, 은나뽀 | S3, S4 |
| ウリボ | 우리보 | S3, S4 |
| 珊瑚岩の谷 | 환해 암초 지대 | S3, S4 (a term, section 4b) |
| プレデター | 포식 거미게 | S3, S4 (a term, section 4b) |
| デンヴェル | 덴벨 | S3, S4 |
| ファルファラ | 파파라 | S3, S4 |
| アルーナ | 아이로나 | S3, S4 |
| アンコール | 앵콜 | S3, S4 |
| デバフ | 디버프 | S3, S4 |
| クロックゲイザー | 공허 감시자 | S3, S4 (a term, section 4b) |
| チェイスゲーム | 신비한 술래잡기 | S3, S4 |
| 峠の牙 | 산등엄니 | S3, S4 |
| 鉄牙 | 무쇠 이빨 | S3, S4 (a term, section 4b) |
| スターリー島 | 유성도 | S3, S4 |
| ファントムダッシュ | 환영 돌진 | S3, S4 |
| エモート | 감정 액션 | S3, S4 |
| レグディニス遺跡46層 | 시디문 유적 46층 | S3, S4 (a term, section 4b) |
| コインランチャー | 코인 발사기 | S3, S4 (a term, section 4b) |
| 武器スキン | 무기 스킨 | S3, S4 |
| 迷妄ダスト | 미망의 먼지 | S3, S4 (a term, section 4b) |
| エリア名声 | 지역 명성 | S3, S4 |
| フレイムオーガ | 화염 오우거 | S3, S4 (a term, section 4b) |
| ブラッドバウル | 흡혈 모구 | S3, S4 (a term, section 4b) |
| 機械化工場 | 기계화 처리소 | S3, S4 (a term, section 4b) |
| 迷妄の森 | 미망의 숲 | S3, S4 (a term, section 4b) |
| ラプシス | 라프시스 | S4 |
| ゴブリン衛士 | 고블린 호위병 | S4 |
| エビキノコ | 새우버섯 | S4 |
| サンダーオーガ | 번개 오우거 | S4 |
| フロストオーガ | 서리 오우거 | S4 (a term, section 4b) |
| 遠天の神檻 | 먼 하늘의 신단 | S4 (a term, section 4b) |
| アステリア平原 | 아스테리아 평원 | S4 |
| ミーン | 민 | not enforced |
| トロール | 트롤 | not enforced |
| スターリー | 유성 | not enforced |
| 回復力 | 치료 강도 | not enforced |
| 山賊 | 산적 | not enforced |
| キノコ | 버섯 | not enforced |

The names the client gives differently from sections 3 and 4 (the 型 talent lines, the full dungeon names, 護符, ムーク) are
answered by the register rule (section 2a): the client name for the full Japanese name, the players' form for the short one, both in section 4b.

## 4b. Official names and chat forms

The client's name (**Korean official**, for the full Japanese name) and the players' short form (**Korean chat**, for the Japanese short form),
by section 2a: the 14 names the S4 client gives differently from season 1, the 8 other subclass lines, the dungeon and monster short forms,
and two short forms the maintainer decided (2026-12-05: フロスト, 牙).
`Guild rows` are counts in the maintainer's Korean guild chat (30,888 distinct rows, 2026-09-30 to 2026-12): rows where the form starts a
word / rows that contain it, for the chat form, then for the official name. `confirmed` = the chat form has at least 5 such rows and at least
twice the official name's, or the maintainer decides. `—` = the Japanese is one word in both registers: the line takes the chat form. `configs/glossary/s3.json` and
`s4.json` hold these as `terms`; `not enforced` rows are documented only.

| Japanese official | Korean official | Japanese chat | Korean chat | Origin of the chat form | Guild rows (chat / official) | Status |
|---|---|---|---|---|---|---|
| 狼弓型 | 야수 조련사 계열 | 狼弓 | 늑대활 | the S1 form: the weapon (늑대 + 활) | 1/1 / 0/0 | unconfirmed |
| 鷹弓型 | 맹금 조련사 계열 | 鷹弓 | 매활 | 매 (鷹) + 활, the S1 form | 28/31 / 0/0 | confirmed |
| 霜天型 | 레이 계열 | 霜天 | 얼음빔 | the S1 form: the ice beam (레이) | 1/1 / bare 레이 13 (244 inside other words) | unconfirmed |
| 氷牙型 | 스피어 계열 | 氷牙 | 얼음창 | the S1 form: the ice spear (스피어) | 2/2 / 0/0 | unconfirmed |
| 月影型 | 월광의 낫 계열 | 月影 | 월광 | **월광**의 낫 계열 | 57/63 / 0/0 | confirmed |
| 剛身型 | 암석 방패 계열 | 剛身 | 방패 | 암석 **방패** 계열 | 0/1 / 0/0 | unconfirmed |
| 光砕型 | 신성한 방패 계열 | 光砕 | 방패 | 신성한 **방패** 계열 (the same form as 剛身) | 0/1 / 0/0 | unconfirmed |
| 光盾型 | 광휘의 축복 계열 | 光盾 | 광휘 | **광휘**의 축복 계열 | 27/28 / 0/0 | confirmed |
| 威咲型 | 숲의 심판 계열 | 威咲, イサキ, いさき | 심판 | 숲의 **심판** 계열 | 84/96 / 0/0 | confirmed |
| 森癒型 | 숲의 치유 계열 | 森癒 | 치유 | 숲의 **치유** 계열 | 13/17 / 1/1 | confirmed |
| 蝕・巨塔の遺跡, 巨塔の遺跡 | 침식・거탑 유적, 거탑 유적 | 巨塔 | 거탑 | 침식・**거탑** 유적 (the S1 form 침식 거탑 has 0/0 and is banned) | 68/73 / 0/0 | confirmed |
| 蝕・ティナの精神領域 | 침식・티나의 정신 세계 | ティナ (the dungeon) | 티나 | the maintainer's reading of 2026-12-06 (was the S1 form `침식 티나`); the `required` rule ティナ → 티나 checks it | 0/0 / 0/0 | unconfirmed |
| — | 탈리스만 | 護符 | 부적 | the S1 convention (section 6); the few rows lean to the official name | 1/1 / 2/3 | unconfirmed, not enforced |
| — | 몽둥이 무크 | ムーク | 무크 | the family name (some rows are 무크 두목) | 17/18 / 0/0 | confirmed, not enforced |
| 双炎型 | 무상 계열 | 双炎 | 무상 | **무상** 계열 | 39/45 / 0/0 | confirmed |
| 炎舞型 | 적홍 계열 | 炎舞 | 적홍 | **적홍** 계열 | 48/52 / 0/0 | confirmed |
| 雷刃型 | 발도 계열 | 雷刃 | 발도 | **발도** 계열 | 57/58 / 0/0 | confirmed |
| 烈風型 | 질풍 계열 | 烈風 | 질풍 | **질풍** 계열 | 11/11 / 0/0 | confirmed |
| 乱風型 | 난무 계열 | 乱風 | 난무 | **난무** 계열 | 8/9 / 0/0 | confirmed |
| 剛守型 | 가드 계열 | 剛守 | 가드 | **가드** 계열; also an ordinary word | 8/11 / 0/0 | confirmed |
| 狂音型 | 음파 계열 | 狂音 | 음파 | **음파** 계열 | 66/83 / 0/0 | confirmed |
| 響奏型 | 협주 계열 | 響奏, 協奏, きょうそう | 협주 | **협주** 계열 | 135/155 / 0/0 | confirmed |
| 呪われし煌墓 | 저주받은 무덤 | 墓 | 무덤 | 저주받은 **무덤** | 85/89 / 1/1 | confirmed |
| 機械化工場 | 기계화 처리소 | 工場 | 기계화 | **기계화** 처리소 | 23/23 / 1/1 | confirmed |
| 霧海の猟場 | 안개 속 사냥터 | 霧海 | 사냥터 or 안개 | **안개** 속 **사냥터**; both also ordinary words | 6/6 and 5/7 / 0/0 | confirmed |
| 珊瑚岩の谷 | 환해 암초 지대 | 珊瑚 | 환해 암초 | the S1 form; no shorter form reaches 5 rows (환해 0/3) | 0/0 / 0/0 | unconfirmed |
| 極限空間 | 극한공간 | 極限 | 극한 | **극한**공간 | 47/48 / 0/0 | confirmed |
| 迷妄の森 | 미망의 숲 | 迷森 | 미망 | **미망**의 숲 | 5/5 / 1/1 | confirmed |
| ワールドレイド | 월드 보스 | ワルレ | 월보 | **월**드 **보**스 (월드보스 2/2 is the same name unspaced) | 32/33 / 0/0 | confirmed |
| — | 포식 거미게 | プレデター | 거미게 or 포식 | **포식** **거미게** | 29/34 and 18/20 / 0/0 | confirmed |
| — | 공허 감시자 | クロックゲイザー | 감시자 | 공허 **감시자** | 15/18 / 2/2 | confirmed |
| レグディニス遺跡46層 | 시디문 유적 46층 | レグディニス | 시디문 | **시디문** 유적 46층 | 45/47 / 0/0 | confirmed |
| — | 흡혈 모구 | ブラッドバウル | 모구 | 흡혈 **모구** | 21/26 / 2/2 | confirmed |
| — | 화염 오우거 | フレイムオーガ | 화염 | **화염** 오우거; also an ordinary word | 9/9 / 0/0 | confirmed |
| — | 코인 발사기 | コインランチャー | 코인 | **코인** 발사기; also an ordinary word | 5/12 / 0/0 | confirmed |
| — | 미망의 먼지 | 迷妄ダスト | 먼지 | 미망의 **먼지**; also an ordinary word | 6/7 / 0/0 | confirmed |
| — (S4 only) | 서리 오우거 | フロストオーガ | 서리 | **서리** 오우거; also an ordinary word | 23/26 / 2/2 | confirmed |
| 遠天の神檻 (S4 only) | 먼 하늘의 신단 | 神檻 | 신단 | 먼 하늘의 **신단** | 7/7 / 1/1 | confirmed |
| — | 프로스트 메이지 | フロスト alone | 프로스트 | the maintainer's decision; フロストメイジ and フロストオーガ are not it | 4/6 / 0/0 | confirmed |
| 鉄牙 | 무쇠 이빨 | 牙 | 이빨 | 무쇠 **이빨**, the maintainer's decision; not 峠の牙 (산등엄니) or 氷牙 | 2/5 / 0/0 | confirmed |

The 8 unconfirmed chat forms (狼弓, 霜天, 氷牙, 剛身, 光砕, the ティナ dungeon, 護符, 珊瑚) are the S1 forms, used as listed until a
season's guild chat confirms or replaces them (recounted for 2.2.0, 2026-12-05, on the same 30,888 rows: no change, none reaches 5 rows). A chat form that is also an ordinary word may make the check fire
outside the name: flag such a line. The two rows of 2.3.0 (フロスト, 牙) are confirmed by the maintainer's decision of 2026-12-05,
though their guild rows are fewer than 5 (counted on the same 30,888 rows).

## 5. Maintainer-fixed

| Japanese | Korean | | Japanese | Korean |
|---|---|---|---|---|
| 消化 | 숙제 | | リキャスト | 쿨타임 |
| 完凸 | 풀돌 | | 盾 | 탱커 |
| ファスト | 속공 | | 杖 | 법사 |
| 器用 | 숙련 | | 弓 | 궁수 |
| ウルト | 궁 | | イマジン | 이매진 |
| ガシャ | 뽑기 | | ばんわ | 존밤 |
| ヒグマ | 산적 두목 | | ムークボス | 무크 두목 |
| P | P | | 新品 | 신품 |
| 海 (+ number) | 바다 (+ number) | | 金ウリボ | 금우리보 |

P is the shortcut out of a dungeon: a standalone P (not PT, P2) stays P. 海 is 바다, a number after it kept; 海 inside another word
(霧海, 海外) is not this. 金ウリボ is one word (the gold 우리보), not 우리보・금빛 or 황금 돼지.

火力 → 딜러 when it names the role or a person (火力募集); for damage output use 딜 / 딜러형 — never "딜러 화력".

## 6. Convention: roles, recruitment, raid and party talk

| Japanese | Korean | | Japanese | Korean |
|---|---|---|---|---|
| タンク | 탱커 | | レイド | 레이드 |
| ヒーラー / ヒラ / 回復 (the role) | 힐러 | | 回帰レイド | 복귀 레이드 |
| 回復 (an action) | 힐 | | ナイトメア / メア | 나이트메어 |
| ダメヒラ | 딜힐러 | | イージー / ハード | 이지 / 하드 (イージーのみ → `이지 난이도만`, never `이지만`) |
| 純H / 純ヒラ | 순수 힐러 | | S1 / S2 / S3 | unchanged |
| 遠距離D / レンジD | 원딜 | | 連戦 | 연전 |
| 近接D | 근딜 | | ギミック | 기믹 |
| 若葉 | 새싹 | | ギミック理解者 / 予習済み | 기믹 숙지자 / 예습 완료 |
| 不動若葉 | 가만히 있는 새싹 | | 説明なし / 説明無 | 설명 없음 |
| メンター | 멘토 | | N滅解散 | N전멸 해산 |
| 〆 | 마감 | | 自動承認 | 자동 승인 |
| 抜け自由 | 중도 이탈 자유 | | スキップ | 스킵 |
| 初回(報酬) | 첫 클리어(보상) | | 周回 | 주회 (5周 → 5회) |
| 配信中 | 방송 중 | | 強度 | 강도 |
| ヘルプ | 도움 | | 前半 / 後半 | 전반 / 후반 |
| ID (instance) | 던전 | | VC | 보이스 챗 |
| 無言OK | 무언 OK | | 運ゲ | 운빨겜 |
| チェイス | 체이스 | | 麻雀 | 마작 |
| 刻印 | 각인 | | 護符 | 부적 |
| ピン | 핀 | | レールガン | 레일건 |
| ロボ | 로봇 | | 距離減衰 | 거리 감쇠 |
| 予兆 | 전조 | | 床抜け | 바닥 빠짐 |
| 頭割り | 쉐어 | | 覇者 | 패자 |
| 峠(の牙) | 고개(의 송곳니) | | バハマール | 바하마르 |
| NM / Nm / ＮＭ (Latin, as written) | NM | | 同じく | 동일하게 |

ナイトメア and its short form メア are 나이트메어 always, the difficulty included; only a Latin `NM` the poster wrote stays `NM`. 周回 (the
activity) is 주회, a count of laps `N周` stays `N회`. 同じく is 동일하게; 同じくらい (about as much) is not this. Kade's readings of 2026-12-06,
checked by `translation_check.py` (the S3 and S4 glossaries).

Raid mechanics and party talk:

| Japanese | Korean | | Japanese | Korean |
|---|---|---|---|---|
| ワイプ / わいぷ | 전멸 (**not** 와이프 = wife) | | 退出 | 퇴장 |
| インタラクト | 상호작용 | | リログ | 재접속 |
| タンクバスター | 탱크버스터 | | 挑発 | 도발 |
| クリスタル | 크리스탈 | | ポータル | 포털 |
| ワープ | 워프 | | 反転 | 반전 |
| 召喚 | 소환 | | 床 (the mechanic) | 바닥 |
| 身投げ / 飛び降り | 뛰어내리기 | | ファントム | 팬텀 |
| カウント(ダウン) | 카운트(다운) | | リーダー (party) | 파티장 |
| ゲージ | 게이지 | | マーカー | 마커 |
| MT / ST | unchanged | | 1死 | 1데스 |
| 誤爆 | 오발송 (a message posted to the wrong chat) | | 席外す / 離席 | 자리 비움 |
| お花摘み / トイレ | 화장실 | | 了解 | 알겠습니다 / 알겠어요 / 알겠어 (match the register) |
| おつ / お疲れ | 수고하셨습니다 / 수고~ (match the register) | | | |

Places, bosses and characters — transliterate by sound unless listed: 浮島 → 부유섬, 千夢 → 천몽, 幻夢 → 환상꿈, アルーナ → 아이로나, ファルファラ → 파파라
(the client names, section 4a), バジ → 바지, 毛玉 → 털뭉치, 金ぽ → 금포; プレデター → 거미게, クロックゲイザー → 감시자, ブラッドバウル → 모구 (the players' forms of
포식 거미게, 공허 감시자, 흡혈 모구, section 4b).

## 7. Open questions (answer, then record the answer in the changelog)

| Term | Current handling | Question |
|---|---|---|
| ギター | 기타, flagged | The 음파 or 협주 Beat Performer? |
| 遺跡 alone | 유적 | Does a bare 遺跡 in a dungeon list mean the tower (거탑, section 4b; 遺跡46F kept as 유적)? |
| 開拓局 | 개척국 | The glossary only has 開拓; is 개척국 right? |
| 放置若葉 | 방치 새싹 | Official wording? |
| オラクル alone | expanded to the class name | Is the short form a known 별명? The data table has no class short form. |
| もり, なっぽ in hiragana | 미망의 숲, 나뽀 | Right reading? |
| 継続 vs 継 | 継続 → 계속 | Always the raid stage? |
| Guild names | transliterated | Keep, or leave guild lines untranslated entirely? |

## Updating for a new season

1. Branch from `main`; edit this file only (and `labeling-guide.md` when the categories change).
2. New official names from the game → section 3/4 (**Official**); one that players shorten gets its chat form in section 4b (and a `terms` entry); a new maintainer decision → section 5; a settled translating choice → section 6.
3. Run the new season's chat through the translators with this file as the brief; the term report (Japanese, Korean used, count) goes into the *Observed*
   table: replace it, do not append. A term with more than one rendering is either legitimate (say why in a note) or a mistake to fix.
4. Bump the version: patch for a fix or a new term, minor for a new section or a changed rule, major for a new season. Add a changelog row.
5. `just check` (`tests/test_docs.py` pins the header, the changelog and the official class names).

## Changelog

| Version | Date | Change |
|---|---|---|
| 2.5.1 | 2026-12-06 | A face keeps the letters its source writes full width (`・ｘ・`, the `ｂ` of `('ω')ｂ`; item 3), the rest still in ASCII; the spellings 金ナポ, 金なっぽ → 금나뽀 and 銀ナポ, 銀なっぽ → 은나뽀, the contracted 金銀ナッポ → 금은나뽀, rewritten whole before the single forms (Kade, 2026-12-06). Checked by `translation_check.py`. |
| 2.5.0 | 2026-12-06 | Kade's readings of 2026-12-06: 金ナッポ → 금나뽀 and 銀ナッポ → 은나뽀 (were 나뽀・금빛 / 나뽀・은빛); ナイトメア and メア → 나이트메어 always, a Latin NM stays NM; ティナ → 티나 the dungeon too (침식 티나 banned, 침식・티나의 정신 세계 only for the full name), and ティナ / ナッポ glued to a stage stay glued (ティナM14 → 티나M14); 周回 → 주회 (5周 stays 5회); 同じく → 동일하게; `重し買った` → `재미있었어요` (item 8); P stays P (section 5, unchanged); digits and Latin letters in ASCII (item 3). `fixes` rewrite the old forms exactly; checked by `translation_check.py`. |
| 2.4.0 | 2026-12-05 | The ー inside a hiragana-spelled word is spelling, not a sign (item 9); the half-width ･ is a mark of its own, kept as written; checked by `translation_check.py`. |
| 2.3.0 | 2026-12-05 | Marks stay the source's (section 2 item 9): 。 、 「」 … ・ are kept, never turned into . , " ... · ; Kade's decisions of 2026-12-05 moved out of section 7: P stays P, 新品 → 신품, 海 (+ number) → 바다, 金ウリボ → 금우리보 (section 5), bare フロスト → 프로스트 and 牙 alone → 이빨 (new rows of 4b, 鉄牙 → 무쇠 이빨 in 4a); checked by `translation_check.py`. |
| 2.2.0 | 2026-12-05 | Signs stay the source's (section 2, new item 9): a lengthening ー or 〜/～ and ！/？ are kept, never turned into ~ or !; a kaomoji is copied unchanged, kana inside a copied kaomoji is not Japanese left. 遠天の神檻 is the official name (神檻 its short form, 신단) in `s4.json`; `s1.json` takes 거탑 for 巨塔 and bans 침식 거탑; アステリア平原 → 아스테리아 평원 (S4, section 4a); the 8 unconfirmed chat forms recounted, unchanged; open readings (P, 新品, 海 + number, 金ウリボ, 牙 alone, bare フロスト) in section 7. Checked by `translation_check.py`. |
| 2.1.0 | 2026-12-05 | Register rule (new section 2a): a full official Japanese name → the client's Korean name, a short form → the players' chat form; new section 4b (38 names: the 14 conflicts of 2.0.0, the 8 other subclass lines, 16 dungeon and monster short forms; 30 confirmed in guild chat, 8 unconfirmed); `terms` in `s3.json`/`s4.json`, checked by `translation_check.py`; 巨塔 is 거탑 (was 침식 거탑); 환해 암초 지대; section 6's names are the client's (아이로나, 파파라). |
| 2.0.0 | 2026-12-05 | S4 official client names (new section 4a); S3 and S4 glossaries (`configs/glossary/s3.json`, `s4.json`); 珊瑚 is 환해 암초 지대. |
| 1.0.1 | 2026-10-06 | Corrected the guild note: season 1 did translate the 60 guild lines (the doc said they were skipped); the tooling skips them by default. Rules now also live in `configs/glossary/s1.json`. |
| 1.0.0 | 2026-10-05 | First versioned glossary. Official classes and content names from the maintainer; 継 → 계속 (was 계승); dungeon short forms use the full official names; 2,169 non-guild lines translated with it (0 violations of the strict check). |

## Observed terms, season 1 (generated, provisional)

Terms the first pass reported on 2,169 lines, used at least twice; the sections above win over any row here. A `/` between renderings means the pass used
both (see section 7 and the style notes for the legitimate ones: 火力 role vs damage, ティナ dungeon vs character, 迷妄 forest vs quest).

| Japanese | Uses | Korean (count) |
|---|---|---|
| レイド | 281 | 레이드 (281) |
| NM | 238 | NM (238) |
| 継 | 218 | 계속 (218) |
| 終 | 154 | 종결 (154) |
| 始 | 101 | 시작 (101) |
| 周回 | 101 | 돌기 (100) / 돕니다 (1); 주회 since 2.5.0 |
| ナイトメア | 101 | NM (101); 나이트메어 since 2.5.0 |
| 巨塔 | 89 | 침식 거탑 (89) |
| 遺跡 | 85 | 유적 (83) / 침식 거탑 (2) |
| 強度 | 71 | 강도 (71) |
| VC | 70 | 보이스 챗 (70) |
| ティナ | 70 | 침식 티나 (62) / 티나 (8); 티나 since 2.5.0 |
| 墓 | 63 | 저주받은 무덤 (63) |
| ギミック | 63 | 기믹 (63) |
| 自動承認 | 57 | 자동 승인 (57) |
| 若葉 | 48 | 새싹 (48) |
| DPS | 44 | 딜러 (39) / 딜 (5) |
| 工場 | 43 | 기계화 처리소 (43) |
| 配信中 | 42 | 방송 중 (42) |
| 説明なし | 42 | 설명 없음 (42) |
| ギミック理解者 | 42 | 기믹 숙지자 (42) |
| 不安定 | 39 | 불안정 (39) |
| 消化 | 39 | 숙제 (39) |
| 後半 | 39 | 후반 (39) |
| 森 | 38 | 치유 (38) |
| Nm | 34 | NM (34) |
| 響 | 32 | 협주 (32) |
| 〆 | 32 | 마감 (32) |
| ピン | 31 | 핀 (31) |
| 霧海 | 30 | 안개 속 사냥터 (30) |
| ナッポ | 30 | 나뽀 (30) |
| 千夢 | 28 | 천몽 (28) |
| 自認D | 26 | 딜러 자처 (26) |
| 連戦 | 24 | 연전 (24) |
| ハード | 24 | 하드 (24) |
| 響奏 | 24 | 협주 (24) |
| 3滅解散 | 23 | 3전멸 해산 (23) |
| 迷妄 | 22 | 미망 (19) / 미망의 숲 (3) |
| 猟場 | 22 | 안개 속 사냥터 (22) |
| 説明無し | 22 | 설명 없음 (22) |
| 抜け自由 | 21 | 중도 이탈 자유 (21) |
| ヘルプ | 21 | 도움 (21) |
| 開拓 | 20 | 개척 (20) |
| 初回 | 19 | 첫 클리어 (19) |
| イージー | 19 | 이지 (19) |
| 威咲 | 19 | 심판 (19) |
| 幻夢レイド | 19 | 환상꿈 레이드 (19) |
| 極限 | 18 | 극한공간 (18) |
| 火力 | 18 | 딜 (9) / 딜러 (8) / 딜러형 (1) |
| 床 | 18 | 바닥 (18) |
| タンク | 17 | 탱커 (17) |
| 狂音 | 17 | 음파 (17) |
| 開拓局 | 17 | 개척국 (17) |
| PT | 17 | PT (17) |
| スキップ | 16 | 스킵 (16) |
| 依頼 | 15 | 의뢰 (15) |
| 回帰レイド | 15 | 복귀 레이드 (15) |
| 駆け込み | 15 | 막차 (15) |
| レールガン | 15 | 레일건 (15) |
| ロボ | 14 | 로봇 (14) |
| イサキ | 14 | 심판 (14) |
| 前半 | 14 | 전반 (14) |
| 珊瑚 | 14 | 환해 암초 (14) |
| 迷妄の森 | 13 | 미망의 숲 (13) |
| 狩場 | 13 | 안개 속 사냥터 (13) |
| メア | 12 | NM (12); 나이트메어 since 2.5.0 |
| ツアー | 12 | 투어 (12) |
| ウリボ箱 | 12 | 우리보 상자 (12) |
| 主 | 12 | 파티장 (12) |
| dps | 12 | 딜러 (12) |
| いっぱい | 12 | 많이 (12) |
| 麻雀 | 11 | 마작 (11) |
| バハ | 11 | 바하 (11) |
| BS | 11 | BS (11) |
| 退出 | 11 | 퇴장 (11) |
| かかし | 10 | 허수아비 (10) |
| レグ | 10 | 레그 (10) |
| 刻印 | 10 | 각인 (10) |
| クリスタル | 10 | 크리스탈 (10) |
| 初回報酬 | 9 | 첫 클리어 보상 (9) |
| 滅 | 9 | 전멸 (9) |
| 鷹 | 9 | 매활 (9) |
| フロスト | 9 | 프로스트 메이지 (7) / 프로스트 (2) |
| プレデター | 9 | 프레데터 (9) |
| 距離減 | 9 | 거리 감쇠 (9) |
| 予習済み | 9 | 예습 완료 (9) |
| 狂 | 8 | 음파 (8) |
| ID | 8 | 던전 (8) |
| 推奨強度 | 8 | 권장 강도 (8) |
| 距離減衰 | 8 | 거리 감쇠 (8) |
| 運ゲ | 8 | 운빨겜 (8) |
| 継続 | 8 | 계속 (8) |
| @いっぱい | 8 | @많이 (8) |
| 1周 | 7 | 1회 (7) |
| 英雄 | 7 | 영웅 (7) |
| 覇者 | 7 | 패자 (7) |
| クエスト | 7 | 퀘스트 (7) |
| 協奏 | 7 | 협주 (7) |
| ノーマル | 7 | 노멀 (7) |
| 弓 | 7 | 궁수 (7) |
| クロックゲイザー | 7 | 클락 게이저 (7) |
| チェイス | 7 | 체이스 (7) |
| カウント | 7 | 카운트 (7) |
| 迷森 | 7 | 미망의 숲 (7) |
| 始継 | 7 | 시작·계속 (7) |
| 浮島 | 6 | 부유섬 (6) |
| ダンジョン | 6 | 던전 (6) |
| カカシ | 6 | 허수아비 (6) |
| なっぽ | 6 | 나뽀 (6) |
| お墓 | 6 | 저주받은 무덤 (6) |
| 金ぽ | 6 | 금포 (6) |
| 護符 | 6 | 부적 (6) |
| 塔 | 6 | 침식 거탑 (6) |
| 継NM | 6 | 계속 NM (6) |
| 自由抜け | 6 | 중도 이탈 자유 (6) |
| ファルファラ | 6 | 팔파라 (6) |
| ヒーラー | 5 | 힐러 (5) |
| 峠の牙 | 5 | 고개의 송곳니 (5) |
| ヒラ | 5 | 힐러 (5) |
| 森癒 | 5 | 치유 (5) |
| 威 | 5 | 심판 (5) |
| ふろすと | 5 | 프로스트 (3) / 프로스트 메이지 (2) |
| フルスコア | 5 | 풀스코어 (5) |
| ワルレ | 5 | 월드 보스 (5) |
| MT | 5 | MT (5) |
| ワイプ | 5 | 전멸 (5) |
| たくさん | 5 | 많이 (5) |
| タンメン | 5 | 탕멘 (3) / 탕면 (2) |
| 床抜け | 5 | 바닥 빠짐 (5) |
| ワープ | 5 | 워프 (5) |
| インタラクト | 5 | 상호작용 (5) |
| 幻夢 | 5 | 환상꿈 (5) |
| 解説無し | 5 | 설명 없음 (5) |
| 周 | 5 | 회 (5) |
| バハマール | 4 | 바하마르 (4) |
| デイリー | 4 | 일일 (3) / 일일 퀘스트 (1) |
| 個別 | 4 | 개별 (4) |
| 幻花 | 4 | 환화 (4) |
| 回帰 | 4 | 복귀 (4) |
| スターリー島 | 4 | 스타리 섬 (4) |
| 活動所 | 4 | 활동소 (4) |
| お手伝い | 4 | 도움 (4) |
| 峠 | 4 | 고개 (4) |
| 5周 | 4 | 5회 (4) |
| 回復 | 4 | 힐 (4) |
| 不動若葉 | 4 | 가만히 있는 새싹 (4) |
| ギター | 4 | 기타 (4) |
| 奏 | 4 | 협주 (4) |
| ウリ箱 | 4 | 우리보 상자 (4) |
| 釣り | 4 | 낚시 (4) |
| 爆弾 | 4 | 폭탄 (4) |
| クリ目 | 4 | 클리어 목적 (4) |
| ツモ切り | 4 | 쯔모기리 (4) |
| 無言OK | 4 | 무언 OK (4) |
| ダスト | 4 | 더스트 (4) |
| 仮面 | 4 | 가면 (4) |
| スコア | 4 | 스코어 (4) |
| ギミック予習済み | 4 | 기믹 예습 완료 (4) |
| イージ | 4 | 이지 (4) |
| ヒグマ | 4 | 산적 두목 (4) |
| ルンバ | 4 | 룸바 (4) |
| 厳選 | 4 | 옵션 작 (4) |
| 巨塔の遺跡 | 3 | 침식 거탑 (3) |
| 運動会 | 3 | 운동회 (3) |
| バウル | 3 | 바울 (3) |
| 単品 | 3 | 단품 (3) |
| 初回クリア | 3 | 첫 클리어 (3) |
| むーく | 3 | 무크 (3) |
| ギルハン | 3 | 길드 사냥 (3) |
| 純H | 3 | 순수 힐러 (3) |
| 鍵 | 3 | 열쇠 (3) |
| キョウオン | 3 | 음파 (3) |
| ST | 3 | ST (3) |
| S1 | 3 | S1 (3) |
| vc | 3 | 보이스 챗 (3) |
| 威狂 | 3 | 심판 / 음파 (3) |
| レグディニス | 3 | 레그디니스 (3) |
| 一回 | 3 | 1회 (3) |
| ごばく | 3 | 오발송 (3) |
| ms | 3 | ms (3) |
| ギミック予習者 | 3 | 기믹 예습자 (3) |
| 予兆 | 3 | 전조 (3) |
| パテ | 3 | 파티 (3) |
| 予習済 | 3 | 예습 완료 (3) |
| ボイス指揮 | 3 | 보이스 지휘 (3) |
| 便 | 3 | 차 (3) |
| 始・継 | 3 | 시작·계속 (3) |
| 深層 | 3 | 심층 (3) |
| 近接D | 2 | 근딜 (2) |
| 説明無 | 2 | 설명 없음 (2) |
| 5滅解散 | 2 | 5전멸 해산 (2) |
| ボード | 2 | 보드 (2) |
| ３滅解散 | 2 | 3전멸 해산 (2) |
| 毛玉 | 2 | 털뭉치 (2) |
| ひーらー | 2 | 힐러 (2) |
| 極限空間 | 2 | 극한공간 (2) |
| しめ | 2 | 마감 (2) |
| サブ | 2 | 부캐 (2) |
| ＠T〆 | 2 | @T 마감 (2) |
| 石集め | 2 | 돌 모으기 (2) |
| 途中抜け | 2 | 중도 이탈 (2) |
| ゲイザー | 2 | 게이저 (2) |
| ボイチャ | 2 | 보이스 챗 (2) |
| ＮＭ | 2 | NM (2) |
| きょとう | 2 | 거탑 (2) |
| すきっぷ | 2 | 스킵 (2) |
| 反転 | 2 | 반전 (2) |
| デバフ | 2 | 디버프 (2) |
| ヘイト | 2 | 어그로 (2) |
| 召喚 | 2 | 소환 (2) |
| 身投げ | 2 | 뛰어내려 (1) / 뛰어내리기 (1) |
| わいぷ | 2 | 전멸 (2) |
| かいたくきょく | 2 | 개척국 (2) |
| ふあんてい | 2 | 불안정 (2) |
| 牙 | 2 | 송곳니 (2) |
| 2周 | 2 | 2회 (2) |
| ﾅｯﾎﾟ | 2 | 나뽀 (2) |
| タンクバスター | 2 | 탱크버스터 (2) |
| 不安 | 2 | 불안 (2) |
| リーダー | 2 | 파티장 (2) |
| ダメージヒーラー | 2 | 딜힐러 (2) |
| 無凸 | 2 | 무돌 (1) / 노돌 (1) |
| れいど | 2 | 레이드 (2) |
| EH | 2 | EH (2) |
| メンター | 2 | 멘토 (2) |
| MN | 2 | NM (2) |
| 即死 | 2 | 즉사 (1) / 즉사기 (1) |
| 頭割り | 2 | 쉐어 (2) |
| アルーナ | 2 | 아루나 (2) |
| スーモ | 2 | 스모 (2) |
| 近距離D | 2 | 근딜 (2) |
| 職不問 | 2 | 직업 무관 (2) |
| きり | 2 | 안개 바다 (2) |
| 初回特典 | 2 | 첫 클리어 특전 (2) |
| キョウソウ | 2 | 협주 (1) / 쿄소 (1) |
| 床破壊 | 2 | 바닥 파괴 (2) |
| アル | 2 | 아루 (2) |
| 遠距離DPS | 2 | 원딜 (2) |
| 純ひら | 2 | 순수 힐러 (2) |
| S3 | 2 | S3 (2) |
| アタッカー | 2 | 딜러 (2) |
