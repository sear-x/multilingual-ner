# Report: zero-shot cross-lingual NER

All numbers below are strict entity-level F1 × 100 on official test splits. Every number traces to
`results/<run>/metrics.json`, which was produced by the committed config of the same name. Full
tables: [`results_tables.md`](results_tables.md). Every run: [`f1_all_runs.csv`](f1_all_runs.csv).

## 1. Question

How well does named entity recognition trained only on English carry over to other languages? How
much do (a) the choice of pretrained encoder and (b) a small amount of in-language training data
change that?

## 2. Setup

- **Models:** multilingual BERT (`bert-base-multilingual-cased`, the v1 model), XLM-RoBERTa base
  and large.
- **Data:** UNER v1 (gold) as the main benchmark; WikiAnn (silver) for 16-language breadth.
- **Protocol:** best epoch picked on dev; each test set scored once; strict entity-level F1; 3
  seeds for base models (mean ± std); XLM-R large is one seed (42) because of GPU budget.
- **Compute:** 29 runs on Colab NVIDIA L4s: 22 in the main batch and 7 in the follow-up of
  §3.1b. That's about 7.2 GPU-hours of training in total.
- **Configs:** `configs/*.yaml`. Training details are stored in every `metrics.json`.

## 3. Results

### 3.1 English → other languages (UNER, gold)

![Zero-shot F1 per UNER test set](fig_uner_zero_shot.png)

| Trained on English, model | English (EWT test) | mean over 16 non-English test sets | same, without Chinese |
|---|---|---|---|
| mBERT | 81.3 ± 0.8 | 78.3 | 79.8 |
| XLM-R base | 83.3 ± 0.2 | 72.5 | 79.8 |
| XLM-R large (1 seed) | 84.5 | 70.8 | 83.4 |

- Transfer to European languages is strong: Swedish, Serbian, Croatian and Portuguese all stay
  within a few points of English. Russian (Cyrillic, PUD) is the hardest of the European sets at
  about 70; the small Tagalog Ugnayan and Cebuano sets are as low for XLM-R base.
- **XLM-R large is the best model on 12 of the 15 non-Chinese sets** (mBERT wins Cebuano and
  Slovak, XLM-R base wins Danish) and by far the worst on Chinese. XLM-R base ties mBERT on average
  outside Chinese and loses badly on Chinese (39 vs 69).

**Why XLM-R collapses on Chinese, verified.** UNER Chinese is word-segmented without spaces. XLM-R's
SentencePiece tokenizer then puts a bare `▁` (the "a new word starts here" marker) in front of
**86% of Chinese words** as a separate token. Only 9% of English words get one, so it is rare in
training. With first-subword labelling, that bare `▁` is the token that carries the label. The
model has to predict *"this is a person"* from a token that holds no characters, a case it almost
never saw in English. mBERT's WordPiece tokenizer has no such marker (0%), so its first subword is
always a real character. The error buckets agree: XLM-R base *misses* 42% of Chinese entities,
against 6% for mBERT. WikiAnn shows the same pattern for Chinese and Japanese (§3.3). Published
cross-lingual benchmarks also report XLM-R behind mBERT on these languages. Once Chinese training
data is included (§3.2), the gap disappears: 87.6 on zh_gsd.

### 3.1b Testing the fix: label the first *real* subword

**The fix.** When a word's first subword is a bare `▁`, put the label on the next subword instead
(`label_subword: skip_marker` in `mner.align`). The input text and tokens are unchanged, and so is
every other setting. Only the position that carries the label moves. The setting is saved with the
model, so prediction reads the label from the same position it was trained on. mBERT is unaffected
by design.

![Default vs skip-marker labelling, English-only XLM-R](fig_uner_label_fix.png)

| Trained on English, model | English (EWT) | Chinese (gsd / gsdsimp / pud) | mean over 16 non-English sets | same, without Chinese |
|---|---|---|---|---|
| XLM-R base, first subword | 83.3 ± 0.2 | 39.2 / 38.1 / 44.6 | 72.5 | 79.8 |
| XLM-R base, **skip marker** | 82.7 ± 0.7 | **64.8 / 64.8 / 74.8** | **77.2** | 79.3 |
| XLM-R large, first subword (1 seed) | 84.5 | 15.0 / 12.5 / 21.4 | 70.8 | 83.4 |
| XLM-R large, **skip marker** (1 seed) | 86.9 | **72.2 / 72.2 / 79.9** | **82.2** | 83.9 |
| mBERT (reference) | 81.3 ± 0.8 | 69.4 / 69.2 / 77.3 | 78.3 | 79.8 |

- **The hypothesis holds.** Chinese F1 rises by 26–30 points for XLM-R base and 57–60 points for
  XLM-R large, while the non-Chinese average stays within half a point. XLM-R large is now the
  best English-only model overall, including on Chinese, where it overtakes mBERT.
- XLM-R base still trails mBERT on Chinese by 3–5 points. Its seed std on Chinese is also high
  (3–5 points), so the fix makes learning this case possible but not yet stable.
- **On WikiAnn the gain is small:** Chinese 26.1 → 31.8, Japanese 20.1 → 23.7, mean over 15
  non-English sets 59.2 → 60.1. WikiAnn Chinese and Japanese are split into single characters, so
  the model still sees a `▁` before every character. That input is unlike anything in pretraining,
  and moving the label does not change it. This explanation was not tested separately.
- Cebuano drops about 5 points for both sizes. Cebuano has the smallest test set, and seed std
  there is around 6, so this is within noise.

This is why the subword-labelling convention matters. *First subword* is the textbook choice,
and it silently assumes every word starts with a piece that carries content. For SentencePiece
models on text without spaces, that assumption breaks.

### 3.2 Does in-language data help? (multilingual vs English-only)

![Multilingual vs English-only XLM-R base](fig_uner_multi_vs_en.png)

Pooling the UNER training sets of 8 languages (English, Danish, Swedish, Portuguese, Croatian,
Serbian, Slovak, Chinese) raises the mean over non-English test sets from 72.5 to **86.5**.

- The biggest gains are where the language itself was in training: Chinese +48, Slovak +11,
  Croatian and Serbian +10, Portuguese Bosque +10.
- Languages that were **still unseen** also gain a little: German PUD +2, Russian PUD +5. This is
  consistent with related languages (other Slavic languages for Russian) helping.
- Not everything improves: Tagalog Ugnayan is flat (68.6 → 69.5), and Tagalog TRG and Cebuano
  move within their (large) error bars.

### 3.3 Breadth: 16 WikiAnn languages (silver)

![Zero-shot F1 on WikiAnn](fig_wikiann_zero_shot.png)

Trained on English WikiAnn, mBERT is ahead of XLM-R base on most languages here. The mean over 15
non-English test sets is 63.5 vs 59.2. The ranking of languages is the same for both:
Romance/Germanic languages and Greek are around 72–80, while Arabic (45–46), Hebrew (50–56),
Indonesian, Korean, Chinese (26–43) and Japanese (20–28) are far lower. Chinese and Japanese are
character-tokenised in WikiAnn, so the `▁` effect from §3.1 applies to XLM-R here too. These are
silver labels, so absolute numbers are not comparable with UNER.

### 3.4 Hindi: the original v1 setup, re-run

| Train on Hindi WikiAnn | Hindi test F1 |
|---|---|
| v1 (college notebook): mBERT, fixed 10 epochs, no dev-based selection | 91.3 |
| v2: mBERT, best epoch on dev, 3 seeds | **91.2 ± 0.1** |
| v2: XLM-R base, best epoch on dev, 3 seeds | 89.3 ± 0.2 |
| v2: zero-shot from English (mBERT / XLM-R base) | 67.2 / 67.2 |

The original number holds up under a stricter protocol. Training on Hindi itself beats English-only
transfer by 24 points, which shows what in-language data is worth for a language with a different
script.

## 4. Error analysis

Error buckets per language are in `results/*__seed42/errors.csv`.

- **Most errors are misses and spurious predictions, not confusion between types.** XLM-R base on
  English EWT has 902 correct entities, 102 missed, 81 spurious, 44 boundary errors and 40 type
  errors.
- **Russian is a type-confusion problem.** About 14% of Russian gold entities get the wrong type
  for both mBERT and XLM-R. That's 3–4× the English rate. Which type pairs get confused was not
  broken down, because per-sentence predictions were not kept from the cloud runs.
- **Chinese is a boundary and miss problem.** mBERT gets 16% of boundaries wrong, which is
  expected when entities are multi-character spans. XLM-R base misses 42% outright (see §3.1).

**Fragmentation vs F1.** For each test set, *fragmentation* is the average number of subwords per
entity word.

![Fragmentation vs F1, XLM-R base trained on English](fig_fragmentation_uner_en_xlmr-base.png)

| Model (trained on) | Spearman ρ (fragmentation, F1) |
|---|---|
| mBERT (English) | −0.42 |
| XLM-R base (English) | −0.40 |
| XLM-R large (English) | −0.62 |
| XLM-R base (English), skip-marker labels | −0.31 |
| XLM-R large (English), skip-marker labels | −0.54 |
| XLM-R base (8 languages) | +0.09 |

For English-only models, languages whose words get chopped into more pieces transfer worse. The
correlation is driven heavily by Chinese, which is both the most fragmented and the worst for
XLM-R. Once the model trains on the target languages, the correlation disappears (ρ ≈ 0.1). So
fragmentation predicts *zero-shot* difficulty, not a hard ceiling. With only 18 points, many from
the same language, this is descriptive, not a significance claim.

## 5. What worked, what didn't

**Worked**
- Gold UNER data with dev-only selection gives stable numbers. Seed std is under 1 point on most
  sets.
- A small amount of multilingual training data beats a 3× larger English-only model on average.
  The multilingual XLM-R base averages 86.5 against 70.8 for XLM-R large.
- The error buckets turned a surprising result (XLM-R losing on Chinese) into a concrete,
  checkable cause.

**Didn't / open**
- First-subword labelling is not neutral across tokenizers. It quietly hurt XLM-R on Chinese
  until the fix in §3.1b. Even with the fix, XLM-R base is still 3–5 points behind mBERT on
  Chinese, and WikiAnn Chinese and Japanese barely improve.
- XLM-R large was run with one seed only, so its per-language numbers have no error bars.
- No test of Indic languages beyond Hindi, by design (out of scope for this version).

## 6. Known caveats

- WikiAnn Chinese is character-tokenised and includes Wikipedia artefacts (for example
  `REDIRECT` split into letters).
- PUD treebanks are small (1,000 sentences) and some have few entities, so per-language F1 there
  has wide error bars.
- Some UNER test sets (Tagalog TRG, Cebuano) are tiny; their seed std reaches 4–5 points. Treat
  them as indicative only.
- WikiAnn and UNER use different label sources, so their numbers are never compared directly.
