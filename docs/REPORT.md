# Report: zero-shot cross-lingual NER

> Draft. Sections marked *pending* are filled in from `results/` after the Colab runs. Nothing
> here is a measured result yet.

## 1. Question

How well does named entity recognition trained only on English carry over to other languages? How
much do (a) the choice of pretrained encoder and (b) a small amount of in-language training data
change that?

## 2. Setup

- **Models:** multilingual BERT (`bert-base-multilingual-cased`, the v1 model), XLM-RoBERTa base
  and large.
- **Data:** UNER v1 (gold) as the main benchmark; WikiAnn (silver) for 16-language breadth.
- **Protocol:** best epoch picked on dev; each test set scored once; strict entity-level F1; 3
  seeds for base models, mean ± std.
- **Configs:** `configs/*.yaml`. Training details are stored in every `metrics.json`.

## 3. Results

### 3.1 English → 12 languages (UNER, gold) — *pending*
Table: `docs/results_tables.md` · Figure: `docs/fig_uner_zero_shot.png`

### 3.2 Does in-language data help? (multilingual vs English-only) — *pending*
Figure: `docs/fig_uner_multi_vs_en.png`

### 3.3 Breadth: 16 WikiAnn languages — *pending*
Figure: `docs/fig_wikiann_zero_shot.png`

### 3.4 Hindi: the original v1 setup, re-run — *pending*
v1 reported 0.913 test F1 for mBERT after a fixed 10 epochs, with no dev-based selection.
Compare: mBERT and XLM-R trained on Hindi, and English-only models tested zero-shot on Hindi.

## 4. Error analysis — *pending*
- Error buckets per language (`results/*__seed42/errors.csv`)
- Fragmentation vs F1 (`docs/fig_fragmentation_*.png`, with Spearman ρ)

## 5. What worked, what didn't — *pending*

## 6. Known caveats
- WikiAnn Chinese is character-tokenised and includes Wikipedia artefacts (for example
  `REDIRECT` split into letters).
- PUD treebanks are small (1,000 sentences) and some have few entities, so per-language F1 there
  has wide error bars.
- Some UNER test sets (Tagalog TRG, Cebuano) are tiny. Treat them as indicative only.
