# Multilingual Named Entity Recognition

Find the **people, organisations and places** mentioned in text written in a dozen languages, and
measure honestly how well that works in each one.

The project asks one main question: **if a model only ever sees labelled English, how well does it
find names in Danish, Russian, Chinese or Tagalog?** This is *zero-shot cross-lingual transfer*. It
matters because labelled data is expensive and most languages have very little of it.

> **Version history.** This began as a college project: fine-tuning multilingual BERT on Hindi
> WikiAnn (entity F1 0.913). That notebook is preserved under the
> [`v1-college`](../../tree/v1-college) tag. Version 2 is a rebuild from scratch that widens the
> scope, adds proper baselines and evaluation, and reproduces the original Hindi setup as one
> experiment among many.

## Results at a glance

29 training runs on Colab L4 GPUs; strict entity F1 × 100. Full write-up with figures:
[`docs/REPORT.md`](docs/REPORT.md). Every number traces to `results/<run>/metrics.json`.

| Setup (UNER, gold labels) | English test | Mean over 16 non-English test sets |
|---|---|---|
| mBERT, trained on English only | 81.3 ± 0.8 | 78.3 |
| XLM-R base, trained on English only | 83.3 ± 0.2 | 72.5 |
| XLM-R large, trained on English only (1 seed) | 84.5 | 70.8 |
| XLM-R large, English only, **label fix** (1 seed) | **86.9** | 82.2 |
| **XLM-R base, trained on 8 languages** | 83.8 ± 0.4 | **86.5** |

![English-only XLM-R with and without the label fix](docs/fig_uner_label_fix.png)

**Findings**
1. **English-only training transfers well to European languages**, usually within a few points of
   English. Russian is about 10 points lower, and most of its extra errors are entities given the
   wrong type.
2. **XLM-R falls apart on Chinese when trained on English only** (39 vs 69 for mBERT), and the
   cause is in the tokenizer. In 86% of Chinese words, XLM-R's first token is an empty "new word"
   marker. That empty token is the one the label is attached to. In English this happens to only 9%
   of words, so the model rarely learns from it. **Moving the label to the first real piece fixes
   most of it**: Chinese rises from 15–21 to 72–80 for XLM-R large, and from 38–45 to 65–75 for
   XLM-R base. Other languages stay unchanged on average. With the fix, XLM-R large is the best
   English-only model, Chinese included.
3. **A little in-language data beats a bigger model.** XLM-R base trained on 8 languages averages
   86.5 on non-English sets. The 3× larger English-only XLM-R large averages 82.2, even with the
   label fix. Languages
   that are still unseen, like German and Russian, improve by 2–5 points.
4. **The original Hindi result holds up.** Re-run with dev-based selection and 3 seeds, mBERT on
   Hindi WikiAnn scores 91.2 ± 0.1, against 91.3 in v1. English-only transfer to Hindi reaches
   only 67.

## What's measured

| Experiment | Train on | Test on | Question |
|---|---|---|---|
| `uner_en_{mbert, xlmr-base, xlmr-large}` | English (UNER EWT) | 18 UNER test sets, 12 languages | How far does English-only training transfer, and does a bigger or better-pretrained encoder transfer further? |
| `uner_multi_xlmr-base` | 8 languages pooled | same 18 test sets | How much does a little in-language data help, including for languages still unseen? |
| `wikiann_en_{mbert, xlmr-base}` | English WikiAnn | WikiAnn in 16 languages, incl. Arabic, Hindi, Japanese, Swahili | Breadth: does the pattern hold for distant scripts? |
| `*_skipmark` (XLM-R, English only) | as above | as above | Does labelling the first real subword, not a bare "▁", fix Chinese? |
| `wikiann_hi_{mbert, xlmr-base}` | Hindi WikiAnn | Hindi WikiAnn | The original v1 setup, re-run properly, as an in-language reference point. |

Every base-size experiment runs with **3 seeds** and is reported as mean ± standard deviation.

**Datasets**
- [Universal NER v1](https://www.universalner.org/) (Mayhew et al., NAACL 2024): *gold*,
  human-annotated PER/ORG/LOC on Universal Dependencies text. CC BY-SA 4.0. This is the main
  benchmark.
- [WikiAnn](https://huggingface.co/datasets/unimelb-nlp/wikiann) (Pan et al., 2017): *silver*
  labels generated automatically from Wikipedia links. Noisier, so it's used only for language
  breadth, and its numbers are never compared directly with UNER's.

## How it works

1. **Data.** UNER is read straight from its official `.iob2` files (the Hugging Face loader for
   it no longer runs on current `datasets`). Both corpora are mapped onto one 7-tag IOB2 label set.
2. **Subword alignment.** Corpora label *words*, but the model sees *subwords*. The first subword
   of each word carries the label, and the rest are ignored by the loss. Words cut off by the
   length limit are predicted as `O` and still scored, so truncation can't hide errors.
3. **Training.** Hugging Face `Trainer`, linear warm-up and decay, and mixed precision. The best
   epoch is chosen on the **dev** split only. Test sets are touched once, at the end.
4. **Scoring.** Entity-level strict F1 (`seqeval`, IOB2 scheme): an entity counts only if its
   type and both boundaries are exactly right.
5. **Error analysis.** Every gold entity a model gets wrong is bucketed as *wrong type*, *wrong
   boundary* or *missed*, and unmatched predictions as *spurious*, per language. A second table
   measures how finely the tokenizer chops each language's words, to test whether heavy
   fragmentation predicts poor transfer.

## Repository layout

```
src/mner/        library: data loaders, alignment, training, evaluation, analysis, inference
configs/         one YAML per experiment (smoke.yaml is a 1-minute pipeline check)
tests/           pytest: parsing, label repair, alignment, scoring, error buckets, word splitting
notebooks/       Colab launcher (generated by build_colab_notebook.py)
app/             Gradio demo
results/         small per-run result files (metrics, configs, analysis tables) from the Colab runs
docs/REPORT.md   write-up: results, figures, what worked and what didn't
```

## Running it

```bash
uv venv && uv pip install -e ".[dev,demo]"
pytest                                            # 38 tests, CPU-only
mner-train --config configs/smoke.yaml            # end-to-end check on a tiny model (~1 min)
mner-train --config configs/uner_en_xlmr-base.yaml --seed 42 --seed 43 --seed 44   # needs a GPU
mner-analyze --run runs/uner_en_xlmr-base__seed42 # error types + fragmentation tables
mner-report --runs results --out docs             # tables and figures for the report
python app/app.py --model runs/uner_multi_xlmr-base__seed42/model   # local demo
```

Full training runs go through [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb). It
writes everything to Google Drive, skips runs that already finished, and ends by downloading a
small `results_bundle.zip` to unpack into this repo.

## Limitations

- Three entity types only (PER/ORG/LOC). UNER and WikiAnn share no finer-grained types.
- The demo splits text into words with a simple script-aware rule. Chinese and Japanese are split
  per character (matching WikiAnn), not into real words.
- WikiAnn labels are machine-generated. A drop on WikiAnn can be label noise as well as model
  error.
