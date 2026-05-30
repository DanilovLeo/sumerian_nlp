# Sumerian → English Machine Translation with ByT5 + Back-Translation

Byte-level NMT for Sumerian→English on the COLING 2020 split. Our back-translation
model reaches **26.75 BLEU (13a)**, surpassing the prior state of the art of
**21.6 BLEU** (Punia et al. 2020, "Extended Translator") on the same split.

## Result

| Method | BLEU (13a) | BLEU (none) | chrF |
|---|---|---|---|
| Punia et al. 2020 (Extended) — prior SOTA | 21.6 | — | — |
| ByT5-base (forward baseline) | 25.61 | 15.52 | 47.66 |
| ByT5-base + back-translation | **26.75** | 17.20 | **49.42** |

All rows above are evaluated with beam search (beams = 4) on the test set.
See the report for the tokenization discussion: the raw `none` score is depressed
by corpus surface conventions (space-before-punctuation, `NUMB` number masking);
under a conform-to-reference rescore the +BT `none` rises to 26.07. We rest the
SOTA claim on the standard 13a metric, which is most comparable to the metric used
by Punia et al.

## Method

1. **Forward model F (Su→En):** fine-tune `google/byt5-base` on the parallel corpus.
2. **Back-translation:** fine-tune `google/byt5-small` En→Su (model B), translate
   ~26.6k monolingual English lines into synthetic Sumerian, filter to 19,851 good
   pairs, and retrain F on real + synthetic (27,968 pairs total).
3. **Retrieval hybrid:** documented as a *negative* ablation (lowered 13a, 26.75 → 26.05).

## Repository contents

| File | Description |
|---|---|
| `NLP_project_gpu.ipynb` | **Primary run.** Produces the comparison table above (baseline, +BT, retrieval ablation), beams = 4. |
| `NLP_project_upgrade.ipynb` | Follow-up run with the conform/symmetric `none` rescore and beams = 8 decoding (the §5.4 tokenization study). |
| `results.csv` | Test metrics from the primary run. |
| `results_final.csv` | +BT metrics under the conform/symmetric protocol (beams = 8). |
| `synthetic_pairs.json` | 19,851 filtered (synthetic-Sumerian, real-English) back-translation pairs. |

## Data

Fetched at runtime by the notebook via `git clone` (not committed):

- **Parallel corpus + COLING 2020 split:** [cdli-gh/Machine-Translation](https://github.com/cdli-gh/Machine-Translation)
- **Monolingual English for back-translation:** [cdli-gh/Semi-Supervised-NMT-for-Sumerian-English](https://github.com/cdli-gh/Semi-Supervised-NMT-for-Sumerian-English) (`MASS-snmt/data/mono/train.en`)

The corpus is distributed with numbers masked as `NUMB` and spaces before
punctuation; both conventions are preserved throughout.

## Reproduce

Requires Python 3.11 and a single GPU with ~80 GB (A100). Install PyTorch for your
CUDA build, then:

```bash
pip install -r requirements.txt
python -m ipykernel install --user --name runpod-py --display-name runpod-py
```

Open `NLP_project_gpu.ipynb`, select the kernel, and **Run All**. The notebook is
self-contained and seed-fixed; it clones the data, trains F and B, generates and
filters synthetic pairs, retrains F+BT, and writes the results CSV (~1.5 h end to end).

**Note:** the notebook saves checkpoints with `save_safetensors=False` (a ByT5 +
`transformers==4.44.2` compatibility choice). Keep the pinned versions in
`requirements.txt` to avoid serialization issues.
