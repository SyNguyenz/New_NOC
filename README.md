# STR mixture contributor identification (NOC + who)

Raw PROVEDIt GlobalFiler profiles → the number of contributors and which reference donors they are.

Paths below are from the repo root. Step-by-step 10-fold / Kaggle run: [code/RUN_10FOLD.md](code/RUN_10FOLD.md).
Formulas: [code/FORMULAS.md](code/FORMULAS.md).

## Layout

```
preprocess.sh      raw -> data/foldK, one fold at a time
code/              all code (this is the Kaggle "code" dataset)
data_raw/          PROVEDIt CSVs + known genotypes
data/foldK/        a fold's finished dataset (built by preprocess.sh, not tracked)
reports/           generator / experiment reports
```

## Pipeline (raw → output)

```
data_raw/  (PROVEDIt CSVs + known genotypes)
   │  code/preprocess.py (preprocess.sh sets STR_FOLD):
   │      kit_raw · prepare/size pass · build_donor_geno · extract_phi_condition · synth/extract_genotypes ·
   │      build_real_attr · features/enrich · calibrate_*.py (fold's NOC1 train → code/data/*.json)
   ▼
code/data/  (real arrays + the generator's calibrated laws; working dir, rebuilt per fold)
   │  make_insilico.py --build 50000 --seed 42     (conditioned draws; writes gen_law.npy)
   ▼
code/data_insilico_w/  (in-silico train + real val/test/open)  ──copied to──▶  data/foldK/
   │  features/enrich.py                            (kaggle_run_increment1.py does this -> data_w_inc22/)
   ▼
code/train_set_transformer.py   model: code/models/set_transformer.py   decode: code/decode_layer.py
   ▼
code/results/<out_subdir>_seed<seed>/  {best_model.pt, last_model.pt, metrics.json, y_test_pred.npy, y_test_true.npy}
```

Every step from raw to output uses only the chosen fold: NOC1 is split by PCR tube, the calibrated laws are fitted
on that fold's NOC1 train, and the fold's real combos are excluded from the in-silico train.

## Run

```bash
bash preprocess.sh 0                                                       # raw -> data/fold0
INSILICO_W=data/fold0 python code/kaggle_run_increment1.py --seed 42       # enrich + train + decode
STR_DATA_DIR=<data_dir> python code/train_set_transformer.py --seed 42 --out_subdir <name>
STR_INIT_FROM=<ckpt> STR_EPOCHS=3 STR_LR=1e-4 ...                         # fine-tune
STR_EVAL_ONLY=1 STR_INIT_FROM=<ckpt> STR_DATA_DIR=<data_dir> ...          # decode/evaluate a checkpoint only
```

`bash preprocess.sh` with no argument prints its usage (several folds, ranges, `all`, `--override`).

Environment: `STR_DATA_DIR`, `STR_DEVICE` (cpu/cuda/mps), `STR_BATCH` (256 = recipe; 128 on a 4 GB card),
`STR_EPOCHS`, `STR_LR`, `STR_INIT_FROM`, `STR_EVAL_ONLY` (`STR_FOLD` is set by preprocess.sh).
Kit: `STR_KIT` = `3500_GF29cycles` (default) or `3500_F6C29cycles_hlfrxn`; raw folder, genotype file, dye
layout and repeat lengths come from `code/kit.py`, the number of loci from the data. Set it for preprocess and training alike.

## Model (`code/models/set_transformer.py`)

| component | choice |
|---|---|
| token | 8 fields per peak; marker embedding (16), each other field one linear + ReLU (8), projected to 128. The 5 relation fields are computed over the peaks that at least one panel donor carries, zero elsewhere (`code/features/enrich.py`) |
| encoder | 2 induced set attention blocks (ISAB; Lee et al., 2019), 4 heads, 32 inducing points, over all peaks |
| attribution head | per peak: share of the 45 panel donors and background |
| decoder | one learned slot per panel donor; one attribution-weighted, gated pass (no slot-attention rounds); LayerNorm + linear gives the donor logit |
| count | k = round(Σ p_c), clipped to 1..5, then the decode layer |
| parameters | 839,856 trained |

Objective (closed set only; the open split is never trained on): binary cross-entropy on the 45 donor logits plus per-peak
attribution cross-entropy, equal weight; no count term. 15% of shared peaks are dropped in training, private peaks never.
AdamW 6e-4, weight decay 1e-4, batch 256, 150 epochs, learning rate halved on a plateau. Selection = macro-over-NOC oracle
Recall@k on val (real NOC1 val + 15% of the in-silico combos, held out); no early stopping.

## Decode (`code/decode_layer.py`) — no trained weights, every parameter chosen on val

Steps, with p_c the network's donor probability:

- **D1 penalty:** if one peak holds a large share (`u_c ≥ u_min`) of the positive contributions to donor c's logit
  (gradient × input), that peak anchors c's level; `logit_c -= a · u_c · (1 − π_c)`, π_c = how plausible c's other
  alleles are next to the majors (donors with p > 0.5).
- **D2 support:** `logit_c += b · max(f1_c, .05) · f2_c · f3_c` where `f2_c ≥ f2_min`; f1 = allele coverage beyond the
  sample's background, f2 = c's proportion in a joint fit with the majors relative to the weakest major, f3 = relative p.
- Count k = round(Σ corrected p). Donors are ordered by a set-conditional greedy (score + 1.5 × newly explained height).
- **D3 drop:** the k-th donor is dropped when the height it newly explains is ≤ t.
- **Open score** (a donor outside the panel?): six panel-fit features (attribution background share, off-panel height,
  height left unexplained by the decoded set, Σp, 6th largest p, weakness of the k-th p), standardised on val, summed
  one-sided, flagged above the 95th percentile of val.

`decode_layer.py` can also rerank the order with an EM mixture-proportion estimate (`code/phi_rerank.py`, weight
`alpha` chosen on val). **The figures below are with that rerank off (`alpha = 0`)**, except the exact-set rows by NOC,
which include it (it moves the overall exact-set rate by 0.002 on average).

The eval prints COUNT (sum of p and decoded k), ID (at the true k and at the decoded k) and OPEN SET reports,
each with per-class precision / recall / F1 and macro / micro averages.

## Results

GlobalFiler (3500, 29 cycles). 10 folds, each holding out 5 of the 50 donors; trained on in-silico mixtures and real
single-source profiles only; no test donor combination in training; tested on every real profile (25,154 in total,
14,093 of them mixtures). Mean ± SD over folds.

| task | metric | result (10 folds) |
|---|---|---|
| Count (NOC) | macro F1, NOC1–5 | 0.950 ± 0.009 |
| Identification | exact donor set at the decoded k (all NOC) | 0.953 ± 0.009 |
| | macro F1 over donors, NOC2–5 | 0.911 ± 0.010 |
| Open set | AUROC | 0.927 ± 0.020 |

By number of contributors (9 folds: 0 and 2–9; the per-class output of fold 1 was not kept):

| | NOC1 | NOC2 | NOC3 | NOC4 | NOC5 |
|---|---|---|---|---|---|
| count F1 | 0.996 ± 0.002 | 0.971 ± 0.005 | 0.953 ± 0.009 | 0.923 ± 0.022 | 0.912 ± 0.031 |
| exact donor set, decoded k | 0.992 ± 0.002 | 0.957 ± 0.011 | 0.957 ± 0.012 | 0.945 ± 0.017 | 0.809 ± 0.055 |
| exact donor set, true k | 0.997 ± 0.000 | 0.996 ± 0.003 | 0.988 ± 0.006 | 0.973 ± 0.012 | 0.855 ± 0.025 |

**Decoded k** is the number of contributors the model estimates itself: this is the result in use.
**True k** assumes the number of contributors is known beforehand; casework does not supply it, so that row is only an
upper reference for identification, not an achievable result.
