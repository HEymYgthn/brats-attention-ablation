# Do attention gates help a 3D U-Net on BraTS 2021? A three-seed ablation

This repository contains the code, per-case results and figures for a small, controlled comparison of a standard 3D U-Net and a 3D Attention U-Net (Oktay et al., 2018) for brain tumor segmentation on BraTS 2021.

**Short answer:** in this setup, adding attention gates gave **no measurable benefit**. The standard U-Net scored slightly higher on average, but the difference is within seed-to-seed variation (three seeds per architecture), so the data support neither a benefit nor a harm.

This is a student-scale study run on a single Colab T4 GPU. It is not the official BraTS evaluation protocol and makes no state-of-the-art claim.

## Results (held-out test set, 126 cases, evaluated once per run)

Mean Dice over three seeds (42, 43, 44) per architecture, mean ± SD across seeds.

| Architecture | WT | TC | ET | Mean of 3 regions |
|---|---|---|---|---|
| Standard 3D U-Net | 0.915 | 0.865 | 0.858 | 0.8796 ± 0.0029 |
| 3D Attention U-Net | 0.906 | 0.858 | 0.857 | 0.8735 ± 0.0036 |

- Difference in the 3-region mean (standard − attention): 0.006 (Welch 95% CI −0.0015 to +0.0136, p = 0.088, seed-level test with n = 3 per group).
- Attention gates add 88,732 parameters (0.4% of about 22.6M).
- A seventh run (attention, cosine learning-rate schedule, seed 42) is exploratory and not part of the comparison (mean Dice 0.8736).
- WT = whole tumor (labels 1, 2, 3 after remapping), TC = tumor core (1 and 3), ET = enhancing tumor (3). Original BraTS label 4 is remapped to 3.

### Where the models fail

Per run, 8–11 of 126 test cases have TC Dice below 0.5, and eight cases have TC Dice below 0.5 in at least five of the six runs (`BraTS2021_01152, 01159, 01435, 01483, 01504, 01505, 01531, 01535`). Several have no or very small enhancing tumor. For two of the three inspected cases (01505, 01535) the models locate the tumor (WT Dice ≥ 0.90) but label the large non-enhancing core as edema; for 01531 the reference annotation is unusual. These are illustrations of three hand-picked failures, not a test of the cause (`figures/fig4_failure_cases.png`).

## Repository layout

```
code/
  veri_bolme_v3.py       data split: 1000 train / 125 model-selection / 126 test
  train_v3.py            3D U-Net (+ optional attention gates), training loop
  eval_v3.py             sliding-window evaluation (Dice, HD95); test split can be run once per run
  analyze_v3.py          bootstrap CIs and seed-level comparisons
  summarize_results.py   recomputes the table above from results/ (CPU only)
  make_figures.py        Figures 1-3 from results/ (CPU only)
  make_fig4_colab.py     Figure 4 (needs the trained weights, the data and a GPU)
results/
  test_predictions_metrics/   per-case test metrics, one CSV per run
  training_history/           per-validation training history, one CSV per run
figures/                      figures 1-4
```

## Reproducing the numbers and figures (no GPU, no data needed)

```bash
pip install -r requirements.txt
python code/summarize_results.py     # table and Welch tests
python code/make_figures.py          # Figures 1-3 into figures/
```

## Re-training from scratch (Colab, GPU, BraTS 2021 data)

The scripts were written for Google Colab with Google Drive mounted at `/content/drive/MyDrive/Colab Notebooks` (see `DRIVE` in `train_v3.py`); change it for other setups. The environment used had a T4 GPU (about 9 minutes per epoch).

1. Obtain BraTS 2021 from the challenge organizers (see below) and build the case list.
2. `veri_bolme_v3.py` creates the train / model-selection / test split (stratified by reference whole-tumor volume, seed 2026).
3. Train, for each seed (`--seed 42/43/44`) and each architecture:
   ```
   %run train_v3.py --run R1_attention --arch attention --seed 42
   %run train_v3.py --run R2_plain     --arch plain     --seed 42
   ```
4. Evaluate once on the test split per run: `eval_v3.py --run_dir <run> --split test --tta none`. The script writes a marker file and refuses to evaluate the test split of the same run a second time unless `--force` is given.

Key settings: patch 128³, AdamW (lr 1e-4, weight decay 1e-5), loss 0.5·Dice + 0.5·cross-entropy, mixed precision, gradient accumulation 8, validation every 2 epochs, ReduceLROnPlateau, early stopping, sliding-window inference with overlap 0.5 and no test-time augmentation.

## Data

BraTS 2021 data are **not** included and may not be redistributed here. Request access from the organizers (RSNA-ASNR-MICCAI BraTS 2021 challenge). Only the 1251 cases with public labels were used; the official validation cases have no public labels and were not used. Case IDs appear in the result CSVs.

## Limitations

- Three seeds per architecture and one dataset; small differences cannot be resolved.
- Evaluation uses the preprocessed data and our own pipeline, not the official BraTS online evaluation.
- The test and model-selection sets are drawn from the 251 cases that also served as the validation set of an earlier pilot run.
- No hyperparameter search per architecture; results may differ with tuning.

## AI assistance

The code, analysis and manuscript were developed with assistance from Claude (Anthropic). The authors are responsible for the content.

## License and citation

Code is released under the MIT License (see `LICENSE`). Please also cite the BraTS papers when using the data (Menze et al. 2015; Bakas et al. 2017; Baid et al. 2021). Citation details for this repository are in `CITATION.cff` (to be completed after the paper is final).
