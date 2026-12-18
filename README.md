# TI2Net reproduction

Reproduction of **TI2Net: Temporal Identity Inconsistency Network for Deepfake Detection**
(Liu et al., WACV 2023). Official code: https://github.com/BaopingLiu/TI2Net (included here as a
submodule, pinned at commit `4702844`, unmodified).

This is the temporal branch of a larger multimodal deepfake-detection project. Work follows four stages:
reproduce → diagnose → improve → new method. **Stage 1 (reproduce) is in progress**: FF++ is done,
cross-dataset tests are not.

Every decision and every deviation from the paper or the official code is recorded in a decision log
that is kept outside this repository. The codes `D0xx` in this repo refer to entries of that log.

## Method in one paragraph

Each frame's face is cropped (dlib), turned into a 1024-D identity vector (ArcFace ResNet-18 on the
grayscale face and its mirror image), and the differences between consecutive vectors of 64 frames are
fed to a bidirectional GRU that classifies the video as real or fake. The idea: a real person's identity
vector changes smoothly over time; a forged face does not.

## Results so far

Video-level AUC %, trained on FF++. Labels are never mixed: *paper* = as printed, *official code as-is*
= the authors' code run unchanged, *our run* = our corrected code.

| Source | FF++ | Note |
|---|---|---|
| Paper | 99.95 | raw FF++ |
| Official code as-is (R0) | 93.03 best / 92.48 last epoch | c23; tests on 1 real video vs 1,000 fakes |
| Our run (R1), 3 seeds | **97.81 ± 0.27** | c23; official split, 140 real + 560 fake test videos |

R0 and R1 use different test sets and **cannot be compared with each other**.

Other R1 runs (one seed each, same test set as the R1 baseline):

| Run | Video AUC % | What it tests |
|---|---|---|
| `r1_random` | 93.60 | paper's random frame sampling instead of the code's fixed stride 2 |
| `r1_lap` | 73.20 (not converged) | paper's anchor-positive loss term, commented out in the official code |
| `r1_no_df` / `no_ff` / `no_fs` / `no_nt` | 80.61 / 88.05 / 79.12 / 79.77 on the unseen type | train on three fake types, test on the fourth |
| `r1_official_flaws` | 97.15 | two official training flaws put back (fixed anchor, double softmax) |

Cross-dataset results (DFD, Celeb-DF v1/v2, DeeperForensics): **not available yet**.

### What we found in the official code

- The test uses a single real video against all test fakes, and "video-level" AUC is sequence-level.
- The checkpoint is chosen on the test set, and the reported number is the best epoch.
- The train/test split is random, unseeded, and not the official FF++ split.
- The anchor of the triplet loss is always the same real video.
- Softmax is applied twice.
- The paper's random frame sampling and its `L_ap` loss term are not what the released code runs.

Each point can be checked against the official code in `TI2Net/` (`train.py`, `utils/dataset.py`).

### Limits

- FF++ c23, not raw as in the paper; faster face detection than the authors' setting (D015, D022).
- All variant runs except the baseline have one seed.
- The cause of the 2-point gap to the paper is not established.

## Layout

| Path | Content |
|---|---|
| `TI2Net/` | official repo (git submodule), reference only |
| `src/extract_ids.py`, `src/merge_ids.py`, `src/check_merge.py` | video → identity vectors, merge, checks |
| `src/r0/` | R0: launcher that runs the official training files unmodified |
| `src/r1/` | R1: corrected training (`train_r1.py`), cross-dataset scoring (`eval_cross.py`), FF++ split lists |
| `kaggle/` | Kaggle notebooks for extraction (FF++, Celeb-DF v1/v2, DFD) |
| `docs/` | notes, logs |

Not in the repo: datasets, identity vectors, model weights, run outputs, the paper PDF.

## Running

```bash
git clone --recurse-submodules <this repo>
```

Environment used: Python 3.11, PyTorch 2.11 (CUDA 12.8), numpy, scikit-learn. ArcFace weights
(`resnet18_110.pth`) come from the official repo's link and go in `TI2Net/pretrained/`.

```bash
# 1. identity vectors (FF++ c23), then merge into six files
python src/extract_ids.py --ffpp_root <FF++ folder> --compression c23 --out_dir id_vectors/FFpp_c23 --detect_height 360 --upsample 0
python src/merge_ids.py --in_dirs id_vectors/FFpp_c23 --out_dir <data folder>

# 2. R0: official code as-is
python src/r0/run_r0.py train --name r0_seed0 --seed 0 --gpu 0 --drop_short --data <data folder>

# 3. R1: corrected baseline
python src/r1/train_r1.py --name r1_seed0 --seed 0 --gpu 0 --data <data folder>

# 4. cross-dataset test of a finished R1 run
python src/r1/eval_cross.py --run runs/r1_seed0 --data <other dataset folder> --name cdf2 --gpu 0
```

See `src/r0/README.md` and `src/r1/README.md` for options and outputs.

## Credit

All credit for the method goes to the TI2Net authors. Datasets (FaceForensics++, Celeb-DF, DFD) are
subject to their own licences and are not redistributed here.
