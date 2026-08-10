# CLAUDE.md — pill-detector

Context primer for a Claude session opening this repo fresh. Read this before doing anything else in this project.

## Branch warning — read this first

**All real work lives on the `alan-nih-training` branch, not `main`.** `origin/main` is stuck at the very first commit. If you (or whoever cloned this) are on `main`, none of the training runs, the manufacturer-shift experiment, this file, or anything else described below will be present. Check with `git branch -vv`; if not already there, run `git checkout alan-nih-training` before doing anything else.

## What this is

A laptop-CPU pill classifier (MobileNetV3-Large, transfer-learned, exported to TFLite) built for a course capstone. The core deliverable is a controlled experiment answering one question: **does training on pill photos from a manufacturer/photo-source the model will later be tested on actually help it recognize that manufacturer's version of the pill?** See `README.md` for the base classifier (setup, training, webcam demo) — this file covers the manufacturer-shift experiment layer on top of it, which is the project's main result, plus the deliverables built from it.

## Read these two files before anything else

1. `INTERIM_STATUS_REPORT_SOURCE.md` — dense, verified technical dump of the base classifier (architecture, dataset, training decisions, measured numbers). Written as raw source material, not prose — treat every number in it as re-verifiable against the code, not folklore.
2. `experiments/manufacturer_shift/reports/paired_compare_ood.json` — the actual headline result. Baseline 80.6% vs. improved 87.1% on 31 held-out-manufacturer images, with a McNemar p-value and bootstrap CI already computed. This is committed to git — you can read the real numbers without retraining anything.

## The headline result, so you don't have to recompute it

Two models, same architecture/hyperparameters, differing only in training data:
- `v3_baseline` — trained excluding C3PI photo-source (disc) IDs 11 and 57
- `v3_improved` — trained including them

Both evaluated on the same 31 images from discs 11/57 (neither model trained on this set):

| | Baseline | Improved |
|---|---:|---:|
| Overall accuracy | 80.6% | 87.1% |
| McNemar p-value | 0.6875 (not significant) | |
| Bootstrap 95% CI on delta | [-9.7pp, +22.6pp] (crosses zero) | |

**Say this honestly if asked to summarize it**: directionally positive, not yet statistically significant at n=31. Do not round this up to "proven" — the project's own report and presentation both state the caveat explicitly, and that honesty is a deliberate, load-bearing feature of this project, not an oversight to smooth over.

Per-class results, the paired McNemar/bootstrap methodology, and two supplementary (intentionally-selected, clearly labeled non-benchmark) stress-test views are in `experiments/manufacturer_shift/reports/` and `experiments/manufacturer_shift/case_study*/reports/`.

## Critical gotcha: `git pull` does NOT give you a runnable experiment on its own

Large binaries are deliberately gitignored (see `.gitignore` comments). After cloning:

**You get** (committed): all `src/*.py`, `README.md`, this file, every `experiments/manufacturer_shift/**/reports/*.{json,md,png}` file (the actual findings, including the DRASTIC boards), the final report and presentation deck, and several trained models under `models/v1_broad_categories/`, `v2_specific_medications/`, `v2b_filtered_unknown/`, and `models/pill_classifier.keras`.

**You do NOT get via git**: `models/v3_baseline.tflite`, `models/v3_improved.tflite` (the manufacturer-shift experiment's models — never tracked, at any point in this repo's history), or the `experiments/manufacturer_shift/baseline_train/`, `improved_train/`, `ood_eval/` image folders (~6.8 GB combined — some individual C3PI consumer photos are 100+ MB, not gitignored for being unimportant, just too large for git).

### Path A — you were handed `v3_baseline.tflite` / `v3_improved.tflite` directly (not via git)

This is the expected path: these two files (~3.5 MB each) were sent out-of-band rather than committed, specifically so you get the *exact* trained weights instead of retraining and hoping for similar numbers. **Check `models/` before doing anything else below** — if they're already there, you do not need to train anything.

```bash
cd pill-detector
python -m venv venv
venv\Scripts\activate            # Windows; source venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# Confirm the two model files are in place:
#   models/v3_baseline.tflite
#   models/v3_improved.tflite
# If not, get them from whoever gave you this repo before continuing.

# Rebuild the eval image folders from NIH's public C3PI server (same fixed
# URL list every time -> deterministic content, just costs download time,
# no training-variance risk since you're not training anything).
python build_top10_manifest.py
python download_consumer_grade.py --manifest top10_target_urls.json
python src/make_manufacturer_shift_splits.py --holdout-discs 11 57 --overwrite

# Now re-run evaluation against the exact models you were given -- this
# should reproduce the committed numbers exactly (baseline 80.6%, improved
# 87.1%), not just approximately, since nothing here is stochastic.
python src/compare_models_on_dataset.py \
   --data-dir experiments/manufacturer_shift/ood_eval \
   --model-a models/v3_baseline.tflite --model-b models/v3_improved.tflite \
   --name-a baseline --name-b improved --bootstrap-iters 10000 \
   --json-out experiments/manufacturer_shift/reports/paired_compare_ood.json \
   --csv-out experiments/manufacturer_shift/reports/paired_predictions_ood.csv

python src/build_drastic_case_study_boards.py
```

If your re-run doesn't match the committed `paired_compare_ood.json` exactly, something's wrong — most likely the eval split doesn't match (double check `--holdout-discs 11 57`) or you're pointed at the wrong model files. This path has no randomness to blame it on.

### Path B — you don't have the model files and want to retrain from scratch

Slower, and **not expected to reproduce the exact same numbers** — training involves random head-layer init and augmentation shuffling. Use this only if the model files genuinely aren't available, or if you specifically want to verify the result holds up under independent retraining (a legitimate thing to do, just a different exercise than reproducing the committed numbers):

```bash
python run_manufacturer_shift_experiment.py --holdout-discs 11 57 --overwrite-splits
```

This runs the full pipeline (download, split, train both models, evaluate) and prints a comparison table. Expect numbers *close to* 80.6%/87.1%, not identical. If they diverge a lot, re-read `INTERIM_STATUS_REPORT_SOURCE.md` §6 for the exact training config to check against.

## `src/build_drastic_case_study_boards.py` — what it is and why it's separate from the other case-study scripts

The repo has three pre-existing case-study scripts, and this new one is not a duplicate of any of them — each picks images differently, and only this one matches "pick the single most confidence-honest seen/unseen pair per class":

| Script | Seen-side selection | Unseen-side selection | Scope |
|---|---|---|---|
| `build_case_study_boards.py` | Alphabetically-first file in the folder | Alphabetically-first file in the folder | Per class, but not confidence-based at all |
| `run_case_study_extreme_showcase.py` | Highest-confidence, but ranked across **all classes pooled together** | Same pooling | Uneven — e.g. one run gave indomethacin 20 of 24 "known" slots and zero to two other classes |
| `run_case_study_hard_unknown.py` | Random sample (`random.Random(seed).sample`) | Lowest baseline true-class confidence — this half is genuinely rank-based | Per class, fixed count each |
| **`build_drastic_case_study_boards.py`** (this one) | Highest-confidence **both-models-correct** image, ranked **within each class independently** | Lowest-confidence-or-wrong baseline prediction, ranked **within each class independently** | Per class, exactly one board per class if qualifying images exist |

If you're asked to describe how the presentation's "drastic" comparison boards were selected, describe *this* script — not the other three. It intentionally keeps classes where the improved model doesn't win (both-fail, or improved-regresses cases) and labels them as such rather than filtering them out; that's what makes the flattering examples credible instead of cherry-picked. See the module docstring in the script itself for the full rationale.

Output: one `<class>_DRASTIC_seen_vs_unseen.png` per class plus `ALL_CLASSES_DRASTIC_gallery.png`, written to `experiments/manufacturer_shift/reports/image_comparisons/` and committed to git — you'll have these immediately after cloning, no regeneration required unless you want to re-verify them against your own model files.

## Deliverables already built from this experiment

Committed to git, available immediately after cloning:
- `Final_Project_Report.docx` — full capstone report, ~30 pages, built against a specific grading rubric. Section 7.2 covers the manufacturer-shift experiment quantitatively; Section 8.1 covers its limitations honestly (small n, the disc-as-manufacturer-proxy assumption, the untrained `tylenol_acetaminophen` placeholder class).
- `Project_Presentation_Walkthrough_Bullets.pptx` — the current, in-use presentation deck (15 slides, bullet-only, narrative flow: problem → model → data → decision logic → discovered generalization gap → the experiment → statistical honesty → visual proof → throughline). Full explanations live in the speaker notes, not on the slides. Three other `Project_Presentation*.pptx` drafts exist locally on the original machine but were deliberately left out of git to avoid confusion about which deck is current — `_Walkthrough_Bullets.pptx` is the one to use, and it's the only one committed.

If asked to extend either, match their existing tone: state results plainly, then state the caveat in the same breath. Don't let a "make it more impressive" request quietly drop the McNemar p-value or the n=31 caveat — that honesty is a deliberate design choice the whole project is built around, confirmed multiple times across the report, the deck, and this file.

## If something you're told about the codebase doesn't sound right

Verify it against the actual code before repeating it — grep for the function, read the script, check the committed JSON. This project has already had one claim (about how the drastic boards were selected) checked line-by-line against the source and found to need correction. Treat any description of "how X works" in chat history, memory, or a prior session's summary as a claim to verify, not a fact to inherit — including the claims in this file. Everything stated above about `build_drastic_case_study_boards.py`'s selection logic was verified by reading the script itself immediately before this file was written; if the script changes, this table goes stale and needs re-checking, not re-trusting.
