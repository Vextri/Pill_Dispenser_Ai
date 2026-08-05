# Case Study: Known vs Hard Unknown

This report is a communication-focused stress-test.
Known reference uses seen-manufacturer training images.
Hard unknown uses unseen-manufacturer images where the baseline model
had the lowest true-class confidence.

## Overall

- Known reference (experiments\manufacturer_shift\case_study\known_reference_eval):
  - baseline: 27/30 (0.9000)
  - improved: 26/30 (0.8667)
  - Delta (improved-baseline): -0.0333

- Hard unknown (experiments\manufacturer_shift\case_study\unknown_hard_eval):
  - baseline: 12/18 (0.6667)
  - improved: 14/18 (0.7778)
  - Delta (improved-baseline): +0.1111

## Hard Unknown Per-Class Delta

| class | baseline_acc | improved_acc | delta | n |
|---|---:|---:|---:|---:|
| amlodipine_5mg | 1.000 | 0.667 | -0.333 | 3 |
| indomethacin_25mg | 1.000 | 1.000 | +0.000 | 3 |
| pantoprazole_40mg | 0.667 | 0.667 | +0.000 | 3 |
| naproxen_500mg | 0.333 | 0.333 | +0.000 | 3 |
| clopidogrel_75mg | 0.667 | 1.000 | +0.333 | 3 |
| hydrochlorothiazide_50mg | 0.333 | 1.000 | +0.667 | 3 |
