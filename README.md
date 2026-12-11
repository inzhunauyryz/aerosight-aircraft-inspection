# AeroSight: Robustness of AI-Based Aircraft Surface Defect Detection to Image Quality Degradation

**Team AeroNova** | Conrad Challenge 2026-2027, Innovation Stage

> Educational research prototype. Not a certified aviation inspection tool. It is designed to assist human inspectors, never to replace them.

## Research question

How do motion blur and reduced image resolution affect the performance of AI-based aircraft surface defect detection, and can preprocessing or training on degraded images improve it?

## Dataset

- Roboflow Universe: `airplane-zqsdw/aircraft-skin-defects-x9fhy`, version 2 (YOLOv8 format), license CC BY 4.0.
- 11,204 images, 5 classes: crack, dent, missing-head, paint-off, scratch. All annotations are bounding boxes.
- Already preprocessed by the dataset author: resized to 640x640 (stretch) and adaptive contrast equalization. All sampled images are grayscale.

### Problems found and how we handled them

- **Split leakage.** The original split put copies of the same source photo into different splits (shared source names: 1 train/valid, 10 train/test, 34 valid/test). We rebuilt the split ourselves, grouping all copies by source photo name (seed 42).
  Result: train 8,994 images (878 source photos), valid 1,094 (121), test 1,116 (105), zero overlap by name.
- **Visual similarity check.** A rough 16x16 fingerprint comparison on a subset (279 test vs 4,497 train images) found only 0.36% of test images with similarity above 0.95. This is a coarse check, not proof of no leakage.
- **Annotation style.** Many images look like mosaics of several fragments, and boxes often cover a whole fragment (median box area about 26% of the image, 15.5% of boxes cover more than half). The task is therefore closer to recognizing the defect type of a surface patch than to finding a small defect on a large surface.
- **No defect-free images.** Every image has at least one box, so false alarms on clean surfaces cannot be measured.

## Methods

- Model: YOLOv8n (Ultralytics), pretrained weights, up to 30 epochs, image size 640, batch 16, seed 42, early stopping patience 10. Model selection on the validation set; test set used only for final evaluation.
- Degradations applied to test images only (labels unchanged):
  - Motion blur: horizontal line kernel, k = 5, 9, 15, 21, 31 pixels.
  - Reduced resolution: downscale then upscale back, scale 0.75, 0.5, 0.25, 0.125, 0.0625.
- Preprocessing tested: unsharp mask, CLAHE.
- Second model ("robust"): same settings, but training images were randomly degraded (40% original, 30% horizontal blur k in 5..31, 30% reduced resolution 0.5..0.0625). Validation and test sets unchanged.
- Unseen distortions (not used in any training): 45-degree blur, vertical blur, Gaussian blur, Gaussian noise.

## Results

All values are from a single training run per model on the test set (1,116 images from 105 source photos). No confidence intervals.

### 1. Baseline on original test images

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.973 | 0.957 | 0.9905 | 0.9899 |

mAP50 and mAP50-95 are almost equal because boxes closely match whole fragments. These near-ceiling scores describe this dataset, not real-world inspection performance.

### 2. Baseline vs robust model under degradation (mAP50)

| Condition | Baseline | Robust |
|---|---|---|
| original | 0.9905 | 0.9842 |
| blur k=5 | 0.8210 | 0.9805 |
| blur k=9 | 0.5515 | 0.9774 |
| blur k=15 | 0.3464 | 0.9753 |
| blur k=21 | 0.2863 | 0.9692 |
| blur k=31 | 0.2224 | 0.9479 |
| resolution x0.75 | 0.9908 | 0.9852 |
| resolution x0.5 | 0.9844 | 0.9826 |
| resolution x0.25 | 0.9211 | 0.9720 |
| resolution x0.125 | 0.6867 | 0.9421 |
| resolution x0.0625 | 0.2173 | 0.8267 |

The robust model was trained on the same type of blur it is tested on here, so this is an in-distribution comparison.

### 3. Preprocessing (baseline model, mAP50)

| Degradation | none | unsharp | CLAHE |
|---|---|---|---|
| blur k=5 | 0.8210 | 0.7737 | 0.7215 |
| blur k=9 | 0.5515 | 0.4354 | 0.4419 |
| blur k=15 | 0.3464 | 0.2577 | 0.2795 |
| resolution x0.25 | 0.9211 | 0.9285 | 0.8750 |
| resolution x0.125 | 0.6867 | 0.6282 | 0.6247 |

With the parameters we chose, these two methods did not help in almost all cases. The only increase (x0.25 + unsharp, +0.007) is too small to call an effect. Other parameters were not tried. The dataset images had already received adaptive equalization, so applying CLAHE again may be part of the reason (hypothesis, not tested).

### 4. Distortions not seen in training (mAP50)

| Condition | Baseline | Robust |
|---|---|---|
| 45-degree blur k=9 | 0.8756 | 0.9385 |
| 45-degree blur k=21 | 0.5186 | 0.6456 |
| 45-degree blur k=31 | 0.2916 | 0.3398 |
| vertical blur k=9 | 0.7947 | 0.9352 |
| vertical blur k=21 | 0.4751 | 0.8202 |
| vertical blur k=31 | 0.3903 | 0.6738 |
| Gaussian blur sigma=1 | 0.9824 | 0.9804 |
| Gaussian blur sigma=2 | 0.9289 | 0.9704 |
| Gaussian blur sigma=4 | 0.7437 | 0.9458 |
| noise sd=10 | 0.9296 | 0.9585 |
| noise sd=25 | 0.7173 | 0.8192 |
| noise sd=50 | 0.3944 | 0.4953 |

The robust model was better in almost all cases, but the gain depends on how similar the distortion is to the training one (small gain for 45-degree blur at k=31).

## Main findings

1. The baseline model is very sensitive to motion blur (mAP50 0.99 to 0.55 at k=9) and tolerates moderate resolution loss (almost no change down to x0.5, strong drop from x0.25).
2. Simple preprocessing (unsharp, CLAHE) did not recover performance in our tests.
3. Training on degraded images was much more effective than preprocessing, with a very small cost on original images (-0.006 mAP50, within what one run cannot distinguish from noise).
4. Part of this robustness transfers to other blur types and noise, but not fully.

## Limitations (what has NOT been validated)

- Dataset consists of close-up grayscale surface patches, not full aircraft photos. Results may not transfer to real inspection imagery.
- Synthetic degradations only. No real camera shake or real drone footage was tested.
- One training run per model (seed 42), no confidence intervals. Differences of about 0.01 should not be interpreted as effects.
- Test set has only 105 source photos; the rarest class (scratch) has 158 test objects.
- Leakage between visually similar photos taken in sequence cannot be fully excluded.
- Blur direction in the main experiment is horizontal only; kernel sizes are in pixels of 640x640 images that were already stretched by the dataset author.
- No defect-free images, so false-positive behavior on clean surfaces is unknown.

## Work log note

An early run of the unseen-distortion test accidentally evaluated the same model twice because a variable was overwritten. That file was discarded and the experiment was rerun correctly; only `unseen_distortions_v2.csv` is valid.

## Repository structure

- `results/`: CSV tables and figures
- `notebooks/`: code used (Kaggle)
- `research/literature_review.md`

## License and credits

Dataset: Roboflow Universe, "aircraft-skin-defects" (CC BY 4.0). Model: Ultralytics YOLOv8.

