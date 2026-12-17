# Crowd3D: Training-Free Multi-Camera Crowd Counting and Ground-Plane Localisation

Multi-view person detection, geometric projection and uncertainty-aware fusion for the
[CityStreet](CityStreet/CityStreet_Multi-View%20Crowd%20Counting%20Dataset.pdf) dataset
(3 calibrated cameras, 2704x1520, Hong Kong street scene).

A pretrained YOLO person detector finds people in each camera. Each detection is projected onto
the common ground plane using the camera calibration, and detections of the same person seen by
different cameras are merged. The result is a set of person positions (in metres) per frame, a
head count and a ground-plane density map. **No network is trained on CityStreet**: the detector
is used as shipped, and the rest is geometry and statistics. (YOLO itself is a deep network, so
this is "training-free on CityStreet", not "non-deep-learning".)

> **Status:** research prototype. See [Limitations](#limitations) before quoting any numbers.

![Live multi-camera covariance-fused crowd density dashboard on CityStreet frame 1320](docs/live_dashboard_snapshot.png)
*Live dashboard (`live_heatmap.py --model yolo11m_citystreet_ft.pt --cached-only --show-gt`, frame `1320`, `Z0 = 1.62 m`): dense crosswalk waiting clusters (`peak 1.55 /m²`, red/orange) contrast clearly against the empty intersection centre, with white ground-truth markers aligned to the covariance-fused ground-plane hotspots (`people (fused (ema)): 110` vs `ground truth: 103`, `busiest 10%: 0.59 /m²`, Fruin LOS `C`).*

---

## Pipeline

```
 3 camera images
      |
      v
 1. Detection         YOLO11x (training-free) or fine-tuned YOLO11m (300 non-test frames),
      |               full frame + overlapping tiles, box merging, ROI/size/aspect filters
      |
      v
 2. Ground projection box top-centre (head) backprojected to plane Z = Z0 (default 1.62 m,
      |               Indian adult mean head height) using calibrated Tsai-style cameras
      v
 3. Uncertainty       pixel noise -> 2x2 ground-plane covariance via the backprojection Jacobian,
      |               plus a calibration-error floor (sigma_cal = 0.20 m)
      v
 4. Cross-view fusion Mahalanobis (chi-squared) gated, one-to-one association across cameras,
      |               precision-weighted merging of matched detections (at low pre-fusion threshold)
      v
 5. Cluster filtering Fusion-first acceptance + optional causal temporal count smoothing
      |               (EMA alpha=0.70 or 3-frame median; zero future lookahead, no camera refitting)
      v
 6. Outputs           person positions, head count, Gaussian ground-plane density map & 2 m zones
```

Alternative fusion modes are also implemented for ablation: a plain Euclidean-radius merge
(`fuse_views`, `fuse_views_global`) and multi-ray triangulation with a height search
(`fuse_pixels`).

---

## Repository layout

| Path | Purpose |
|---|---|
| `crowd3d/crowd3d_all.py` | Core library: configs, camera model and calibration, YOLO detector (full + tiled), ground projection, Euclidean and triangulation fusion, density maps, matching, dataset loader, `eval` CLI |
| `geometry_cov.py` | Covariance propagation, Mahalanobis-gated fusion, and fusion-first cluster acceptance (`ground_covariance`, `fuse_views_covariance`, `filter_fused_clusters`) |
| `evaluate_yolo.py` | Main evaluation harness: image-space and ground-plane metrics, oracle and calibration diagnostics, counting experiments (`--count-exp`), leakage-aware block-split and official 300/200 split experiments (`--count-robust --standard-split`) |
| `run_images.py` | Run detection and the ground-plane map on still images |
| `compare.py`, `confidvsyolo.py` | Method comparison scripts (raw YOLO vs adaptive confidence vs fused; includes a CSRNet baseline) |
| `live_heatmap.py` | Live multi-camera heat-map viewer using covariance point-fusion (`--fusion cov`, no `/3` dilution) at `Z0 = 1.62 m` with causal EMA count smoothing (`--count-smooth ema`) |
| `render_dashboard_video.py` | Multi-panel dashboard (3 views + bird's-eye density + 2 m zones with fractional obstacle-area sub-cells) as PNG/GIF |
| `scratch/eval_fusion_first.py` | Zero-leakage 300/200 evaluation of Fusion-First cluster acceptance (Rule-A & logistic classifier; supports `--model`) |
| `scratch/eval_ray_triangulation.py` | Projection-plane height ablation (`1.55-1.70 m`) and 3D ray-based MAP `(x, y, z)` triangulation with Indian adult height prior |
| `scratch/eval_soft_count_and_smoothing.py` | Zero-leakage evaluation of camera-agnostic Platt soft counting and causal temporal smoothing (EMA / median) |
| `scratch/run_ablations.py` | Ablations A1-A5 (gate, calibration floor, merge formula, camera subsets, head height) |
| `scratch/compute_density_mae.py`, `scratch/sweep_zones.py` | Density and zone-level error metrics |
| `scratch/detect_obstacles.py` | Static-obstacle detection used by the dashboard |
| `colab_yolo11x_cache.ipynb` | Colab GPU notebook to cache frozen `yolo11x` detections for all 500 frames as one `.zip` |
| `colab_finetune_yolo.ipynb` | Colab GPU notebook to fine-tune YOLO strictly on the 300 non-test frames (`636..1234`) and cache all 500 frames |
| `CityStreet/` | Dataset documentation, corrected labels, projection code (images and some labels are not included) |
| `eval_cache/` | Cached detections (`.npz`, auto-extracted from Colab `.zip` bundles) so threshold and fusion experiments do not re-run YOLO |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `requirements.txt` in this repo is UTF-16 encoded. If `pip` rejects it, re-save it as UTF-8:
> `iconv -f UTF-16 -t UTF-8 requirements.txt > requirements_utf8.txt`

Main dependencies: `ultralytics` (YOLO), `torch`, `opencv-python`, `numpy`, `scipy`,
`h5py`, `matplotlib`.

### Data

The dataset is not redistributed here. Obtain CityStreet from its authors (Zhang & Chan, City
University of Hong Kong) and arrange it as:

```
CityStreet/
  CityStreet_correctedlabels/
    via_region_data_view{1,2,3}.json     # per-view point labels
    Street_groundplane_pmap.h5           # corrected ground-plane labels [frame, id, cx, cy, height]
  CityStreet_zip/CityStreet/CityStreet/
    image_frames/camera{1,3,4}/frame_XXXX.jpg
    ROI_maps/ROIs/camera_view/mask{1,2,3}_ic.npz
```

Views map to cameras as `view1 -> camera1`, `view2 -> camera3`, `view3 -> camera4`.
YOLO weights (default `yolo11x.pt`) are downloaded by `ultralytics` on first use.

---

## Usage

**Quick benchmark** (confidence sweep + ground-plane metrics on chosen frames):

```bash
python crowd3d/crowd3d_all.py eval --data-root CityStreet --frames 1236,1300,1400 --device 0
```

**Full evaluation harness:**

```bash
python evaluate_yolo.py --n-tune 6 --n-test 12 --device 0       # tuned on train range, reported on test range
python evaluate_yolo.py --compare                                # full-frame vs tiled inference
python evaluate_yolo.py --count-exp                              # counting-accuracy experiments
python evaluate_yolo.py --count-robust --seed 0                  # block-split, leakage-aware experiments
python evaluate_yolo.py --count-robust --standard-split --boot 300  # official 300/200 split (200 train / 100 val / 200 test)
python evaluate_yolo.py --oracle --reproj --epipolar             # calibration/geometry diagnostics
```

**Fusion-first, height-plane / 3D ray triangulation, and temporal smoothing:**

```bash
python scratch/eval_fusion_first.py --model yolo11m_citystreet_ft.pt
python scratch/eval_ray_triangulation.py --model yolo11m_citystreet_ft.pt
python scratch/eval_soft_count_and_smoothing.py --model yolo11m_citystreet_ft.pt
python scratch/run_ablations.py
python scratch/compute_density_mae.py
```

> The `scratch/` scripts and `render_dashboard_video.py` currently contain a hard-coded
> `sys.path.insert(0, r"d:\CrowdDensity")` and Windows data paths. Change these to your local
> project root before running.

**Still images / visualisation:**

```bash
python run_images.py
python live_heatmap.py --model yolo11m_citystreet_ft.pt --cached-only
python render_dashboard_video.py
```

---

## Evaluation protocol

- **Official split** (from the dataset documentation): train = frames 0636-1234 (300 images),
  test = frames 1236-1634 (200 images).
- **Ground truth:** ground-plane positions (metres) and per-person heights.
- **Matching:** Hungarian assignment between predictions and ground truth, success radius 1.0 m.
- **Reported metrics:** count MAE / NAE ($\frac{1}{N}\sum |\hat{y}_i - y_i|/y_i$) / RMSE / bias, precision / recall / F1, median localisation
  error, density-map error (global, per-zone, per-pixel).
- **Splits in the experiments:** `--count-robust` assigns whole contiguous time blocks to
  train / val / test with guard frames dropped around boundaries, and bootstraps over frames.
  Thresholds and fusion parameters should be selected on train/val only.

### Results

Evaluated on the **official CityStreet 300/200 split** via
`python evaluate_yolo.py --count-robust --standard-split --boot 300` and
`python scratch/eval_fusion_first.py`
(`200` train frames `0636-1034`, `100` val frames `1036-1234`, `200` held-out test frames `1236-1634`;
all thresholds and the ground-plane crop selected strictly on non-test frames,
`sigma_cal = 0.20 m`, `chi2_gate = 5.991`, `match_radius = 1.0 m`, outputs in `eval_outputs/count_robust_standard/`):

| Setting | Frames | MAE | NAE | RMSE | Bias | Precision | Recall | F1 | Median loc. error (m) |
|---|---|---|---|---|---|---|---|---|---|
| **Fusion-First Covariance** (`pre = 0.10`, keep $\ge 2$-view, `v1 >= 0.15`, drop `v2/v3` singletons) | 200 (1236-1634) | **8.05** | **0.103** | **9.82** | +1.45 | **0.718** | 0.730 | **0.724** | 0.294 |
| Covariance fusion (`chi2` gate, pre-filter `0.30/0.80/0.80`) | 200 (1236-1634) | 9.54 | 0.120 | 11.34 | **+0.31** | 0.687 | 0.690 | 0.688 | 0.250 |
| Euclidean fusion (`r = 1.0 m`, pre-filter `0.40/0.80/0.80`) | 200 (1236-1634) | 11.37 | 0.130 | 14.28 | -6.35 | 0.687 | 0.636 | 0.661 | **0.246** |
| Single camera (best: `view1`, `0.05/off/off`) | 200 (1236-1634) | 14.46 | 0.199 | 16.98 | +12.96 | 0.676 | **0.779** | **0.724** | 0.256 |

*(95% bootstrap CIs on test MAE: Fusion-First Covariance `[7.25, 8.83]`, Covariance pre-filter `[8.74, 10.44]`, Euclidean `[10.26, 12.64]`, Single `view1` `[13.26, 15.74]`. Fusion-First Covariance improves all three splits simultaneously over the pre-filtered covariance baseline: Train MAE `8.09 -> 7.68` (NAE `0.095 -> 0.088`), Val MAE `16.42 -> 11.96` (NAE `0.165 -> 0.122`), Test MAE `9.54 -> 8.05` (`-15.6%`) and Test NAE `0.120 -> 0.103` (`10.3%`), while lifting Test Precision `0.687 -> 0.718`, Recall `0.690 -> 0.730`, and F1 `0.688 -> 0.724`.)*

#### Fine-tuned `yolo11m_citystreet_ft` (zero-leakage 300-frame fine-tuning, no camera refitting)

Fine-tuned strictly on the 300 non-test frames (`0636-1034` train, `1036-1234` val; **zero test frames `1236-1634`**) via `colab_finetune_yolo.ipynb`, evaluated on the same 200 held-out test frames with no dataset-specific camera refitting:

| Setting (`yolo11m_citystreet_ft`) | Protocol | Frames | MAE | NAE | RMSE | Bias | Precision | Recall | F1 | Median loc. error (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Flat projection `Z0 = 1.65 m`** (Indian/Asian height range) | Per-frame | 200 (1236-1634) | 8.16 | 0.097 | 10.56 | -1.39 | **0.764** | **0.752** | **0.758** | **0.217** |
| Flat projection `Z0 = 1.59 m` (Indian mixed-gender mean) | Per-frame | 200 (1236-1634) | 8.16 | 0.097 | 10.58 | -1.48 | 0.761 | 0.748 | 0.755 | 0.236 |
| Baseline `Z0 = 1.70 m` | Per-frame | 200 (1236-1634) | 8.15 | 0.097 | 10.53 | -1.34 | 0.753 | 0.741 | 0.747 | 0.265 |
| Euclidean fusion (`B all3 per-camera thr`, `r = 1.0 m`) | Per-frame | 200 (1236-1634) | 8.68 | 0.103 | 10.93 | +1.98 | 0.720 | 0.737 | 0.728 | - |
| **`Z0 = 1.62 m` + Causal EMA (`alpha = 0.70`, val-selected)** | Video stream | 200 (1236-1634) | **7.51** | **0.089** | **9.70** | -1.34 | 0.761\* | 0.748\* | 0.755\* | 0.236\* |
| `Z0 = 1.62 m` + Causal Median (`W = 3`) | Video stream | 200 (1236-1634) | **7.19** | **0.086** | **9.40** | **-1.15** | 0.761\* | 0.748\* | 0.755\* | 0.236\* |

*\*Per-frame localisation metrics (`Precision / Recall / F1 / Median loc. error`) are from the underlying per-frame detections at `Z0 = 1.59-1.62 m`; causal temporal smoothing operates strictly on the scalar count stream with zero future lookahead (`Causal EMA alpha = 0.70` is the strictly `val`-selected video-stream smoother, improving all three splits: Train `10.98 -> 10.69`, Val `12.49 -> 12.44`, Test `8.18 -> 7.51`; `Causal Median W = 3` reaches `7.19` `[6.45, 7.91]` on Test).*

---

## Limitations

- **Legacy ablation subsamples.** While the main results above use the full 500-frame official
  300/200 split (`--standard-split` and `scratch/eval_fusion_first.py`), the older `scratch/run_ablations.py`
  script defaults to a smaller 24 / 12 / 16 sampled subset.
- **Fixed head height & shared calibration floor.** Default projection uses `Z0 = 1.62 m` (Indian adult
  mean head height, which reduced median localisation error from `0.265 m` to `0.217-0.236 m` and raised
  Test F1 to `0.755-0.758` vs `1.70 m`), and all three cameras share `sigma_cal = 0.20 m` despite View 1
  having tighter calibration accuracy than Views 2 and 3. Camera extrinsics are intentionally **not**
  refitted to CityStreet GT so the pipeline remains generalisable rather than dataset-tuned.
- **Occlusion undercounting.** People seen by too few cameras or hidden in dense groups are
  missed (e.g., dense `val` frames `1036-1234` still show `-11.3` under-counting bias); no explicit
  occlusion correction is applied.
- **Evaluation region.** `gt_region()` derives the scored area from ground-truth extents; use
  the non-test variant in `--count-robust` for reported results.
- **Generic detector.** Frozen COCO `yolo11x` is not adapted to far, small, partly occluded pedestrians
  (secondary camera recall is `31.4%` on `view2` and `24.6%` on `view3`).
- **Single dataset.** Only CityStreet is supported out of the box.

## Roadmap

1. Fine-tune a head-box detector (or `yolo11x`) strictly on the 300 non-test frames for higher dense-crowd recall.
2. Evaluate on a second calibrated multi-view dataset (e.g., Wildtrack or MultiviewX) and real Indian venue CCTV streams.

## Acknowledgements and citation

Dataset and protocol: Q. Zhang and A. B. Chan, *Wide-Area Crowd Counting via Ground-Plane
Density Maps and Multi-View Fusion CNNs*, CVPR 2019. Calibration follows the Caltech camera
calibration toolbox conventions used by the dataset. Detection uses
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).

This repository is unrelated to the CVPR 2023 *Crowd3D* (Wen et al.), which reconstructs SMPL
bodies from a single image; consider renaming the project to avoid confusion.
