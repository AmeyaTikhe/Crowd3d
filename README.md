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

---

## Pipeline

```
 3 camera images
      |
      v
 1. Detection         YOLO11x, full frame + overlapping tiles, box merging, ROI/size/aspect filters
      |
      v
 2. Ground projection box top-centre (head) backprojected to plane Z = Z0 (default 1.70 m)
      |               using calibrated Tsai-style cameras with radial distortion
      v
 3. Uncertainty       pixel noise -> 2x2 ground-plane covariance via the backprojection Jacobian,
      |               plus a calibration-error floor (sigma_cal = 0.20 m)
      v
 4. Cross-view fusion Mahalanobis (chi-squared) gated, one-to-one association across cameras,
      |               precision-weighted merging of matched detections
      v
 5. Outputs           person positions, head count, Gaussian ground-plane density map
```

Alternative fusion modes are also implemented for ablation: a plain Euclidean-radius merge
(`fuse_views`, `fuse_views_global`) and multi-ray triangulation with a height search
(`fuse_pixels`).

---

## Repository layout

| Path | Purpose |
|---|---|
| `crowd3d/crowd3d_all.py` | Core library: configs, camera model and calibration, YOLO detector (full + tiled), ground projection, Euclidean and triangulation fusion, density maps, matching, dataset loader, `eval` CLI |
| `geometry_cov.py` | Covariance propagation and covariance-weighted fusion (`ground_covariance`, `fuse_views_covariance`) |
| `evaluate_yolo.py` | Main evaluation harness: image-space and ground-plane metrics, oracle and calibration diagnostics, counting experiments (`--count-exp`), leakage-aware block-split experiments (`--count-robust`) |
| `run_images.py` | Run detection and the ground-plane map on still images |
| `compare.py`, `confidvsyolo.py` | Method comparison scripts (raw YOLO vs adaptive confidence vs fused; includes a CSRNet baseline) |
| `live_heatmap.py` | Live multi-camera heat-map viewer |
| `render_dashboard_video.py` | Multi-panel dashboard (3 views + bird's-eye density + 2 m grid) as PNG/GIF |
| `scratch/run_ablations.py` | Ablations A1-A5 (gate, calibration floor, merge formula, camera subsets, head height) |
| `scratch/compute_density_mae.py`, `scratch/sweep_zones.py` | Density and zone-level error metrics |
| `scratch/detect_obstacles.py` | Static-obstacle detection used by the dashboard |
| `CityStreet/` | Dataset documentation, corrected labels, projection code (images and some labels are not included) |
| `eval_cache/` | Cached detections (`.npz`) so threshold and fusion experiments do not re-run YOLO |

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

**Ablations and density metrics:**

```bash
python scratch/run_ablations.py
python scratch/compute_density_mae.py
```

> The `scratch/` scripts and `render_dashboard_video.py` currently contain a hard-coded
> `sys.path.insert(0, r"d:\CrowdDensity")` and Windows data paths. Change these to your local
> project root before running.

**Still images / visualisation:**

```bash
python run_images.py
python live_heatmap.py
python render_dashboard_video.py
```

---

## Evaluation protocol

- **Official split** (from the dataset documentation): train = frames 0636-1234 (300 images),
  test = frames 1236-1634 (200 images).
- **Ground truth:** ground-plane positions (metres) and per-person heights.
- **Matching:** Hungarian assignment between predictions and ground truth, success radius 1.0 m.
- **Reported metrics:** count MAE / RMSE / bias, precision / recall / F1, median localisation
  error, density-map error (global, per-zone, per-pixel).
- **Splits in the experiments:** `--count-robust` assigns whole contiguous time blocks to
  train / val / test with guard frames dropped around boundaries, and bootstraps over frames.
  Thresholds and fusion parameters should be selected on train/val only.

### Results

Evaluated on the **official CityStreet 300/200 split** via
`python evaluate_yolo.py --count-robust --standard-split --boot 300`
(`200` train frames `0636-1034`, `100` val frames `1036-1234`, `200` held-out test frames `1236-1634`;
per-camera thresholds selected on train only, ground-plane crop derived from non-test frames only,
`sigma_cal = 0.20 m`, `chi2_gate = 5.991`, `match_radius = 1.0 m`, outputs in `eval_outputs/count_robust_standard/`):

| Setting | Frames | MAE | RMSE | Bias | Precision | Recall | F1 | Median loc. error (m) |
|---|---|---|---|---|---|---|---|---|
| Euclidean fusion (`r = 1.0 m`, `0.40/0.80/0.80`) | 200 (1236-1634) | 11.37 | 14.28 | -6.35 | 0.687 | 0.636 | 0.661 | 0.246 |
| Covariance fusion (`chi2` gate, `0.30/0.80/0.80`) | 200 (1236-1634) | 9.54 | 11.34 | +0.31 | 0.687 | 0.690 | 0.688 | 0.250 |
| Single camera (best: `view1`, `0.05/off/off`) | 200 (1236-1634) | 14.46 | 16.98 | +12.96 | 0.676 | 0.779 | 0.724 | 0.256 |

*(95% bootstrap CIs on test MAE: Covariance `[8.74, 10.44]`, Euclidean `[10.26, 12.64]`, Single `view1` `[13.26, 15.74]`. Note that `view1` was selected as the validation-recommended config by the automated F1-floor rule because `val` frames `1036-1234` had lower single-view error (`7.37` vs `16.42`), whereas on the 200 held-out test frames Covariance fusion achieves the lowest MAE, lowest RMSE, near-zero bias, and higher F1 than Euclidean fusion.)*

---

## Limitations

- **Small evaluation sets.** The bundled ablation scripts use 24 / 12 / 16 sampled frames
  (train / val / test), not the full 200-frame official test set. Per-camera confidence
  thresholds and `sigma_cal` are tuned on this small set and may be overfit.
- **Fixed head height.** Projection assumes Z0 = 1.70 m, while ground-truth heights span roughly
  1.56-1.98 m. The covariance currently models pixel noise and a calibration floor but not
  height uncertainty.
- **Occlusion undercounting.** People seen by too few cameras or hidden in dense groups are
  missed; no explicit occlusion correction is applied.
- **Evaluation region.** `gt_region()` derives the scored area from ground-truth extents; use
  the non-test variant in `--count-robust` for reported results.
- **Generic detector.** YOLO is not adapted to far, small, partly occluded pedestrians.
- **Single dataset.** Only CityStreet is supported out of the box.

## Roadmap

1. Add height uncertainty (sigma_Z) to the ground-plane covariance.
2. Fine-tune the detector on pseudo-boxes obtained by projecting labelled head/foot positions
   into each view (training range only).
3. Replace hand-tuned per-camera thresholds with a learned cluster-acceptance model.
4. Detection-probability (inverse-probability) count correction.
5. Evaluate on the full 200-frame test set and a second multi-view dataset.

## Acknowledgements and citation

Dataset and protocol: Q. Zhang and A. B. Chan, *Wide-Area Crowd Counting via Ground-Plane
Density Maps and Multi-View Fusion CNNs*, CVPR 2019. Calibration follows the Caltech camera
calibration toolbox conventions used by the dataset. Detection uses
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).

This repository is unrelated to the CVPR 2023 *Crowd3D* (Wen et al.), which reconstructs SMPL
bodies from a single image; consider renaming the project to avoid confusion.
