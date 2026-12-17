# Crowd3D: Multi-Camera Crowd Counting, Ground-Plane Localisation & Live Density Dashboard

Multi-view person detection, geometric ground-plane projection, uncertainty-aware covariance fusion,
and a real-time crowd-density dashboard evaluated on the
[CityStreet](CityStreet/CityStreet_Multi-View%20Crowd%20Counting%20Dataset.pdf) benchmark
(3 calibrated cameras, 2704x1520, used strictly as a simulation benchmark without dataset-specific camera refitting).

A YOLO person detector (either pretrained `yolo11x` or `yolo11m_citystreet_ft`, fine-tuned strictly on the
300 non-test frames) detects pedestrians in each camera view. Detections are backprojected onto a shared
ground plane (`Z0 = 1.62 m`, aligned to Indian adult mean head height) with propagated pixel-to-ground
covariance ellipses, fused across views via Mahalanobis-gated precision-weighted merging, and rendered
as per-frame 3D positions, crowd counts (with optional causal temporal smoothing), and bird's-eye density maps.

![Live multi-camera covariance-fused crowd density dashboard on CityStreet frame 1320](docs/live_dashboard_snapshot.png)
*Live dashboard (`live_heatmap.py --model yolo11m_citystreet_ft.pt --cached-only --show-gt`, frame `1320`, `Z0 = 1.62 m`): dense crosswalk waiting clusters (`peak 1.55 /m²`, red/orange) contrast clearly against the empty intersection centre. White ground-truth markers align inside the covariance-fused hotspots (`people (fused (ema)): 110` vs `ground truth: 103`, `busiest 10%: 0.59 /m²`, Fruin LOS `C`), and calibrated camera markers (`view1`, `view2`, `view3`) show approximate positions and viewing cones.*

---

## Pipeline

```
 3 calibrated camera views
      |
      v
 1. Detection          YOLO11m fine-tuned (300 non-test frames) or pretrained YOLO11x;
      |                full frame + overlapping tiles, box merging, ROI/size/aspect filters
      v
 2. Ground projection  box top-centre (head) backprojected to Z = Z0 (default 1.62 m,
      |                Indian adult mean head height) using calibrated Tsai camera models
      v
 3. Uncertainty        pixel noise -> 2x2 ground-plane covariance via the backprojection Jacobian,
      |                plus a calibration-error floor (sigma_cal = 0.20 m)
      v
 4. Cross-view fusion  Mahalanobis (chi-squared) gated one-to-one association across cameras
      |                with precision-weighted position merging (fuse_views_covariance)
      v
 5. Cluster filtering  Fusion-first acceptance (keep >=2-view clusters + confident view1 singletons,
      |                drop unconfirmed view2/view3 singletons) + optional causal EMA count smoothing
      v
 6. Outputs            3D ground positions, crowd count, Gaussian density heatmap, camera FOV overlay & Fruin LOS
```

---

## Repository layout

| Path | Purpose |
|---|---|
| `crowd3d/crowd3d_all.py` | Core library: camera model & Tsai distortion, YOLO detector (full + tiled), ground projection (`head_h = 1.62 m`), fusion, density maps, matching, and dataset loader |
| `geometry_cov.py` | Jacobian covariance propagation, Mahalanobis-gated fusion, and fusion-first cluster acceptance (`ground_covariance`, `fuse_views_covariance`, `filter_fused_clusters`) |
| `evaluate_yolo.py` | Main zero-leakage evaluation harness (`--count-robust --standard-split --boot 300`) |
| `live_heatmap.py` | Real-time multi-camera density dashboard with covariance point-fusion (`--fusion cov`), calibrated camera FOV markers, Fruin LOS scale, and causal temporal count smoothing (`--count-smooth ema`) |
| `render_dashboard_video.py` | Offline multi-panel dashboard renderer (3 views + bird's-eye density + 2 m obstacle-aware zones) |
| `run_images.py` | Run detection and ground-plane density mapping on still images |
| `scratch/eval_fusion_first.py` | Official 300/200 split evaluation of Fusion-First cluster acceptance (`--model`) |
| `scratch/eval_ray_triangulation.py` | Projection-plane height ablation (`1.55-1.70 m`) and 3D ray-based MAP `(x, y, z)` triangulation |
| `scratch/eval_soft_count_and_smoothing.py` | Zero-leakage evaluation of causal temporal count smoothing (EMA / median) and Platt soft counting |
| `colab_finetune_yolo.ipynb` | Colab GPU notebook to fine-tune YOLO strictly on the 300 non-test frames (`636..1234`) and cache all 500 frames |
| `colab_yolo11x_cache.ipynb` | Colab GPU notebook to cache pretrained `yolo11x` detections for all 500 frames |
| `docs/live_dashboard_snapshot.png` | Verified live dashboard snapshot embedded above |
| `eval_cache/` | Cached `.npz` detections (auto-extracted from Colab `.zip` bundles) |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> If `pip` rejects UTF-16 encoding on `requirements.txt`, re-save it as UTF-8 first.

Main dependencies: `ultralytics`, `torch`, `opencv-python`, `numpy`, `scipy`, `h5py`, `matplotlib`.

### Data

CityStreet is not redistributed here. Arrange the dataset as:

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

---

## Usage

**Live multi-camera density dashboard:**

```bash
python live_heatmap.py --model yolo11m_citystreet_ft.pt --cached-only --show-gt
```

Useful dashboard flags: `--count-smooth {ema,median,none}`, `--smooth 0` (disable heatmap fade), `--save eval_outputs/live.mp4`.
Controls: `space` pause/resume, `m` toggle absolute/relative scale, `s` save snapshot, `q` quit.

**Zero-leakage official 300/200 split evaluation:**

```bash
python evaluate_yolo.py --model yolo11m_citystreet_ft.pt --count-robust --standard-split --boot 300
python scratch/eval_fusion_first.py --model yolo11m_citystreet_ft.pt
python scratch/eval_ray_triangulation.py --model yolo11m_citystreet_ft.pt
python scratch/eval_soft_count_and_smoothing.py --model yolo11m_citystreet_ft.pt
```

**Still images & offline dashboard video:**

```bash
python run_images.py
python render_dashboard_video.py
```

---

## Evaluation protocol & results

- **Official 300/200 split (strict zero test leakage):** `200` train frames (`0636-1034`), `100` val frames (`1036-1234`), and `200` held-out test frames (`1236-1634`). All model fine-tuning, thresholds, smoothing hyperparameters, and the ground-plane crop are selected strictly on non-test frames. Camera calibrations are used as shipped (no dataset-specific camera refitting).
- **Matching & metrics:** Hungarian assignment within `1.0 m` on the ground plane; count MAE, NAE ($\frac{1}{N}\sum |\hat{y}_i - y_i|/y_i$), RMSE, bias, precision, recall, F1, and median 3D localisation error.

### Fine-tuned `yolo11m_citystreet_ft` (20M params, 300 non-test frames)

| Setting (`yolo11m_citystreet_ft`) | Protocol | Frames | MAE | NAE | RMSE | Bias | Precision | Recall | F1 | Median loc. error (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Flat projection `Z0 = 1.65 m`** (Indian/Asian height range) | Per-frame | 200 (1236-1634) | 8.16 | 0.097 | 10.56 | -1.39 | **0.764** | **0.752** | **0.758** | **0.217** |
| Flat projection `Z0 = 1.59 m` (Indian mixed-gender mean) | Per-frame | 200 (1236-1634) | 8.16 | 0.097 | 10.58 | -1.48 | 0.761 | 0.748 | 0.755 | 0.236 |
| Baseline `Z0 = 1.70 m` | Per-frame | 200 (1236-1634) | 8.15 | 0.097 | 10.53 | -1.34 | 0.753 | 0.741 | 0.747 | 0.265 |
| Euclidean fusion (`B all3 per-camera thr`, `r = 1.0 m`) | Per-frame | 200 (1236-1634) | 8.68 | 0.103 | 10.93 | +1.98 | 0.720 | 0.737 | 0.728 | - |
| **`Z0 = 1.62 m` + Causal EMA (`alpha = 0.70`, val-selected)** | Video stream | 200 (1236-1634) | **7.51** | **0.089** | **9.70** | -1.34 | 0.761\* | 0.748\* | 0.755\* | 0.236\* |
| `Z0 = 1.62 m` + Causal Median (`W = 3`) | Video stream | 200 (1236-1634) | **7.19** | **0.086** | **9.40** | **-1.15** | 0.761\* | 0.748\* | 0.755\* | 0.236\* |

*\*Per-frame localisation metrics come from the underlying per-frame detections (`Z0 = 1.59-1.62 m`). Causal temporal smoothing operates strictly on the scalar count stream with zero future lookahead (`Causal EMA alpha = 0.70` is the strictly `val`-selected video-stream smoother, improving all three splits: Train `10.98 -> 10.69`, Val `12.49 -> 12.44`, Test `8.18 -> 7.51`; `Causal Median W = 3` reaches `7.19` `[6.45, 7.91]` on Test).*

### Training-free `yolo11x` baseline (57M params, zero CityStreet fine-tuning)

| Setting (`yolo11x`, `Z0 = 1.70 m`) | Protocol | Frames | MAE | NAE | RMSE | Bias | Precision | Recall | F1 | Median loc. error (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Fusion-First Covariance** (`pre = 0.10`, `>=2`-view + `v1 >= 0.15`) | Per-frame | 200 (1236-1634) | **8.05** | **0.103** | **9.82** | +1.45 | **0.718** | 0.730 | **0.724** | 0.294 |
| Covariance fusion (`chi2` gate, `0.30/0.80/0.80`) | Per-frame | 200 (1236-1634) | 9.54 | 0.120 | 11.34 | **+0.31** | 0.687 | 0.690 | 0.688 | 0.250 |
| Euclidean fusion (`r = 1.0 m`, `0.40/0.80/0.80`) | Per-frame | 200 (1236-1634) | 11.37 | 0.130 | 14.28 | -6.35 | 0.687 | 0.636 | 0.661 | **0.246** |
| Single camera (`view1`, `0.05/off/off`) | Per-frame | 200 (1236-1634) | 14.46 | 0.199 | 16.98 | +12.96 | 0.676 | **0.779** | **0.724** | 0.256 |

---

## Current limitations

- **Secondary-camera calibration drift:** CityStreet's shipped `view2` and `view3` calibrations have larger ground-plane projection error than `view1`. Extrinsics are intentionally **not** refitted to CityStreet GT so the system remains generalisable rather than tuned to one benchmark.
- **Occlusion under-counting in very dense frames:** Heavily occluded pedestrians hidden across views are still missed in dense peaks (e.g., dense `val` frames `1036-1234` show negative bias); no explicit occlusion multiplier is applied.
- **Single benchmark dataset:** Currently tested on CityStreet; multi-venue generalisation remains next on the roadmap.

## Roadmap

1. Fine-tune a tight head-box detector (or `yolo11x`) strictly on the 300 non-test frames for higher dense-crowd recall.
2. Evaluate on a second calibrated multi-view dataset (e.g., Wildtrack or MultiviewX) and real Indian venue CCTV streams.

## Acknowledgements and citation

Dataset and protocol: Q. Zhang and A. B. Chan, *Wide-Area Crowd Counting via Ground-Plane
Density Maps and Multi-View Fusion CNNs*, CVPR 2019. Detection uses
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
