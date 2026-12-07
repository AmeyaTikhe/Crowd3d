"""
Compute Crowd Density MAE for Ground Truth vs. Predicted (YOLO + Covariance Fusion)

Calculates:
1. Global Density Error (people / m^2 across the entire monitored plaza)
2. Spatial Patch / Zone Density Error (e.g. 5m x 5m and 2m x 2m transit monitoring blocks)
3. Continuous Gaussian Density Map MAE (people / m^2 across the ground plane)
"""
import sys, os
sys.path.insert(0, r"d:\CrowdDensity")

import numpy as np
from crowd3d.crowd3d_all import CityStreetData, GroundGrid, ground_density, YoloConfig
from evaluate_yolo import detect_all, gt_region, YOLO, SWEEP_MIN
import geometry_cov as gc

ds = CityStreetData("CityStreet")
grid = GroundGrid()
reg = gt_region(ds)
cfg_y = YoloConfig(**{**YOLO, "conf": SWEEP_MIN})

test_frames = [760, 774, 786, 800, 1362, 1376, 1388, 1402, 1416, 1430, 1442, 1456, 1470, 1484, 1496, 1510]
val_frames  = [636, 648, 658, 670, 682, 694, 704, 1164, 1176, 1188, 1198, 1210]
eval_frames = test_frames  # test split

dets, _ = detect_all(ds, cfg_y, eval_frames, True)
names = list(ds.cameras.keys())

# Build cov cache
cc = {}
for fid in eval_frames:
    for v, cam in ds.cameras.items():
        b, s = dets[(fid, v)]
        xy, Sigma, valid = gc.ground_covariance(cam, b, Z0=1.70, sigma_cal=0.20)
        cc[(fid, v)] = (xy, Sigma, s, valid)

def in_region(xy, r):
    if r is None or len(xy) == 0:
        return np.ones(len(xy), bool)
    x0, x1, y0, y1 = r
    return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)

# Active scene area
x0, x1, y0, y1 = reg
area_total_m2 = (x1 - x0) * (y1 - y0)

thr_best = {"view1": 0.40, "view2": 0.70, "view3": 0.80}

count_errors = []
global_density_errors = []
pixel_density_errors_all = []
pixel_density_errors_active = []

# 5m x 5m zone analysis
zone_size = 5.0  # metres
x_bins = np.arange(x0, x1 + zone_size, zone_size)
y_bins = np.arange(y0, y1 + zone_size, zone_size)
zone_count_errors = []
zone_density_errors = []

for fid in eval_frames:
    # 1. Predictions
    per = {}
    for v in names:
        if v not in thr_best:
            continue
        xy, Sigma, s, valid = cc[(fid, v)]
        sel = (s >= thr_best[v]) & valid
        per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
    
    fused, nv, _ = gc.fuse_views_covariance(per)
    keep = in_region(fused, reg)
    pred_xy = fused[keep]

    # 2. Ground Truth
    gt = ds.gt_points(fid)
    gt_xy = gt[:, :2]

    # A. Global Headcount Error
    n_gt = len(gt_xy)
    n_pred = len(pred_xy)
    cnt_err = abs(n_pred - n_gt)
    count_errors.append(cnt_err)
    
    # B. Global Density Error (people / m^2)
    dens_err_global = cnt_err / area_total_m2
    global_density_errors.append(dens_err_global)

    # C. Continuous Density Map Error
    D_gt = ground_density(gt_xy, grid, sigma_m=0.8)
    D_pred = ground_density(pred_xy, grid, sigma_m=0.8)
    
    diff = np.abs(D_pred - D_gt)
    pixel_density_errors_all.append(np.mean(diff))

    active_mask = (D_gt > 0.01) | (D_pred > 0.01)
    if active_mask.any():
        pixel_density_errors_active.append(np.mean(diff[active_mask]))

    # D. 5m x 5m Zone Binning
    H_gt, _, _ = np.histogram2d(gt_xy[:, 0], gt_xy[:, 1], bins=[x_bins, y_bins])
    H_pred, _, _ = np.histogram2d(pred_xy[:, 0], pred_xy[:, 1], bins=[x_bins, y_bins])
    
    zone_cnt_diff = np.abs(H_pred - H_gt)
    zone_dens_diff = zone_cnt_diff / (zone_size ** 2)
    
    zone_count_errors.append(np.mean(zone_cnt_diff))
    zone_density_errors.append(np.mean(zone_dens_diff))

print("=" * 70)
print(f"CROWD DENSITY MAE ON HELD-OUT TEST (16 frames)")
print("=" * 70)
print(f"Scene Monitored Area: {area_total_m2:.1f} m^2")
print(f"Mean GT Headcount: {np.mean([len(ds.gt_points(f)) for f in eval_frames]):.1f} people")
print(f"Mean GT Global Density: {np.mean([len(ds.gt_points(f)) for f in eval_frames]) / area_total_m2:.4f} people/m^2\n")

print(f"1. Raw Headcount MAE:                  {np.mean(count_errors):.2f} people")
print(f"2. Global Density MAE:                 {np.mean(global_density_errors):.5f} people/m^2  ({np.mean(global_density_errors)*1000:.2f} people / 1000 m^2)")
print(f"3. Continuous Density Map MAE (all px): {np.mean(pixel_density_errors_all):.5f} people/m^2")
print(f"4. Active Crowd Area Density Map MAE:   {np.mean(pixel_density_errors_active):.4f} people/m^2")
print(f"5. Local 5m x 5m Zone Density MAE:      {np.mean(zone_density_errors):.4f} people/m^2  (or {np.mean(zone_count_errors):.2f} people error per 25 m^2 zone)")
