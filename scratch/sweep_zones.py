"""
Sweep zone sizes from 1m x 1m up to 5m x 5m for crowd density evaluation.
"""
import sys
sys.path.insert(0, r"d:\CrowdDensity")

import numpy as np
from crowd3d.crowd3d_all import CityStreetData, GroundGrid, YoloConfig
from evaluate_yolo import detect_all, gt_region, YOLO, SWEEP_MIN
import geometry_cov as gc

ds = CityStreetData("CityStreet")
reg = gt_region(ds)
cfg_y = YoloConfig(**{**YOLO, "conf": SWEEP_MIN})
test_frames = [760, 774, 786, 800, 1362, 1376, 1388, 1402, 1416, 1430, 1442, 1456, 1470, 1484, 1496, 1510]
dets, _ = detect_all(ds, cfg_y, test_frames, True)
names = list(ds.cameras.keys())

cc = {}
for fid in test_frames:
    for v, cam in ds.cameras.items():
        b, s = dets[(fid, v)]
        xy, Sigma, valid = gc.ground_covariance(cam, b, Z0=1.70, sigma_cal=0.20)
        cc[(fid, v)] = (xy, Sigma, s, valid)

x0, x1, y0, y1 = reg
def in_reg(xy):
    return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)

thr_best = {"view1": 0.40, "view2": 0.70, "view3": 0.80}
patch_sizes = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

results = {ps: {
    "cnt_err_all": [], "cnt_err_active": [], 
    "dens_err_all": [], "dens_err_active": [], 
    "max_dens_err": [], "gt_dens_active": []
} for ps in patch_sizes}

for fid in test_frames:
    per = {}
    for v in names:
        if v not in thr_best: continue
        xy, Sigma, s, valid = cc[(fid, v)]
        sel = (s >= thr_best[v]) & valid
        per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
    fused, nv, _ = gc.fuse_views_covariance(per)
    pred_xy = fused[in_reg(fused)]
    gt_xy = ds.gt_points(fid)[:, :2]

    for ps in patch_sizes:
        x_bins = np.arange(x0, x1 + ps, ps)
        y_bins = np.arange(y0, y1 + ps, ps)
        H_gt, _, _ = np.histogram2d(gt_xy[:, 0], gt_xy[:, 1], bins=[x_bins, y_bins])
        H_pred, _, _ = np.histogram2d(pred_xy[:, 0], pred_xy[:, 1], bins=[x_bins, y_bins])

        diff_cnt = np.abs(H_pred - H_gt)
        diff_dens = diff_cnt / (ps ** 2)

        active = (H_gt > 0) | (H_pred > 0)
        gt_active_dens = (H_gt / (ps ** 2))[H_gt > 0]

        results[ps]["cnt_err_all"].append(np.mean(diff_cnt))
        results[ps]["cnt_err_active"].append(np.mean(diff_cnt[active]) if active.any() else 0.0)
        results[ps]["dens_err_all"].append(np.mean(diff_dens))
        results[ps]["dens_err_active"].append(np.mean(diff_dens[active]) if active.any() else 0.0)
        results[ps]["max_dens_err"].append(np.max(diff_dens))
        results[ps]["gt_dens_active"].append(np.mean(gt_active_dens) if len(gt_active_dens) else 0.0)

print("=" * 110)
print("ZONE SIZE SWEEP ON HELD-OUT TEST (16 frames)")
print("=" * 110)
header = f"{'Zone Dimensions':<16s} | {'Area':<7s} | {'MAE (all zones)':<16s} | {'MAE (active zones)':<19s} | {'Density MAE (active)':<21s} | {'Mean GT Density'}"
print(header)
print("-" * 110)

for ps in patch_sizes:
    area = ps ** 2
    c_all = np.mean(results[ps]["cnt_err_all"])
    c_act = np.mean(results[ps]["cnt_err_active"])
    d_act = np.mean(results[ps]["dens_err_active"])
    gt_d = np.mean(results[ps]["gt_dens_active"])
    row = f"{ps:.1f}m x {ps:.1f}m{' ':5s} | {area:4.1f}m2 | {c_all:5.3f} people/zone | {c_act:5.3f} people/zone   | {d_act:6.3f} people/m2      | {gt_d:6.3f} people/m2"
    print(row)
