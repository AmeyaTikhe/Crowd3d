"""
Comprehensive Ablation Study for Covariance-Weighted Crowd Fusion (Phase 5A)

Ablations:
  A1: Association Gating Criterion (Chi-squared quantiles vs. Euclidean distance gates)
  A2: Extrinsic Calibration Error Floor (sigma_cal in [0.0, 0.5] m)
  A3: Merging Formula (Precision-weighted Bayes vs. Arithmetic Midpoint)
  A4: Camera Configuration Breakdown (Single vs. Pair vs. Triplet)
  A5: Sensitivity to Assumed Head Height (Z0 in [1.55, 1.70, 1.85] m)

Evaluated strictly on dev splits: Train (24 frames) and Val (12 frames).
Test set remains frozen until final validation.
"""
import sys, os, time
sys.path.insert(0, r"d:\CrowdDensity")

import numpy as np
import csv
from crowd3d.crowd3d_all import CityStreetData, YoloConfig, fuse_views_global
from evaluate_yolo import detect_all, gt_region, match_gated, YOLO, SWEEP_MIN
import geometry_cov as gc

# 1. Dataset & Splits
ds = CityStreetData("CityStreet")
cfg_y = YoloConfig(**{**YOLO, "conf": SWEEP_MIN})

val_frames   = [636, 648, 658, 670, 682, 694, 704, 1164, 1176, 1188, 1198, 1210]
train_frames = [860, 876, 892, 910, 926, 942, 958, 976, 992, 1008, 1024, 1040,
                1058, 1074, 1090, 1106, 1270, 1288, 1304, 1568, 1584, 1602, 1618, 1634]
all_frames = sorted(val_frames + train_frames)

print(f"Loading detections for {len(all_frames)} frames...")
dets, _ = detect_all(ds, cfg_y, all_frames, True)
reg = gt_region(ds)
names = list(ds.cameras.keys())

def in_region(xy, r):
    if r is None or len(xy) == 0:
        return np.ones(len(xy), bool)
    x0, x1, y0, y1 = r
    return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)

# Default per-camera thresholds for COV all3
thr_cov_best = {"view1": 0.40, "view2": 0.70, "view3": 0.80}
# Default per-camera thresholds for Euclidean all3 (B all3)
thr_euc_best = {"view1": 0.30, "view2": 0.80, "view3": 0.80}

def build_cov_cache(frames, Z0=1.70, sigma_cal=0.20):
    cc = {}
    for fid in frames:
        for v, cam in ds.cameras.items():
            b, s = dets[(fid, v)]
            xy, Sigma, valid = gc.ground_covariance(cam, b, Z0=Z0, sigma_cal=sigma_cal)
            cc[(fid, v)] = (xy, Sigma, s, valid)
    return cc

def build_euc_cache(frames, Z0=1.70):
    ec = {}
    for fid in frames:
        for v, cam in ds.cameras.items():
            b, s = dets[(fid, v)]
            uv = np.column_stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 1]])
            pts, valid = cam.backproject_ground(uv, plane_z_m=Z0)
            ec[(fid, v)] = (pts[:, :2], s, valid)
    return ec

def eval_points(pred_pts, fid):
    gt = ds.gt_points(fid)
    if not len(gt):
        return len(gt), len(pred_pts), 0, len(pred_pts), 0
    mg, _, _ = match_gated(pred_pts, gt[:, :2], 1.0)
    tp = len(mg)
    fp = len(pred_pts) - tp
    fn = len(gt) - tp
    return len(gt), len(pred_pts), tp, fp, fn

def calc_metrics(rows):
    if not rows:
        return {"mae": np.nan, "rmse": np.nan, "bias": np.nan, "p": np.nan, "r": np.nan, "f1": np.nan}
    a = np.array(rows, float)
    gt_cnt, pred_cnt = a[:, 0], a[:, 1]
    err = pred_cnt - gt_cnt
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    bias = float(err.mean())
    tp = a[:, 2].sum()
    fp = a[:, 3].sum()
    fn = a[:, 4].sum()
    p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "bias": bias, "p": p, "r": r, "f1": f1}

def evaluate_cov(cc, frames, thr_dict, chi2_gate=gc.CHI2_95, merge_method="precision", min_views=1):
    rows = []
    merges_list = []
    for fid in frames:
        per = {}
        for v in names:
            if v not in thr_dict or thr_dict[v] is None:
                continue
            xy, Sigma, s, valid = cc[(fid, v)]
            sel = (s >= thr_dict[v]) & valid
            per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
        if not per:
            fused, nv = np.zeros((0, 2)), np.zeros(0, int)
        else:
            fused, nv, _ = gc.fuse_views_covariance(per, chi2_gate=chi2_gate, merge_method=merge_method)
            keep = in_region(fused, reg)
            fused, nv = fused[keep], nv[keep]
        pred = fused[nv >= min_views]
        rows.append(eval_points(pred, fid))
        merges_list.append(int((nv >= 2).sum()))
    m = calc_metrics(rows)
    m["avg_merges"] = float(np.mean(merges_list))
    return m

def evaluate_euc(ec, frames, thr_dict, radius=1.0, min_views=1):
    rows = []
    merges_list = []
    for fid in frames:
        per = {}
        for v in names:
            if v not in thr_dict or thr_dict[v] is None:
                continue
            pts, s, valid = ec[(fid, v)]
            sel = (s >= thr_dict[v]) & valid
            per[v] = (pts[sel], s[sel], np.ones(sel.sum(), bool))
        if not per:
            fused, nv, _ = np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
        else:
            fused, nv, _ = fuse_views_global(per, radius=radius)
            keep = in_region(fused, reg)
            fused, nv = fused[keep], nv[keep]
        pred = fused[nv >= min_views]
        rows.append(eval_points(pred, fid))
        merges_list.append(int((nv >= 2).sum()))
    m = calc_metrics(rows)
    m["avg_merges"] = float(np.mean(merges_list))
    return m

results_all = []

# =========================================================================
# ABLATION 1: Chi-Squared Gate Threshold vs. Euclidean Radius
# =========================================================================
print("\n" + "=" * 70)
print("A1: Association Gate Sensitivity (Chi-Square vs Euclidean Radius)")
print("=" * 70)

base_cov_cc = build_cov_cache(all_frames, Z0=1.70, sigma_cal=0.20)
base_euc_ec = build_euc_cache(all_frames, Z0=1.70)

chi2_configs = [
    ("Chi2=3.22 (80%)", 3.219),
    ("Chi2=4.61 (90%)", 4.605),
    ("Chi2=5.99 (95%) [Default]", 5.991),
    ("Chi2=7.38 (97.5%)", 7.378),
    ("Chi2=9.21 (99%)", 9.210),
    ("Chi2=13.82 (99.9%)", 13.816),
    ("Chi2=20.00 (relaxed)", 20.0),
]

for label, gate in chi2_configs:
    tr = evaluate_cov(base_cov_cc, train_frames, thr_cov_best, chi2_gate=gate)
    va = evaluate_cov(base_cov_cc, val_frames, thr_cov_best, chi2_gate=gate)
    print(f"COV {label:24s} | tr_MAE: {tr['mae']:5.2f} tr_F1: {tr['f1']:.3f} | val_MAE: {va['mae']:5.2f} val_F1: {va['f1']:.3f} | val_merges: {va['avg_merges']:.1f}")
    results_all.append({
        "ablation": "A1_Gate_Sensitivity", "method": "Covariance", "param": label, "value": gate,
        "tr_mae": tr["mae"], "tr_f1": tr["f1"], "val_mae": va["mae"], "val_bias": va["bias"], "val_f1": va["f1"],
        "val_merges": va["avg_merges"]
    })

euc_radii = [0.5, 0.75, 1.0, 1.25, 1.5]
for r in euc_radii:
    tr = evaluate_euc(base_euc_ec, train_frames, thr_euc_best, radius=r)
    va = evaluate_euc(base_euc_ec, val_frames, thr_euc_best, radius=r)
    lbl = f"Euclidean r={r:.2f}m"
    print(f"EUC {lbl:24s} | tr_MAE: {tr['mae']:5.2f} tr_F1: {tr['f1']:.3f} | val_MAE: {va['mae']:5.2f} val_F1: {va['f1']:.3f} | val_merges: {va['avg_merges']:.1f}")
    results_all.append({
        "ablation": "A1_Gate_Sensitivity", "method": "Euclidean", "param": lbl, "value": r,
        "tr_mae": tr["mae"], "tr_f1": tr["f1"], "val_mae": va["mae"], "val_bias": va["bias"], "val_f1": va["f1"],
        "val_merges": va["avg_merges"]
    })

# =========================================================================
# ABLATION 2: Calibration Uncertainty Floor (sigma_cal)
# =========================================================================
print("\n" + "=" * 70)
print("A2: Extrinsic Calibration Error Floor (sigma_cal)")
print("=" * 70)

sigma_cals = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
for sc in sigma_cals:
    cc_sc = build_cov_cache(all_frames, Z0=1.70, sigma_cal=sc)
    tr = evaluate_cov(cc_sc, train_frames, thr_cov_best, chi2_gate=gc.CHI2_95)
    va = evaluate_cov(cc_sc, val_frames, thr_cov_best, chi2_gate=gc.CHI2_95)
    lbl = f"sigma_cal={sc:.2f}m"
    print(f"COV {lbl:20s} | tr_MAE: {tr['mae']:5.2f} tr_F1: {tr['f1']:.3f} | val_MAE: {va['mae']:5.2f} val_F1: {va['f1']:.3f} | val_merges: {va['avg_merges']:.1f}")
    results_all.append({
        "ablation": "A2_Sigma_Cal_Floor", "method": "Covariance", "param": lbl, "value": sc,
        "tr_mae": tr["mae"], "tr_f1": tr["f1"], "val_mae": va["mae"], "val_bias": va["bias"], "val_f1": va["f1"],
        "val_merges": va["avg_merges"]
    })

# =========================================================================
# ABLATION 3: Fusion / Merging Formulation (Precision vs. Arithmetic)
# =========================================================================
print("\n" + "=" * 70)
print("A3: Merging Formula (Precision-Weighted Bayes vs. Arithmetic Midpoint)")
print("=" * 70)

for method in ["precision", "arithmetic"]:
    tr = evaluate_cov(base_cov_cc, train_frames, thr_cov_best, chi2_gate=gc.CHI2_95, merge_method=method)
    va = evaluate_cov(base_cov_cc, val_frames, thr_cov_best, chi2_gate=gc.CHI2_95, merge_method=method)
    lbl = f"Merge: {method}"
    print(f"COV {lbl:25s} | tr_MAE: {tr['mae']:5.2f} tr_F1: {tr['f1']:.3f} | val_MAE: {va['mae']:5.2f} val_F1: {va['f1']:.3f} | val_merges: {va['avg_merges']:.1f}")
    results_all.append({
        "ablation": "A3_Merge_Formula", "method": "Covariance", "param": lbl, "value": method,
        "tr_mae": tr["mae"], "tr_f1": tr["f1"], "val_mae": va["mae"], "val_bias": va["bias"], "val_f1": va["f1"],
        "val_merges": va["avg_merges"]
    })

# =========================================================================
# ABLATION 4: Camera Subset Synergy (Single vs Pairs vs Triplet)
# =========================================================================
print("\n" + "=" * 70)
print("A4: Camera Configuration Breakdown")
print("=" * 70)

camera_configs = [
    ("View1 alone", {"view1": 0.30}),
    ("View2 alone", {"view2": 0.50}),
    ("View3 alone", {"view3": 0.50}),
    ("Pair: View1 + View2", {"view1": 0.40, "view2": 0.50}),
    ("Pair: View1 + View3", {"view1": 0.40, "view3": 0.60}),
    ("Pair: View2 + View3", {"view2": 0.50, "view3": 0.60}),
    ("All3: View1+View2+View3", {"view1": 0.40, "view2": 0.70, "view3": 0.80}),
]

for label, sub_thr in camera_configs:
    tr_cov = evaluate_cov(base_cov_cc, train_frames, sub_thr, chi2_gate=gc.CHI2_95)
    va_cov = evaluate_cov(base_cov_cc, val_frames, sub_thr, chi2_gate=gc.CHI2_95)
    tr_euc = evaluate_euc(base_euc_ec, train_frames, sub_thr, radius=1.0)
    va_euc = evaluate_euc(base_euc_ec, val_frames, sub_thr, radius=1.0)
    print(f"Subset {label:24s} | COV val_MAE: {va_cov['mae']:5.2f} (F1: {va_cov['f1']:.3f}) | EUC val_MAE: {va_euc['mae']:5.2f} (F1: {va_euc['f1']:.3f})")
    results_all.append({
        "ablation": "A4_Camera_Subsets", "method": "Covariance", "param": label, "value": str(sub_thr),
        "tr_mae": tr_cov["mae"], "tr_f1": tr_cov["f1"], "val_mae": va_cov["mae"], "val_bias": va_cov["bias"], "val_f1": va_cov["f1"],
        "val_merges": va_cov["avg_merges"]
    })
    results_all.append({
        "ablation": "A4_Camera_Subsets", "method": "Euclidean", "param": label, "value": str(sub_thr),
        "tr_mae": tr_euc["mae"], "tr_f1": tr_euc["f1"], "val_mae": va_euc["mae"], "val_bias": va_euc["bias"], "val_f1": va_euc["f1"],
        "val_merges": va_euc["avg_merges"]
    })

# =========================================================================
# ABLATION 5: Head Height Sensitivity (Z0 = 1.55, 1.70, 1.85 m)
# =========================================================================
print("\n" + "=" * 70)
print("A5: Head Height Sensitivity (Z0 in [1.55, 1.70, 1.85] m)")
print("=" * 70)

heights = [1.55, 1.70, 1.85]
for h in heights:
    cc_h = build_cov_cache(all_frames, Z0=h, sigma_cal=0.20)
    ec_h = build_euc_cache(all_frames, Z0=h)
    
    tr_cov = evaluate_cov(cc_h, train_frames, thr_cov_best)
    va_cov = evaluate_cov(cc_h, val_frames, thr_cov_best)
    
    tr_euc = evaluate_euc(ec_h, train_frames, thr_euc_best, radius=1.0)
    va_euc = evaluate_euc(ec_h, val_frames, thr_euc_best, radius=1.0)
    
    lbl = f"Z0={h:.2f}m"
    print(f"Height {lbl:12s} | COV val_MAE: {va_cov['mae']:5.2f} (F1: {va_cov['f1']:.3f}) | EUC val_MAE: {va_euc['mae']:5.2f} (F1: {va_euc['f1']:.3f})")
    results_all.append({
        "ablation": "A5_Head_Height", "method": "Covariance", "param": lbl, "value": h,
        "tr_mae": tr_cov["mae"], "tr_f1": tr_cov["f1"], "val_mae": va_cov["mae"], "val_bias": va_cov["bias"], "val_f1": va_cov["f1"],
        "val_merges": va_cov["avg_merges"]
    })
    results_all.append({
        "ablation": "A5_Head_Height", "method": "Euclidean", "param": lbl, "value": h,
        "tr_mae": tr_euc["mae"], "tr_f1": tr_euc["f1"], "val_mae": va_euc["mae"], "val_bias": va_euc["bias"], "val_f1": va_euc["f1"],
        "val_merges": va_euc["avg_merges"]
    })

# Save results
out_dir = r"d:\CrowdDensity\eval_outputs"
os.makedirs(out_dir, exist_ok=True)
csv_path = os.path.join(out_dir, "covariance_ablations.csv")
if results_all:
    keys = list(results_all[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results_all)
print(f"\nAll ablations finished! Saved to {csv_path}")
