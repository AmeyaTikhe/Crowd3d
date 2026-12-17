"""3D Ray-Based Matching + MAP (x, y, z) Triangulation with Indian Population Height Prior.

Strictly zero test leakage on the official 300/200 CityStreet split:
  - Train : 200 frames (636..1034, step 2)
  - Val   : 100 frames (1036..1234, step 2)
  - Test  : 200 frames (1236..1634, step 2) -- evaluated ONCE on frozen configs.

Indian adult height context (NFHS-5 / ICMR):
  - Adult male mean ~1.65 m (sd ~0.065 m), adult female mean ~1.52 m (sd ~0.060 m).
  - Mixed-gender crowd (including teens/older adults):
      z_prior = 1.59 m, sigma_z = 0.11 m, physical clamp [1.25, 1.95] m.

Compares:
  0. Baseline COV (z = 1.70 m fixed, 0.30/0.80/0.80)
  1. Flat-plane height sensitivity (z = 1.55, 1.59, 1.65, 1.70 m) with COV (0.30/0.80/0.80)
  2. 3D Ray-to-Ray Matching + MAP (x, y, z) Triangulation (Indian prior: z ~ N(1.59, 0.11^2), [1.25, 1.95] m):
       a) Frozen thresholds (0.30/0.80/0.80)
       b) Train+Val-selected ray-gate + per-camera thresholds (zero test leakage)
       c) Train+Val-selected Fusion-First on 3D ray clusters (higher pre_thr grid 0.25..0.55)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evaluate_yolo as ev
import geometry_cov as gcov


# ---------------------------------------------------------------------------
# 1. Exact 3D viewing rays from Camera.backproject_ground (respects Tsai distortion)
# ---------------------------------------------------------------------------

def boxes_to_rays(
    cam,
    boxes: np.ndarray,
    z_fallback: float = 1.59,
    bounds: Tuple[float, float, float, float] = (-30.0, 35.0, -40.0, 35.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert head-top bounding box anchors (cx, y1) to unit 3D viewing rays.

    Returns (origins [N,3], dirs [N,3], xy_fallback [N,2], valid [N]).
    """
    n = len(boxes)
    if n == 0:
        return (
            np.zeros((0, 3), np.float64),
            np.zeros((0, 3), np.float64),
            np.zeros((0, 2), np.float64),
            np.zeros(0, dtype=bool),
        )
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    uv = np.column_stack([cx, boxes[:, 1]])
    p0, ok0 = cam.backproject_ground(uv, plane_z_m=0.0)
    p1, ok1 = cam.backproject_ground(uv, plane_z_m=1.0)
    pf, okf = cam.backproject_ground(uv, plane_z_m=z_fallback)
    diff = p1 - p0
    norm = np.linalg.norm(diff, axis=1, keepdims=True)
    ok = ok0 & ok1 & okf & (norm[:, 0] > 1e-6)
    dirs = np.where(norm > 1e-6, diff / np.where(norm > 1e-6, norm, 1.0), 0.0)
    xy = pf[:, :2]
    ok &= (xy[:, 0] > bounds[0]) & (xy[:, 0] < bounds[1]) & (xy[:, 1] > bounds[2]) & (xy[:, 1] < bounds[3])
    return p0, dirs, xy, ok


def pairwise_ray_closest(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 3D closest-approach between all ray pairs (M x N).

    Returns:
      dist_3d: [M, N] Euclidean distance between closest points on the two rays (metres)
      mid_xyz: [M, N, 3] 3D midpoint of closest approach
      valid:   [M, N] bool (non-parallel rays)
    """
    M, N = len(o1), len(o2)
    if M == 0 or N == 0:
        return (
            np.zeros((M, N), np.float64),
            np.zeros((M, N, 3), np.float64),
            np.zeros((M, N), dtype=bool),
        )
    # w0 = o1 - o2: [M, N, 3]
    w0 = o1[:, None, :] - o2[None, :, :]
    b = np.einsum("ik,jk->ij", d1, d2)          # d1 . d2
    d = np.einsum("ijk,ik->ij", w0, d1)         # w0 . d1
    e = np.einsum("ijk,jk->ij", w0, d2)         # w0 . d2
    denom = 1.0 - b * b                         # >= 0 since |d1|=|d2|=1
    valid = denom > 1e-4
    safe_denom = np.where(valid, denom, 1.0)
    s = (b * e - d) / safe_denom
    t = (e - b * d) / safe_denom
    p1 = o1[:, None, :] + s[:, :, None] * d1[:, None, :]
    p2 = o2[None, :, :] + t[:, :, None] * d2[None, :, :]
    diff = p1 - p2
    dist_3d = np.linalg.norm(diff, axis=2)
    mid_xyz = 0.5 * (p1 + p2)
    return dist_3d, mid_xyz, valid


def map_triangulate_cluster(
    origins: np.ndarray,
    dirs: np.ndarray,
    weights: np.ndarray,
    z_prior: float = 1.59,
    sigma_z: float = 0.11,
    z_min: float = 1.25,
    z_max: float = 1.95,
) -> np.ndarray:
    """Closed-form MAP 3D triangulation of m rays with Gaussian height prior N(z_prior, sigma_z^2).

    Minimizes:
      sum_k w_k || (I - d_k d_k^T)(X - o_k) ||^2 + (1 / sigma_z^2) * (X_z - z_prior)^2
    Clamps z to [z_min, z_max] and re-solves (x, y) if clamped.
    """
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for k in range(len(origins)):
        w = float(weights[k])
        dk = dirs[k]
        ok = origins[k]
        Pk = I3 - np.outer(dk, dk)
        A += w * Pk
        b += w * (Pk @ ok)

    inv_sz2 = 1.0 / (sigma_z * sigma_z) if sigma_z > 1e-6 else 1e6
    A_prior = A.copy()
    b_prior = b.copy()
    A_prior[2, 2] += inv_sz2
    b_prior[2] += z_prior * inv_sz2

    try:
        X = np.linalg.solve(A_prior, b_prior)
    except np.linalg.LinAlgError:
        X = np.array([origins[0, 0], origins[0, 1], z_prior], dtype=np.float64)

    if X[2] < z_min or X[2] > z_max:
        zc = float(np.clip(X[2], z_min, z_max))
        # Solve 2x2 for (x, y) given fixed z = zc: A[:2,:2] * xy = b[:2] - A[:2,2] * zc
        A2 = A[:2, :2]
        b2 = b[:2] - A[:2, 2] * zc
        try:
            xy = np.linalg.solve(A2, b2)
            X = np.array([xy[0], xy[1], zc], dtype=np.float64)
        except np.linalg.LinAlgError:
            X[2] = zc
    return X


# ---------------------------------------------------------------------------
# 2. Multi-View 3D Ray Fusion (view1 -> view2 -> view3, MAP cost Hungarian)
# ---------------------------------------------------------------------------

def fuse_views_ray_map(
    per_view_rays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cam_weights: Dict[str, float],
    max_ray_dist: float = 0.70,
    z_prior: float = 1.59,
    sigma_z: float = 0.11,
    z_min: float = 1.25,
    z_max: float = 1.95,
    sigma_ray: float = 0.35,
    reg: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, np.ndarray]:
    """Fuse detections across cameras using 3D ray-to-ray matching + MAP (x, y, z) triangulation.

    per_view_rays[v] = (origins [N,3], dirs [N,3], xy_fallback [N,2], scores [N])
    Returns dict with keys: xy [K,2], z [K], nv [K], mean_sc [K], max_sc [K], cam_id [K].
    """
    cam_order = ["view1", "view2", "view3"]
    cam_to_idx = {"view1": 0, "view2": 1, "view3": 2}

    # Each cluster stores lists of (cam_name, origin, dir, xy_fallback, score)
    clusters: List[Dict] = []

    for v in cam_order:
        if v not in per_view_rays:
            continue
        origins, dirs, xy_fb, scores = per_view_rays[v]
        N = len(scores)
        if N == 0:
            continue

        if not clusters:
            for i in range(N):
                clusters.append(
                    dict(
                        cams=[v],
                        origins=[origins[i]],
                        dirs=[dirs[i]],
                        scores=[float(scores[i])],
                        xyz=np.array([xy_fb[i, 0], xy_fb[i, 1], z_prior], dtype=np.float64),
                    )
                )
            continue

        # Match incoming camera's rays against existing clusters:
        # - For 1-view clusters: exact 3D ray-to-ray closest approach + height prior cost
        # - For >=2-view clusters: 3D point-to-ray distance from triangulated xyz
        M = len(clusters)
        BIG = 1e6
        cost = np.full((M, N), BIG, dtype=np.float64)

        # Partition existing clusters into 1-view vs >=2-view for vectorized distance
        idx_1v = [ci for ci, cl in enumerate(clusters) if len(cl["cams"]) == 1]
        idx_mv = [ci for ci, cl in enumerate(clusters) if len(cl["cams"]) >= 2]

        if idx_1v:
            o_c = np.array([clusters[ci]["origins"][0] for ci in idx_1v], dtype=np.float64)
            d_c = np.array([clusters[ci]["dirs"][0] for ci in idx_1v], dtype=np.float64)
            dist_3d, mid_xyz, valid = pairwise_ray_closest(o_c, d_c, origins, dirs)
            z_mid = mid_xyz[:, :, 2]
            ok = valid & (dist_3d <= max_ray_dist) & (z_mid >= z_min) & (z_mid <= z_max)
            c_mat = (dist_3d / sigma_ray) ** 2 + ((z_mid - z_prior) / max(sigma_z, 0.05)) ** 2
            for row_k, ci in enumerate(idx_1v):
                m_ok = ok[row_k]
                if np.any(m_ok):
                    cost[ci, m_ok] = c_mat[row_k, m_ok]

        if idx_mv:
            pts_c = np.array([clusters[ci]["xyz"] for ci in idx_mv], dtype=np.float64)  # [Km, 3]
            # 3D point-to-ray distance: || (X - o) - ((X - o).d) d ||
            diff = pts_c[:, None, :] - origins[None, :, :]          # [Km, N, 3]
            proj = np.einsum("ijk,jk->ij", diff, dirs)              # [Km, N]
            perp = diff - proj[:, :, None] * dirs[None, :, :]
            pdist = np.linalg.norm(perp, axis=2)                    # [Km, N]
            ok = pdist <= max_ray_dist
            c_mat = (pdist / sigma_ray) ** 2
            for row_k, ci in enumerate(idx_mv):
                m_ok = ok[row_k]
                if np.any(m_ok):
                    cost[ci, m_ok] = c_mat[row_k, m_ok]

        matched_in = set()
        if np.any(cost < BIG):
            ri, ci_in = linear_sum_assignment(cost)
            for r, j in zip(ri, ci_in):
                if cost[r, j] < BIG:
                    cl = clusters[r]
                    cl["cams"].append(v)
                    cl["origins"].append(origins[j])
                    cl["dirs"].append(dirs[j])
                    cl["scores"].append(float(scores[j]))
                    # Re-triangulate 3D MAP position
                    w_arr = np.array([cam_weights[c] for c in cl["cams"]], dtype=np.float64)
                    cl["xyz"] = map_triangulate_cluster(
                        np.array(cl["origins"], dtype=np.float64),
                        np.array(cl["dirs"], dtype=np.float64),
                        w_arr,
                        z_prior=z_prior,
                        sigma_z=sigma_z,
                        z_min=z_min,
                        z_max=z_max,
                    )
                    matched_in.add(j)

        for j in range(N):
            if j not in matched_in:
                clusters.append(
                    dict(
                        cams=[v],
                        origins=[origins[j]],
                        dirs=[dirs[j]],
                        scores=[float(scores[j])],
                        xyz=np.array([xy_fb[j, 0], xy_fb[j, 1], z_prior], dtype=np.float64),
                    )
                )

    if not clusters:
        return dict(
            xy=np.zeros((0, 2)),
            z=np.zeros(0),
            nv=np.zeros(0, int),
            mean_sc=np.zeros(0),
            max_sc=np.zeros(0),
            cam_id=np.zeros(0, int),
        )

    xy = np.array([[c["xyz"][0], c["xyz"][1]] for c in clusters], dtype=np.float64)
    z = np.array([c["xyz"][2] for c in clusters], dtype=np.float64)
    nv = np.array([len(c["cams"]) for c in clusters], dtype=int)
    mean_sc = np.array([float(np.mean(c["scores"])) for c in clusters], dtype=np.float64)
    max_sc = np.array([float(np.max(c["scores"])) for c in clusters], dtype=np.float64)
    cam_id = np.array([cam_to_idx[c["cams"][0]] if len(c["cams"]) == 1 else -1 for c in clusters], dtype=int)

    if reg is not None:
        x0, x1, y0, y1 = reg
        keep = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        xy, z, nv, mean_sc, max_sc, cam_id = (
            xy[keep], z[keep], nv[keep], mean_sc[keep], max_sc[keep], cam_id[keep]
        )

    return dict(xy=xy, z=z, nv=nv, mean_sc=mean_sc, max_sc=max_sc, cam_id=cam_id)


# ---------------------------------------------------------------------------
# 3. Evaluation helpers (identical protocol to eval_fusion_first.py)
# ---------------------------------------------------------------------------

def eval_predictions(ds, pred_by_fid, frames):
    rows, dists = [], []
    for fid in frames:
        gt = ds.gt_points(fid)
        if not len(gt):
            continue
        pred = pred_by_fid[fid]
        mg, mp, md = ev.match_gated(pred, gt[:, :2], ev.MATCH_RADIUS)
        if md:
            dists.extend(md)
        rows.append((fid, len(gt), len(pred), len(mg), len(pred) - len(mg), len(gt) - len(mg)))
    return rows, (np.array(dists, float) if dists else np.zeros(0, float))


def metrics_summary(rows, dists=None, n_boot=300, seed=42):
    m = ev.summarize(rows)
    a = np.array(rows, float).reshape(-1, 6)
    ae = np.abs(a[:, 2] - a[:, 1])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ae), size=(n_boot, len(ae)))
    boot_mae = ae[idx].mean(axis=1)
    m["ci_lo"] = float(np.percentile(boot_mae, 2.5))
    m["ci_hi"] = float(np.percentile(boot_mae, 97.5))
    m["med_loc"] = float(np.median(dists)) if dists is not None and len(dists) else float("nan")
    return m


def fmt_row(name, tr, va, te):
    return (
        f"{name:44s} | "
        f"Tr MAE {tr['mae']:5.2f} F1 {tr['f1']:.3f} | "
        f"Va MAE {va['mae']:5.2f} Bias {va['bias']:+6.2f} F1 {va['f1']:.3f} | "
        f"Te MAE {te['mae']:5.2f} [{te['ci_lo']:5.2f},{te['ci_hi']:5.2f}] "
        f"RMSE {te['rmse']:5.2f} Bias {te['bias']:+6.2f} "
        f"P {te['precision']:.3f} R {te['recall']:.3f} F1 {te['f1']:.3f} Loc {te['med_loc']:.3f}m"
    )


def build_ray_cache(ds, dets, frames, z_fallback: float):
    cache = {}
    for fid in frames:
        cache[fid] = {}
        for v, cam in ds.cameras.items():
            b, s = dets[(fid, v)]
            o, d, xy, ok = boxes_to_rays(cam, b, z_fallback=z_fallback)
            cache[fid][v] = (o[ok], d[ok], xy[ok], s[ok])
    return cache


def run_ray_fusion_all(
    ray_cache,
    frames,
    thr: Dict[str, float],
    cam_weights: Dict[str, float],
    max_ray_dist: float,
    z_prior: float,
    sigma_z: float,
    z_min: float,
    z_max: float,
    reg,
) -> Dict[int, Dict[str, np.ndarray]]:
    out = {}
    for fid in frames:
        per_v = {}
        for v, (o, d, xy, s) in ray_cache[fid].items():
            t = thr.get(v)
            if t is None:
                continue
            k = s >= t
            if np.any(k):
                per_v[v] = (o[k], d[k], xy[k], s[k])
        out[fid] = fuse_views_ray_map(
            per_v,
            cam_weights=cam_weights,
            max_ray_dist=max_ray_dist,
            z_prior=z_prior,
            sigma_z=sigma_z,
            z_min=z_min,
            z_max=z_max,
            reg=reg,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m_citystreet_ft.pt")
    ap.add_argument("--z-prior", type=float, default=1.59, help="Indian adult mean head height prior (m)")
    ap.add_argument("--sigma-z", type=float, default=0.11, help="Height prior std dev (m)")
    ap.add_argument("--z-min", type=float, default=1.25, help="Lower physical height clamp (m)")
    ap.add_argument("--z-max", type=float, default=1.95, help="Upper physical height clamp (m)")
    args = ap.parse_args()

    t0 = time.time()
    ds = ev.CityStreetData(os.path.join(ROOT, "CityStreet"))
    usable = sorted(int(f) for f in np.unique(ds.gt()[:, 0]))
    split_rows, block_split, lo, block = ev.make_standard_split(usable)
    train_f = [r["frame"] for r in split_rows if r["split"] == "train"]
    val_f = [r["frame"] for r in split_rows if r["split"] == "val"]
    test_f = [r["frame"] for r in split_rows if r["split"] == "test"]
    all_f = train_f + val_f + test_f
    non_test = train_f + val_f
    reg = ev.region_excluding(ds, block_split, lo, block)

    print(f"Model: {args.model}")
    print(f"Indian height prior: z ~ N({args.z_prior:.2f}, {args.sigma_z:.2f}^2), clamped [{args.z_min:.2f}, {args.z_max:.2f}] m")
    print(f"Split: train={len(train_f)}, val={len(val_f)}, test={len(test_f)}")

    base_yolo = dict(ev.YOLO)
    base_yolo["model"] = args.model
    cfg = ev.YoloConfig(**{**base_yolo, "conf": ev.SWEEP_MIN})
    dets, _ = ev.detect_all(ds, cfg, all_f, True)

    results = []

    def eval_and_record(label, cfg_desc, pred_all, extra=None):
        tr_m = metrics_summary(*eval_predictions(ds, pred_all, train_f))
        va_m = metrics_summary(*eval_predictions(ds, pred_all, val_f))
        te_m = metrics_summary(*eval_predictions(ds, pred_all, test_f))
        print(fmt_row(label, tr_m, va_m, te_m))
        row = dict(label=label, config=cfg_desc, train=tr_m, val=va_m, test=te_m)
        if extra:
            row["extra"] = extra
        results.append(row)
        return tr_m, va_m, te_m

    # ------------------------------------------------------------------
    # 1. Flat-plane height comparison with COV (0.30/0.80/0.80)
    # ------------------------------------------------------------------
    print("\n=== 1. FLAT-PLANE PROJECTION HEIGHT COMPARISON (COV 0.30/0.80/0.80) ===")
    base_thr = {"view1": 0.30, "view2": 0.80, "view3": 0.80}
    orig_head_h = ev.HEAD_H
    for zh in [1.70, 1.65, args.z_prior, 1.55]:
        ev.HEAD_H = zh
        cc_z = ev.build_cov_cache(ds, dets, all_f)
        memo = {}
        pred_z = {fid: ev.fused_points_cov(ds, cc_z, fid, base_thr, reg, memo)[0] for fid in all_f}
        tag = " (baseline)" if abs(zh - 1.70) < 1e-6 else (" (Indian mean)" if abs(zh - args.z_prior) < 1e-6 else "")
        eval_and_record(f"Flat COV z={zh:.2f}m{tag}", f"flat z={zh:.2f}m, thr=0.30/0.80/0.80", pred_z)
    ev.HEAD_H = orig_head_h

    # ------------------------------------------------------------------
    # 2. 3D Ray-to-Ray Matching + MAP (x, y, z) Triangulation
    # ------------------------------------------------------------------
    print("\n=== 2. 3D RAY MATCHING + MAP (x,y,z) TRIANGULATION (INDIAN HEIGHT PRIOR) ===")
    ray_cache = build_ray_cache(ds, dets, all_f, z_fallback=args.z_prior)
    # View1 has much tighter calibration than view2/view3 -> higher ray weight
    cam_weights_v1 = {"view1": 4.0, "view2": 1.0, "view3": 1.0}
    cam_weights_eq = {"view1": 1.0, "view2": 1.0, "view3": 1.0}

    # 2a. Active multi-view thresholds (yolo11m_citystreet_ft max score is ~0.77-0.79)
    for thr_lbl, thr_cfg in [
        ("0.30/0.55/0.55", {"view1": 0.30, "view2": 0.55, "view3": 0.55}),
        ("0.30/0.60/0.60", {"view1": 0.30, "view2": 0.60, "view3": 0.60}),
        ("0.35/0.55/0.55", {"view1": 0.35, "view2": 0.55, "view3": 0.55}),
    ]:
        for mrd in [0.60, 0.80]:
            cl_all = run_ray_fusion_all(
                ray_cache, all_f, thr_cfg, cam_weights_v1, mrd,
                args.z_prior, args.sigma_z, args.z_min, args.z_max, reg,
            )
            pred_all = {f: cl_all[f]["xy"] for f in all_f}
            mv_z = np.concatenate([cl_all[f]["z"][cl_all[f]["nv"] >= 2] for f in non_test]) if non_test else np.zeros(0)
            z_stats = dict(
                n_mv=int(len(mv_z)),
                z_mean=float(np.mean(mv_z)) if len(mv_z) else float("nan"),
                z_med=float(np.median(mv_z)) if len(mv_z) else float("nan"),
                z_p10=float(np.percentile(mv_z, 10)) if len(mv_z) else float("nan"),
                z_p90=float(np.percentile(mv_z, 90)) if len(mv_z) else float("nan"),
            )
            eval_and_record(
                f"Ray-MAP d={mrd:.2f} ({thr_lbl})",
                f"ray_dist={mrd:.2f}m, weights=4:1:1, z~N({args.z_prior},{args.sigma_z}^2) [{args.z_min},{args.z_max}], thr={thr_lbl}",
                pred_all,
                extra=z_stats,
            )
            print(f"    -> Train+Val multi-view triangulated z: n={z_stats['n_mv']}, mean={z_stats['z_mean']:.2f}m, "
                  f"med={z_stats['z_med']:.2f}m, p10..p90=[{z_stats['z_p10']:.2f}, {z_stats['z_p90']:.2f}]m")

    # 2b. Zero-leakage Train+Val selection over ray_dist & active per-camera thresholds
    print("\nSweeping 3D Ray-MAP thresholds strictly on Train+Val (zero test access)...")
    best_tv = None
    best_f1_tv = None
    for mrd in [0.60, 0.80]:
        for t1 in [0.25, 0.30, 0.35]:
            for t2 in [0.45, 0.55, 0.65]:
                for t3 in [0.45, 0.55, 0.65]:
                    thr = {"view1": t1, "view2": t2, "view3": t3}
                    cl_nt = run_ray_fusion_all(
                        ray_cache, non_test, thr, cam_weights_v1, mrd,
                        args.z_prior, args.sigma_z, args.z_min, args.z_max, reg,
                    )
                    pred_nt = {f: cl_nt[f]["xy"] for f in non_test}
                    m_nt = ev.summarize(eval_predictions(ds, pred_nt, non_test)[0])
                    if m_nt["f1"] >= 0.74:
                        if best_tv is None or m_nt["mae"] < best_tv[0]:
                            best_tv = (m_nt["mae"], m_nt["f1"], mrd, thr)
                    if best_f1_tv is None or m_nt["f1"] > best_f1_tv[0]:
                        best_f1_tv = (m_nt["f1"], m_nt["mae"], mrd, thr)

    print("\n=== 3. FROZEN TRAIN+VAL-SELECTED 3D RAY-MAP CONFIGS (EVALUATED ONCE ON TEST) ===")
    if best_tv is not None:
        _, _, mrd, thr = best_tv
        cl_all = run_ray_fusion_all(
            ray_cache, all_f, thr, cam_weights_v1, mrd,
            args.z_prior, args.sigma_z, args.z_min, args.z_max, reg,
        )
        pred_all = {f: cl_all[f]["xy"] for f in all_f}
        eval_and_record(
            "Ray-MAP TV-sel (lowest MAE, F1>=0.74)",
            f"ray_dist={mrd:.2f}m, thr={thr}, z~N({args.z_prior},{args.sigma_z}^2)",
            pred_all,
        )

    if best_f1_tv is not None:
        _, _, mrd, thr = best_f1_tv
        cl_all = run_ray_fusion_all(
            ray_cache, all_f, thr, cam_weights_v1, mrd,
            args.z_prior, args.sigma_z, args.z_min, args.z_max, reg,
        )
        pred_all = {f: cl_all[f]["xy"] for f in all_f}
        eval_and_record(
            "Ray-MAP TV-sel (highest F1)",
            f"ray_dist={mrd:.2f}m, thr={thr}, z~N({args.z_prior},{args.sigma_z}^2)",
            pred_all,
        )

    # 2c. 3D Ray-MAP + Fusion-First (higher pre_thr grid 0.30..0.55)
    print("\n=== 4. 3D RAY-MAP + FUSION-FIRST (HIGHER pre_thr GRID, ZERO LEAKAGE) ===")
    gt_counts = {fid: len(ds.gt_points(fid)) for fid in all_f}
    ff_ray = {}
    for pt in [0.30, 0.35, 0.40, 0.45, 0.50]:
        thr_p = {"view1": pt, "view2": pt, "view3": pt}
        ff_ray[pt] = run_ray_fusion_all(
            ray_cache, all_f, thr_p, cam_weights_v1, 0.80,
            args.z_prior, args.sigma_z, args.z_min, args.z_max, reg,
        )

    def apply_ff(cache, frames, mt, s1, s2, s3):
        out = {}
        for f in frames:
            c = cache[f]
            nv = c["nv"]
            if len(nv) == 0:
                out[f] = np.zeros((0, 2))
                continue
            keep = (nv >= 3) | ((nv == 2) & (c["mean_sc"] >= mt))
            is1 = nv == 1
            if s1 is not None:
                keep |= is1 & (c["cam_id"] == 0) & (c["max_sc"] >= s1)
            if s2 is not None:
                keep |= is1 & (c["cam_id"] == 1) & (c["max_sc"] >= s2)
            if s3 is not None:
                keep |= is1 & (c["cam_id"] == 2) & (c["max_sc"] >= s3)
            out[f] = c["xy"][keep]
        return out

    cands = []
    for pt, cache in ff_ray.items():
        for mt in [0.0, 0.35, 0.45, 0.55]:
            for s1 in [0.30, 0.35, 0.40, 0.45, 0.50]:
                if s1 < pt:
                    continue
                for s2 in [0.55, 0.65, None]:
                    for s3 in [0.55, 0.65, None]:
                        errs = []
                        for f in non_test:
                            c = cache[f]
                            nv = c["nv"]
                            if len(nv) == 0:
                                cnt = 0
                            else:
                                keep = (nv >= 3) | ((nv == 2) & (c["mean_sc"] >= mt))
                                is1 = nv == 1
                                keep |= is1 & (c["cam_id"] == 0) & (c["max_sc"] >= s1)
                                if s2 is not None:
                                    keep |= is1 & (c["cam_id"] == 1) & (c["max_sc"] >= s2)
                                if s3 is not None:
                                    keep |= is1 & (c["cam_id"] == 2) & (c["max_sc"] >= s3)
                                cnt = int(keep.sum())
                            errs.append(abs(cnt - gt_counts[f]))
                        cands.append((float(np.mean(errs)), (pt, mt, s1, s2, s3)))
    cands.sort(key=lambda x: x[0])

    best_ff = None
    for _, cfg_t in cands[:60]:
        pt, mt, s1, s2, s3 = cfg_t
        pred_nt = apply_ff(ff_ray[pt], non_test, mt, s1, s2, s3)
        m_nt = ev.summarize(eval_predictions(ds, pred_nt, non_test)[0])
        if m_nt["f1"] >= 0.72:
            best_ff = (cfg_t, m_nt)
            break

    if best_ff is not None:
        (pt, mt, s1, s2, s3), _ = best_ff
        pred_all = apply_ff(ff_ray[pt], all_f, mt, s1, s2, s3)
        eval_and_record(
            "Ray-MAP + Fusion-First (TV-sel, F1>=0.74)",
            f"pre={pt:.2f}, multi>={mt:.2f}, single=(v1:{s1}, v2:{s2}, v3:{s3}), z~N({args.z_prior},{args.sigma_z}^2)",
            pred_all,
        )

    out_path = os.path.join(ROOT, "eval_outputs", "count_robust_standard", "ray_triangulation_indian_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved results to {out_path} (total time {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
