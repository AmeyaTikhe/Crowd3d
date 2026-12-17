"""Evaluate Fusion-First Cluster Acceptance on the official 300/200 CityStreet split.

Strictly zero test leakage:
  - Train : 200 frames (636..1034, step 2)
  - Val   : 100 frames (1036..1234, step 2)
  - Test  : 200 frames (1236..1634, step 2) -- evaluated ONCE on frozen configs.

Compares:
  0. Baseline: COV all3 per-camera pre-fusion thr (0.30/0.80/0.80, sigma_cal=0.20, chi2=5.991)
  1. Fusion-First Rule A (training-free post-fusion thresholds):
       pre-fuse all 3 cameras at a low threshold pre_thr, then accept:
         - 3-view clusters (always or >= three_view_thr)
         - 2-view clusters with score >= multi_thr
         - 1-view clusters with score >= single_thr[cam] (or drop view2/view3 singletons)
     Reports both:
       (a) Val-selected (lowest Val MAE with Val F1 >= floor)
       (b) Train+Val-selected (lowest 300-frame Train+Val MAE with F1 >= floor)
  2. Fusion-First Rule B (L2-regularized Logistic Cluster Classifier):
       trained strictly on the 200 Train frames to predict P(matches GT within 1.0 m),
       with acceptance threshold p_thr tuned strictly on Val (and also Train+Val).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evaluate_yolo as ev
import geometry_cov as gcov


def eval_predictions(ds, pred_by_fid, frames):
    """Return per-frame rows (fid, gt_n, pred_n, tp, fp, fn) and matched distances."""
    rows = []
    dists = []
    for fid in frames:
        gt = ds.gt_points(fid)
        if not len(gt):
            continue
        pred = pred_by_fid[fid]
        mg, mp, md = ev.match_gated(pred, gt[:, :2], ev.MATCH_RADIUS)
        if md:
            dists.extend(md)
        rows.append((fid, len(gt), len(pred), len(mg), len(pred) - len(mg), len(gt) - len(mg)))
    all_d = np.array(dists, float) if dists else np.zeros(0, float)
    return rows, all_d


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


def precompute_fusion_first(ds, cc, frames, pre_thr, reg):
    """Run fuse_views_covariance(..., return_details=True) once per frame at pre_thr."""
    cache = {}
    for fid in frames:
        per = {}
        for v in ds.cameras:
            xy, Sigma, s, valid = cc[(fid, v)]
            sel = (s >= pre_thr) & valid
            per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
        fused, nv, ms, details = gcov.fuse_views_covariance(per, return_details=True)
        keep_reg = ev.in_region(fused, reg)
        fused_r = fused[keep_reg]
        nv_r = nv[keep_reg]
        ms_r = ms[keep_reg]
        det_r = [d for d, k in zip(details, keep_reg) if k]
        # Pre-extract vectorized arrays for fast threshold sweeps
        M = len(fused_r)
        max_sc = np.array([d["max_score"] for d in det_r], float) if M else np.zeros(0, float)
        mean_sc = np.array([d["mean_score"] for d in det_r], float) if M else np.zeros(0, float)
        sum_sc = np.array([d["sum_score"] for d in det_r], float) if M else np.zeros(0, float)
        cam_id = np.array(
            [0 if d["views"][0] == "view1" else (1 if d["views"][0] == "view2" else 2) for d in det_r],
            int,
        ) if M else np.zeros(0, int)
        has_v1 = np.array(["view1" in d["views"] for d in det_r], float) if M else np.zeros(0, float)
        has_v2 = np.array(["view2" in d["views"] for d in det_r], float) if M else np.zeros(0, float)
        has_v3 = np.array(["view3" in d["views"] for d in det_r], float) if M else np.zeros(0, float)
        tr_sig = np.array([float(np.trace(d["Sigma"])) for d in det_r], float) if M else np.zeros(0, float)
        det_sig = np.array([max(0.0, float(np.linalg.det(d["Sigma"]))) for d in det_r], float) if M else np.zeros(0, float)
        cache[fid] = dict(
            xy=fused_r, nv=nv_r, ms=ms_r, details=det_r,
            max_sc=max_sc, mean_sc=mean_sc, sum_sc=sum_sc,
            cam_id=cam_id, has_v1=has_v1, has_v2=has_v2, has_v3=has_v3,
            tr_sig=tr_sig, det_sig=det_sig,
        )
    return cache


def apply_rule_a(cache, frames, multi_thr, s1, s2, s3, multi_metric="mean"):
    preds = {}
    for fid in frames:
        c = cache[fid]
        nv = c["nv"]
        if len(nv) == 0:
            preds[fid] = c["xy"]
            continue
        msc = c["max_sc"] if multi_metric == "max" else c["mean_sc"]
        keep = (nv >= 3) | ((nv == 2) & (msc >= multi_thr))
        is1 = nv == 1
        if s1 is not None:
            keep |= is1 & (c["cam_id"] == 0) & (c["max_sc"] >= s1)
        if s2 is not None:
            keep |= is1 & (c["cam_id"] == 1) & (c["max_sc"] >= s2)
        if s3 is not None:
            keep |= is1 & (c["cam_id"] == 2) & (c["max_sc"] >= s3)
        preds[fid] = c["xy"][keep]
    return preds


def build_features(c, reg):
    x0, x1, y0, y1 = reg
    M = len(c["nv"])
    if M == 0:
        return np.zeros((0, 12), float)
    nv = c["nv"]
    xn = (c["xy"][:, 0] - 0.5 * (x0 + x1)) / max(1.0, 0.5 * (x1 - x0))
    yn = (c["xy"][:, 1] - 0.5 * (y0 + y1)) / max(1.0, 0.5 * (y1 - y0))
    return np.column_stack([
        (nv == 2).astype(float),
        (nv >= 3).astype(float),
        c["max_sc"],
        c["mean_sc"],
        c["sum_sc"],
        c["has_v1"],
        c["has_v2"],
        c["has_v3"],
        np.log1p(np.maximum(0.0, c["tr_sig"])),
        np.log1p(np.sqrt(np.maximum(0.0, c["det_sig"]))),
        xn,
        yn,
    ])


def fit_logistic_l2(X, y, l2=1.0):
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    N, D = Xs.shape

    def loss_and_grad(w):
        z = Xs @ w[:D] + w[D]
        z = np.clip(z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Binary cross-entropy + L2 on weights (not intercept)
        loss = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)) + 0.5 * (l2 / N) * np.sum(w[:D] ** 2)
        diff = (p - y) / N
        g_w = Xs.T @ diff + (l2 / N) * w[:D]
        g_b = float(np.sum(diff))
        return loss, np.append(g_w, g_b)

    res = minimize(loss_and_grad, np.zeros(D + 1), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


def predict_logistic(X, w, mu, sd):
    if len(X) == 0:
        return np.zeros(0, float)
    Xs = (X - mu) / sd
    z = np.clip(Xs @ w[:-1] + w[-1], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fmt_row(name, tr, va, te):
    return (
        f"{name:40s} | "
        f"Tr MAE {tr['mae']:5.2f} NAE {tr['nae']:.3f} F1 {tr['f1']:.3f} | "
        f"Va MAE {va['mae']:5.2f} NAE {va['nae']:.3f} Bias {va['bias']:+6.2f} F1 {va['f1']:.3f} | "
        f"Te MAE {te['mae']:5.2f} [{te['ci_lo']:5.2f},{te['ci_hi']:5.2f}] NAE {te['nae']:.3f} "
        f"RMSE {te['rmse']:5.2f} Bias {te['bias']:+6.2f} "
        f"P {te['precision']:.3f} R {te['recall']:.3f} F1 {te['f1']:.3f} Loc {te['med_loc']:.3f}m"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="override YOLO model name (matches eval_cache tag)")
    args = ap.parse_args()
    t0 = time.time()
    ds = ev.CityStreetData(os.path.join(ROOT, "CityStreet"))
    usable = sorted(int(f) for f in np.unique(ds.gt()[:, 0]))
    split_rows, block_split, lo, block = ev.make_standard_split(usable)
    train_f = [r["frame"] for r in split_rows if r["split"] == "train"]
    val_f   = [r["frame"] for r in split_rows if r["split"] == "val"]
    test_f  = [r["frame"] for r in split_rows if r["split"] == "test"]
    all_f = train_f + val_f + test_f
    non_test = train_f + val_f
    reg = ev.region_excluding(ds, block_split, lo, block)
    print(f"Split: train={len(train_f)} ({train_f[0]}..{train_f[-1]}), "
          f"val={len(val_f)} ({val_f[0]}..{val_f[-1]}), "
          f"test={len(test_f)} ({test_f[0]}..{test_f[-1]})")
    print(f"Non-test GT region: {reg}")

    base_yolo = dict(ev.YOLO)
    if args.model:
        base_yolo["model"] = args.model
    cfg = ev.YoloConfig(**{**base_yolo, "conf": ev.SWEEP_MIN})
    dets, _ = ev.detect_all(ds, cfg, all_f, True)
    cc = ev.build_cov_cache(ds, dets, all_f)
    print(f"Loaded detections + covariance cache in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 0. Official Baseline: COV all3 per-camera (0.30/0.80/0.80)
    # ------------------------------------------------------------------
    memo = {}
    base_thr = {"view1": 0.30, "view2": 0.80, "view3": 0.80}
    base_pred = {fid: ev.fused_points_cov(ds, cc, fid, base_thr, reg, memo)[0] for fid in all_f}
    base_tr = metrics_summary(*eval_predictions(ds, base_pred, train_f))
    base_va = metrics_summary(*eval_predictions(ds, base_pred, val_f))
    base_te = metrics_summary(*eval_predictions(ds, base_pred, test_f))
    print("\n=== BASELINE VERIFICATION ===")
    print(fmt_row("Baseline COV (0.30/0.80/0.80)", base_tr, base_va, base_te))

    # ------------------------------------------------------------------
    # 1. Precompute Fusion-First caches for low pre-fusion thresholds
    # ------------------------------------------------------------------
    pre_thrs = [0.10, 0.15, 0.20, 0.25, 0.30]
    ff_caches = {}
    for pt in pre_thrs:
        tp0 = time.time()
        ff_caches[pt] = precompute_fusion_first(ds, cc, all_f, pt, reg)
        # Quick diagnostic: cluster counts & precision by n_views on Train+Val
        n1 = sum((ff_caches[pt][f]["nv"] == 1).sum() for f in non_test)
        n2 = sum((ff_caches[pt][f]["nv"] == 2).sum() for f in non_test)
        n3 = sum((ff_caches[pt][f]["nv"] >= 3).sum() for f in non_test)
        print(f"Precomputed pre_thr={pt:.2f} in {time.time() - tp0:.1f}s | "
              f"Train+Val clusters: 1v={n1}, 2v={n2}, 3v={n3}")

    # ------------------------------------------------------------------
    # 2. Strategy 1: Rule-based Fusion-First (Training-Free)
    #    Sweep strictly on Train & Val (zero test access!)
    # ------------------------------------------------------------------
    print("\nSweeping Rule-A post-fusion thresholds on Train & Val...")
    f1_floor = 0.65
    multi_thrs = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35]
    s1_grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    s2_grid = [0.50, 0.60, 0.70, 0.80, 0.90, None]
    s3_grid = [0.50, 0.60, 0.70, 0.80, 0.90, None]

    # Fast evaluation helper: only check MAE first, compute F1 for good candidates
    # Actually we need F1 floor, so let's do coordinate descent from a grid of seeds
    # or full grid on precomputed GT counts + Hungarian on top candidates!
    # Even better: count MAE is instant (pure numpy), so we can evaluate ALL configs
    # for count MAE on Train & Val in < 2 seconds, then compute exact Hungarian F1 on the top 150!
    gt_counts = {fid: len(ds.gt_points(fid)) for fid in all_f}

    def fast_count_mae(cache, frames, multi_thr, s1, s2, s3, multi_metric="mean"):
        errs = []
        for fid in frames:
            c = cache[fid]
            nv = c["nv"]
            if len(nv) == 0:
                cnt = 0
            else:
                msc = c["max_sc"] if multi_metric == "max" else c["mean_sc"]
                keep = (nv >= 3) | ((nv == 2) & (msc >= multi_thr))
                is1 = nv == 1
                if s1 is not None:
                    keep |= is1 & (c["cam_id"] == 0) & (c["max_sc"] >= s1)
                if s2 is not None:
                    keep |= is1 & (c["cam_id"] == 1) & (c["max_sc"] >= s2)
                if s3 is not None:
                    keep |= is1 & (c["cam_id"] == 2) & (c["max_sc"] >= s3)
                cnt = int(keep.sum())
            errs.append(abs(cnt - gt_counts[fid]))
        return float(np.mean(errs))

    candidates_va = []
    candidates_tv = []
    for pt in pre_thrs:
        cache = ff_caches[pt]
        for mm in ["mean", "max"]:
            for mt in multi_thrs:
                for s1 in s1_grid:
                    if s1 < pt:
                        continue
                    for s2 in s2_grid:
                        for s3 in s3_grid:
                            va_mae = fast_count_mae(cache, val_f, mt, s1, s2, s3, mm)
                            tr_mae = fast_count_mae(cache, train_f, mt, s1, s2, s3, mm)
                            tv_mae = (tr_mae * len(train_f) + va_mae * len(val_f)) / len(non_test)
                            cfg_tuple = (pt, mm, mt, s1, s2, s3)
                            candidates_va.append((va_mae, tr_mae, tv_mae, cfg_tuple))
                            candidates_tv.append((tv_mae, va_mae, tr_mae, cfg_tuple))

    candidates_va.sort(key=lambda x: x[0])
    candidates_tv.sort(key=lambda x: x[0])

    # Verify exact F1 >= f1_floor on top candidates
    best_rule_va = None
    for va_mae, tr_mae, tv_mae, cfg_t in candidates_va[:80]:
        pt, mm, mt, s1, s2, s3 = cfg_t
        pred_va = apply_rule_a(ff_caches[pt], val_f, mt, s1, s2, s3, mm)
        m_va = ev.summarize(eval_predictions(ds, pred_va, val_f)[0])
        if m_va["f1"] >= f1_floor:
            best_rule_va = (cfg_t, m_va)
            break

    best_rule_tv = None
    for tv_mae, va_mae, tr_mae, cfg_t in candidates_tv[:80]:
        pt, mm, mt, s1, s2, s3 = cfg_t
        pred_tv = apply_rule_a(ff_caches[pt], non_test, mt, s1, s2, s3, mm)
        m_tv = ev.summarize(eval_predictions(ds, pred_tv, non_test)[0])
        if m_tv["f1"] >= f1_floor:
            best_rule_tv = (cfg_t, m_tv)
            break

    # Also check a clean "drop all v2/v3 singletons" special case (s2=None, s3=None)
    best_drop_tv = None
    for tv_mae, va_mae, tr_mae, cfg_t in candidates_tv:
        pt, mm, mt, s1, s2, s3 = cfg_t
        if s2 is not None or s3 is not None:
            continue
        pred_tv = apply_rule_a(ff_caches[pt], non_test, mt, s1, s2, s3, mm)
        m_tv = ev.summarize(eval_predictions(ds, pred_tv, non_test)[0])
        if m_tv["f1"] >= f1_floor:
            best_drop_tv = (cfg_t, m_tv)
            break

    # ------------------------------------------------------------------
    # 3. Strategy 2: Logistic Cluster Acceptance (trained ONLY on Train)
    # ------------------------------------------------------------------
    print("Training Logistic Cluster Classifier strictly on 200 Train frames...")
    best_log_va = None
    best_log_tv = None
    for pt in [0.10, 0.15, 0.20, 0.25]:
        cache = ff_caches[pt]
        # Build Train dataset: label cluster 1 iff matched to GT within 1.0 m
        X_tr_list, y_tr_list = [], []
        for fid in train_f:
            c = cache[fid]
            gt = ds.gt_points(fid)
            if len(c["xy"]) == 0 or len(gt) == 0:
                continue
            _, mp, _ = ev.match_gated(c["xy"], gt[:, :2], ev.MATCH_RADIUS)
            y = np.zeros(len(c["xy"]), float)
            if mp:
                y[list(mp)] = 1.0
            X_tr_list.append(build_features(c, reg))
            y_tr_list.append(y)
        X_tr = np.vstack(X_tr_list)
        y_tr = np.concatenate(y_tr_list)

        for l2 in [1.0, 10.0, 100.0]:
            w, mu, sd = fit_logistic_l2(X_tr, y_tr, l2=l2)
            # Precompute probabilities on all frames
            probs = {fid: predict_logistic(build_features(cache[fid], reg), w, mu, sd) for fid in all_f}
            # Tune p_thr strictly on Val (and strictly on Train+Val)
            for p_thr in np.linspace(0.25, 0.70, 46):
                va_err = [abs(int((probs[f] >= p_thr).sum()) - gt_counts[f]) for f in val_f]
                tr_err = [abs(int((probs[f] >= p_thr).sum()) - gt_counts[f]) for f in train_f]
                va_mae = float(np.mean(va_err))
                tv_mae = float(np.mean(tr_err + va_err))
                if best_log_va is None or va_mae < best_log_va[0]:
                    # Check F1 on val
                    pred_va = {f: cache[f]["xy"][probs[f] >= p_thr] for f in val_f}
                    m_va = ev.summarize(eval_predictions(ds, pred_va, val_f)[0])
                    if m_va["f1"] >= f1_floor:
                        best_log_va = (va_mae, pt, l2, float(p_thr), w, mu, sd)
                if best_log_tv is None or tv_mae < best_log_tv[0]:
                    pred_tv = {f: cache[f]["xy"][probs[f] >= p_thr] for f in non_test}
                    m_tv = ev.summarize(eval_predictions(ds, pred_tv, non_test)[0])
                    if m_tv["f1"] >= f1_floor:
                        best_log_tv = (tv_mae, pt, l2, float(p_thr), w, mu, sd)

    # ------------------------------------------------------------------
    # 4. Evaluate FROZEN selected configs ONCE on Held-Out Test (200 frames)
    # ------------------------------------------------------------------
    print("\n=== HELD-OUT 200-FRAME TEST EVALUATION (ZERO TEST LEAKAGE) ===")
    results = []

    def eval_and_record(label, cfg_desc, pred_all):
        tr_m = metrics_summary(*eval_predictions(ds, pred_all, train_f))
        va_m = metrics_summary(*eval_predictions(ds, pred_all, val_f))
        te_m = metrics_summary(*eval_predictions(ds, pred_all, test_f))
        print(fmt_row(label, tr_m, va_m, te_m))
        print(f"    config: {cfg_desc}")
        results.append(dict(label=label, config=cfg_desc, train=tr_m, val=va_m, test=te_m))

    eval_and_record("Baseline COV (0.30/0.80/0.80)", "pre_thr=0.30/0.80/0.80, no post-filter", base_pred)

    for label, best_obj in [
        ("Rule-A Fusion-First (Val-sel)", best_rule_va),
        ("Rule-A Fusion-First (Train+Val-sel)", best_rule_tv),
        ("Rule-A Drop v2/v3 singletons (TV-sel)", best_drop_tv),
    ]:
        if best_obj is None:
            continue
        (pt, mm, mt, s1, s2, s3), _ = best_obj
        pred_all = apply_rule_a(ff_caches[pt], all_f, mt, s1, s2, s3, mm)
        desc = f"pre={pt:.2f}, multi({mm})>={mt:.2f}, single=(v1:{s1}, v2:{s2}, v3:{s3})"
        eval_and_record(label, desc, pred_all)

    for label, best_obj in [
        ("Rule-B Logistic (Val-sel)", best_log_va),
        ("Rule-B Logistic (Train+Val-sel)", best_log_tv),
    ]:
        if best_obj is None:
            continue
        _, pt, l2, p_thr, w, mu, sd = best_obj
        cache = ff_caches[pt]
        pred_all = {
            f: cache[f]["xy"][predict_logistic(build_features(cache[f], reg), w, mu, sd) >= p_thr]
            for f in all_f
        }
        desc = f"pre={pt:.2f}, l2={l2}, p_thr={p_thr:.2f}"
        eval_and_record(label, desc, pred_all)

    out_path = os.path.join(ROOT, "eval_outputs", "count_robust_standard", "fusion_first_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved full results to {out_path} (total time {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
