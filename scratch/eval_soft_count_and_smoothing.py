"""Camera-Agnostic Calibrated Soft Counting + Causal Temporal Smoothing.

Strictly zero test leakage and zero dataset-specific camera refitting:
  - Train : 200 frames (636..1034, step 2) -> fits 1D Platt probability calibration P(TP | score)
  - Val   : 100 frames (1036..1234, step 2) -> selects min_conf & causal smoothing hyperparams
  - Test  : 200 frames (1236..1634, step 2) -> evaluated ONCE on frozen configs.

All methods are generalizable to any live CCTV deployment:
  1. Hard-threshold count at z = 1.62 m (Indian adult head projection plane)
  2. Platt-calibrated soft counting: count_t = sum_i P(TP | score_i) for score_i >= min_conf
  3. Causal temporal smoothing (EMA and causal median window, no future lookahead)
  4. Combined: Calibrated soft counting + causal temporal smoothing
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evaluate_yolo as ev


def fit_platt_1d(scores: np.ndarray, labels: np.ndarray, l2: float = 1e-2) -> Tuple[float, float]:
    """Fit P(TP | score) = sigmoid(a * logit(score) + b) via L2-regularized NLL."""
    s = np.clip(scores.astype(np.float64), 1e-4, 1.0 - 1e-4)
    x = np.log(s / (1.0 - s))
    y = labels.astype(np.float64)

    def loss_and_grad(params):
        a, b = params
        z = np.clip(a * x + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
        reg = 0.5 * l2 * (a * a)
        diff = (p - y) / len(y)
        ga = float(np.dot(diff, x) + l2 * a)
        gb = float(np.sum(diff))
        return float(nll + reg), np.array([ga, gb], dtype=np.float64)

    res = minimize(loss_and_grad, np.array([1.0, 0.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def predict_platt_1d(scores: np.ndarray, a: float, b: float) -> np.ndarray:
    if len(scores) == 0:
        return np.zeros(0, dtype=np.float64)
    s = np.clip(scores.astype(np.float64), 1e-4, 1.0 - 1e-4)
    x = np.log(s / (1.0 - s))
    z = np.clip(a * x + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def causal_ema(counts: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(counts, dtype=np.float64)
    if len(counts) == 0:
        return out
    out[0] = counts[0]
    for i in range(1, len(counts)):
        out[i] = alpha * counts[i] + (1.0 - alpha) * out[i - 1]
    return out


def causal_median(counts: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(counts, dtype=np.float64)
    for i in range(len(counts)):
        lo = max(0, i - window + 1)
        out[i] = float(np.median(counts[lo : i + 1]))
    return out


def count_metrics(gt_arr: np.ndarray, pred_arr: np.ndarray, n_boot: int = 300, seed: int = 42) -> Dict[str, float]:
    err = pred_arr - gt_arr
    ae = np.abs(err)
    mae = float(np.mean(ae))
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    nae = float(np.mean(ae / np.maximum(gt_arr, 1.0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ae), size=(n_boot, len(ae)))
    boot = ae[idx].mean(axis=1)
    return dict(
        n=int(len(gt_arr)),
        mae=mae,
        nae=nae,
        rmse=rmse,
        bias=bias,
        ci_lo=float(np.percentile(boot, 2.5)),
        ci_hi=float(np.percentile(boot, 97.5)),
    )


def fmt_row(name: str, tr: Dict, va: Dict, te: Dict) -> str:
    return (
        f"{name:44s} | "
        f"Tr MAE {tr['mae']:5.2f} Bias {tr['bias']:+6.2f} | "
        f"Va MAE {va['mae']:5.2f} Bias {va['bias']:+6.2f} | "
        f"Te MAE {te['mae']:5.2f} [{te['ci_lo']:5.2f},{te['ci_hi']:5.2f}] "
        f"NAE {te['nae']:.3f} RMSE {te['rmse']:5.2f} Bias {te['bias']:+6.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m_citystreet_ft.pt")
    args = ap.parse_args()

    t0 = time.time()
    ds = ev.CityStreetData(os.path.join(ROOT, "CityStreet"))
    usable = sorted(int(f) for f in np.unique(ds.gt()[:, 0]))
    split_rows, block_split, lo, block = ev.make_standard_split(usable)
    train_f = [r["frame"] for r in split_rows if r["split"] == "train"]
    val_f = [r["frame"] for r in split_rows if r["split"] == "val"]
    test_f = [r["frame"] for r in split_rows if r["split"] == "test"]
    all_f = train_f + val_f + test_f
    reg = ev.region_excluding(ds, block_split, lo, block)
    x0, x1, y0, y1 = reg

    print(f"Model: {args.model} | HEAD_H = {ev.HEAD_H:.2f} m (Indian adult mean projection plane)")
    base_yolo = dict(ev.YOLO)
    base_yolo["model"] = args.model
    cfg = ev.YoloConfig(**{**base_yolo, "conf": ev.SWEEP_MIN})
    dets, _ = ev.detect_all(ds, cfg, all_f, True)

    # Precompute projected view1 detections (at HEAD_H = 1.62m) cropped to non-test GT region
    gt_by_f = {f: ds.gt_points(f) for f in all_f}
    gt_n = {f: len(gt_by_f[f]) for f in all_f}
    cam1 = ds.cameras["view1"]
    v1_xy = {}
    v1_sc = {}
    for f in all_f:
        b, s = dets[(f, "view1")]
        xy, ok = ev.boxes_to_ground(cam1, b, "head", ev.HEAD_H)
        xy, s = xy[ok], s[ok]
        in_reg = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        v1_xy[f] = xy[in_reg]
        v1_sc[f] = s[in_reg]

    gt_tr = np.array([gt_n[f] for f in train_f], dtype=np.float64)
    gt_va = np.array([gt_n[f] for f in val_f], dtype=np.float64)
    gt_te = np.array([gt_n[f] for f in test_f], dtype=np.float64)

    results = []

    def record(label: str, desc: str, p_tr: np.ndarray, p_va: np.ndarray, p_te: np.ndarray):
        tr_m = count_metrics(gt_tr, p_tr)
        va_m = count_metrics(gt_va, p_va)
        te_m = count_metrics(gt_te, p_te)
        print(fmt_row(label, tr_m, va_m, te_m))
        results.append(dict(label=label, config=desc, train=tr_m, val=va_m, test=te_m))
        return tr_m, va_m, te_m

    print("\n=== HELD-OUT 200-FRAME TEST EVALUATION (z = 1.62 m, ZERO CAMERA REFITTING) ===")

    # ------------------------------------------------------------------
    # 1. Hard-threshold baseline (thr = 0.30, matching Baseline COV 0.30/0.80/0.80)
    # ------------------------------------------------------------------
    def hard_counts(frames, thr):
        return np.array([float(np.sum(v1_sc[f] >= thr)) for f in frames], dtype=np.float64)

    hc_tr = hard_counts(train_f, 0.30)
    hc_va = hard_counts(val_f, 0.30)
    hc_te = hard_counts(test_f, 0.30)
    record("1. Baseline hard count (thr=0.30, z=1.62m)", "hard thr=0.30, z=1.62m", hc_tr, hc_va, hc_te)

    # ------------------------------------------------------------------
    # 2. Causal temporal smoothing on hard counts (hyperparams selected on Val)
    # ------------------------------------------------------------------
    best_ema_h = min(
        ((count_metrics(gt_va, causal_ema(hc_va, a))["mae"], a) for a in [0.15, 0.25, 0.35, 0.50, 0.70]),
        key=lambda x: x[0],
    )[1]
    record(
        f"2a. Hard count + Causal EMA (a={best_ema_h:.2f})",
        f"hard thr=0.30, causal EMA alpha={best_ema_h}",
        causal_ema(hc_tr, best_ema_h),
        causal_ema(hc_va, best_ema_h),
        causal_ema(hc_te, best_ema_h),
    )

    best_med_h = min(
        ((count_metrics(gt_va, causal_median(hc_va, w))["mae"], w) for w in [3, 5, 7, 9]),
        key=lambda x: x[0],
    )[1]
    record(
        f"2b. Hard count + Causal Median (W={best_med_h})",
        f"hard thr=0.30, causal median window={best_med_h}",
        causal_median(hc_tr, best_med_h),
        causal_median(hc_va, best_med_h),
        causal_median(hc_te, best_med_h),
    )

    # ------------------------------------------------------------------
    # 3. Camera-Agnostic Platt Calibrated Soft Counting: count = sum P(TP | score)
    #    Fit 1D Platt curve strictly on Train frames; select min_conf strictly on Val
    # ------------------------------------------------------------------
    best_soft = None
    for min_c in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        # Build (score, is_tp) pairs strictly on Train frames
        tr_scores, tr_labels = [], []
        for f in train_f:
            k = v1_sc[f] >= min_c
            pts, scs = v1_xy[f][k], v1_sc[f][k]
            gt = gt_by_f[f]
            if len(pts) == 0:
                continue
            _, mp, _ = ev.match_gated(pts, gt[:, :2], ev.MATCH_RADIUS)
            lbl = np.zeros(len(pts), dtype=np.float64)
            if len(mp):
                lbl[np.asarray(list(mp), dtype=int)] = 1.0
            tr_scores.append(scs)
            tr_labels.append(lbl)
        a_cal, b_cal = fit_platt_1d(np.concatenate(tr_scores), np.concatenate(tr_labels))

        def soft_counts(frames):
            return np.array(
                [float(np.sum(predict_platt_1d(v1_sc[f][v1_sc[f] >= min_c], a_cal, b_cal))) for f in frames],
                dtype=np.float64,
            )

        sc_va = soft_counts(val_f)
        va_mae = count_metrics(gt_va, sc_va)["mae"]
        if best_soft is None or va_mae < best_soft[0]:
            best_soft = (va_mae, min_c, a_cal, b_cal)

    _, min_c, a_cal, b_cal = best_soft

    def eval_soft(frames):
        return np.array(
            [float(np.sum(predict_platt_1d(v1_sc[f][v1_sc[f] >= min_c], a_cal, b_cal))) for f in frames],
            dtype=np.float64,
        )

    sc_tr = eval_soft(train_f)
    sc_va = eval_soft(val_f)
    sc_te = eval_soft(test_f)
    record(
        f"3. Platt Soft Count (min_c={min_c:.2f})",
        f"Platt 1D P(TP|score), a={a_cal:.3f}, b={b_cal:.3f}, min_c={min_c:.2f}",
        sc_tr,
        sc_va,
        sc_te,
    )

    # ------------------------------------------------------------------
    # 4. Combined: Platt Soft Count + Causal Temporal Smoothing
    # ------------------------------------------------------------------
    best_ema_s = min(
        ((count_metrics(gt_va, causal_ema(sc_va, a))["mae"], a) for a in [0.15, 0.25, 0.35, 0.50, 0.70]),
        key=lambda x: x[0],
    )[1]
    record(
        f"4a. Platt Soft + Causal EMA (a={best_ema_s:.2f})",
        f"Platt soft (min_c={min_c:.2f}) + causal EMA alpha={best_ema_s}",
        causal_ema(sc_tr, best_ema_s),
        causal_ema(sc_va, best_ema_s),
        causal_ema(sc_te, best_ema_s),
    )

    best_med_s = min(
        ((count_metrics(gt_va, causal_median(sc_va, w))["mae"], w) for w in [3, 5, 7, 9]),
        key=lambda x: x[0],
    )[1]
    record(
        f"4b. Platt Soft + Causal Median (W={best_med_s})",
        f"Platt soft (min_c={min_c:.2f}) + causal median window={best_med_s}",
        causal_median(sc_tr, best_med_s),
        causal_median(sc_va, best_med_s),
        causal_median(sc_te, best_med_s),
    )

    out_path = os.path.join(ROOT, "eval_outputs", "count_robust_standard", "soft_count_smoothing_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved results to {out_path} (total time {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
