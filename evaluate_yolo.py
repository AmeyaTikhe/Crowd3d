"""evaluate_yolo.py: how well does YOLO detect people on CityStreet?

Measures, against the dataset's own labels:
  1. image space   detections vs the per-view VIA point labels (P/R/F1, AP, recall by person size/distance/camera)
  2. ground plane  fused detections vs ground-truth positions (P/R/F1, count MAE/RMSE/bias, localisation error,
                   recall vs number of cameras that can see the person)
  3. optional      --compare: full-frame vs tiled inference
The confidence threshold is chosen on train-range frames (636-1234) and reported on held-out frames (1236-1634).
Detections are cached in eval_cache/, so re-runs and threshold changes do not re-run YOLO.

Usage:
    .\\.crowd\\Scripts\\python.exe evaluate_yolo.py
    .\\.crowd\\Scripts\\python.exe evaluate_yolo.py --n-tune 6 --n-test 12 --device 0
    .\\.crowd\\Scripts\\python.exe evaluate_yolo.py --compare
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import sys
import time
import zipfile
from dataclasses import dataclass, replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowd3d.crowd3d_all import (
    CityStreetData, PersonDetector, YoloConfig, boxes_to_ground, fuse_views, fuse_views_global, match_boxes_to_points,
    fuse_pixels, groundplane_px_to_world_m, refine_camera, GroundGrid, ground_density,
)

try:
    from geometry_cov import ground_covariance, fuse_views_covariance
    _COV_AVAILABLE = True
except ImportError:
    _COV_AVAILABLE = False

DATA_ROOT = "CityStreet"
OUT_DIR = "eval_outputs"
CACHE_DIR = "eval_cache"
YOLO = dict(model="yolo11x.pt", device=None, imgsz_full=1280, use_full=True, use_tiles=True,
            tile=1024, tile_overlap=0.25, tile_imgsz=1024)
SWEEP_MIN = 0.05
THRESHOLDS = [round(float(t), 2) for t in np.arange(SWEEP_MIN, 0.71, 0.05)]
SIZE_BINS = [0, 40, 60, 90, 140, 1e9]
HEAD_H = 1.62  # Indian adult mean head projection plane (m)
FUSE_RADIUS = 1.0
MATCH_RADIUS = 1.0
ASSOC_TOL = 0.4
REGION_PAD = 1.0
TUNE_RANGE = (636, 1234)
TEST_RANGE = (1236, 1634)
STRATEGIES = {
    "full @640": dict(use_full=True, use_tiles=False, imgsz_full=640),
    "full @1280": dict(use_full=True, use_tiles=False, imgsz_full=1280),
    "tiles only": dict(use_full=False, use_tiles=True),
    "full @1280 + tiles (default)": dict(),
}


def spread(items, n):
    items = list(items)
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return items
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, n).round()]


def pick_frames(ds, args):
    via = [set(ds.via_points(v).keys()) for v in ds.cameras]
    gt_ids = {int(f) for f in np.unique(ds.gt()[:, 0])} if len(ds.gt()) else set()
    ok = sorted(set.intersection(*via) & gt_ids)
    exists = lambda f: os.path.exists(os.path.join(ds.images_dir, "camera1", f"frame_{f:04d}.jpg"))
    ok = [f for f in ok if exists(f)]

    def parse(s):
        return [int(x) for x in s.split(",") if x.strip()]

    tune = parse(args.tune_frames) if args.tune_frames else spread([f for f in ok if TUNE_RANGE[0] <= f <= TUNE_RANGE[1]], args.n_tune)
    test = parse(args.test_frames) if args.test_frames else spread([f for f in ok if TEST_RANGE[0] <= f <= TEST_RANGE[1]], args.n_test)
    return tune, test, ok


def cfg_tag(cfg):
    s = (f"{os.path.splitext(os.path.basename(cfg.model))[0]}_f{int(cfg.use_full)}-{cfg.imgsz_full}"
         f"_t{int(cfg.use_tiles)}-{cfg.tile}-{cfg.tile_overlap}-{cfg.tile_imgsz}_c{cfg.conf}_h{cfg.min_box_h}")
    return s.replace(".", "p")


def ensure_cache_bundles(cache_dir: str = CACHE_DIR, bundle_paths=None) -> int:
    """Auto-extract downloaded Colab cache zip bundle(s) into `cache_dir` when missing .npz files."""
    os.makedirs(cache_dir, exist_ok=True)
    root_dir = os.path.dirname(os.path.abspath(__file__))
    if bundle_paths is None:
        candidates = []
        for d in (cache_dir, root_dir):
            if os.path.isdir(d):
                candidates.extend(sorted(glob.glob(os.path.join(d, "eval_cache*.zip"))))
        bundle_paths = candidates
    extracted = 0
    for zp in bundle_paths:
        if not zp or not os.path.isfile(zp):
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = os.path.basename(info.filename)
                if not name.endswith(".npz"):
                    continue
                dst = os.path.join(cache_dir, name)
                if not os.path.exists(dst):
                    with zf.open(info, "r") as src, open(dst, "wb") as out_f:
                        out_f.write(src.read())
                    extracted += 1
    if extracted:
        print(f"[cache] Extracted {extracted} cached detection files into {cache_dir}/", flush=True)
    return extracted


def detect_all(ds, cfg, frames, use_cache):
    if use_cache:
        ensure_cache_bundles(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag, det, out, times = cfg_tag(cfg), None, {}, []
    for fid in frames:
        imgs = None
        for v in ds.cameras:
            p = os.path.join(CACHE_DIR, f"{tag}_{fid}_{v}.npz")
            if use_cache and os.path.exists(p):
                d = np.load(p)
                out[(fid, v)] = (d["boxes"], d["scores"])
                continue
            det = det or PersonDetector(cfg)
            imgs = imgs or ds.load_frame_images(fid)
            t0 = time.time()
            b, s = det.detect(imgs[v], ds.roi.get(v))
            times.append(time.time() - t0)
            np.savez(p, boxes=b, scores=s)
            out[(fid, v)] = (b, s)
            print(f"  frame {fid} {v}: {len(b)} boxes ({times[-1]:.1f}s)", flush=True)
    return out, (float(np.mean(times)) if len(times) == len(frames) * len(ds.cameras) else None)


def label_geometry(cam, pts):
    n = len(pts)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    G, ok = cam.backproject_ground(pts, HEAD_H)
    xy = G[:, :2]
    feet, _ = cam.project(np.column_stack([xy, np.zeros(n)]), check_bounds=False)
    head, _ = cam.project(np.column_stack([xy, np.full(n, HEAD_H)]), check_bounds=False)
    h = feet[:, 1] - head[:, 1]
    d = np.hypot(xy[:, 0] - cam.center_m[0], xy[:, 1] - cam.center_m[1])
    bad = ~ok | ~np.isfinite(h) | (h <= 0) | (h > 1500)
    return np.where(bad, np.nan, h), np.where(bad, np.nan, d)


def build_labels(ds, frames):
    L = {}
    for fid in frames:
        for v, cam in ds.cameras.items():
            pts = ds.via_points(v).get(fid)
            pts = np.zeros((0, 2)) if pts is None else pts
            h, d = label_geometry(cam, pts)
            roi = ds.roi.get(v)
            if roi is None or not len(pts):
                inroi = np.ones(len(pts), bool)
            else:
                inroi = roi[np.clip(pts[:, 1].astype(int), 0, roi.shape[0] - 1),
                            np.clip(pts[:, 0].astype(int), 0, roi.shape[1] - 1)] > 0
            L[(fid, v)] = dict(pts=pts, h=h, d=d, inroi=inroi)
    return L


def image_metrics(dets, L, keys, t, detail=False):
    tp = fp = fn = 0
    rows = []
    for k in keys:
        b, s = dets[k]
        sel = s >= t
        bt, lab = b[sel], L[k]
        m = match_boxes_to_points(bt, lab["pts"])
        tp, fp, fn = tp + len(m), fp + len(bt) - len(m), fn + len(lab["pts"]) - len(m)
        if detail:
            hit = np.zeros(len(lab["pts"]), bool)
            for _, j in m:
                hit[j] = True
            rows.append((k, bt, m, hit))
    return (tp, fp, fn, rows) if detail else (tp, fp, fn)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def sweep(dets, L, keys):
    out = []
    for t in THRESHOLDS:
        tp, fp, fn = image_metrics(dets, L, keys, t)
        p, r, f1 = prf(tp, fp, fn)
        out.append(dict(conf=t, boxes=tp + fp, labels=tp + fn, tp=tp, fp=fp, fn=fn, p=p, r=r, f1=f1))
    return out


def average_precision(rows):
    pts = sorted((r["r"], r["p"]) for r in rows)
    if len(pts) < 2:
        return float("nan")
    R, P = np.array([x[0] for x in pts]), np.array([x[1] for x in pts])
    return float(np.sum(np.diff(R) * (P[1:] + P[:-1]) / 2.0) + R[0] * P[0])


def recall_by(values, hits, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.isfinite(values) & (values >= lo) & (values < hi)
        out.append((lo, hi, int(m.sum()), float(hits[m].mean()) if m.any() else float("nan")))
    return out


def collect_label_hits(dets, L, keys, t):
    _, _, _, rows = image_metrics(dets, L, keys, t, detail=True)
    H, D, hit, view, inroi = [], [], [], [], []
    for k, _, _, h in rows:
        H += list(L[k]["h"]); D += list(L[k]["d"]); hit += list(h); view += [k[1]] * len(h); inroi += list(L[k]["inroi"])
    return np.array(H), np.array(D), np.array(hit, bool), np.array(view), np.array(inroi, bool)


def near_miss_stats(rows, L, frac=0.75):
    near = total = 0
    for k, bt, m, hit in rows:
        matched = {i for i, _ in m}
        un = [i for i in range(len(bt)) if i not in matched]
        for j in np.flatnonzero(~hit):
            total += 1
            if un:
                u = bt[un]
                h = np.maximum(u[:, 3] - u[:, 1], 1.0)
                d = np.hypot(L[k]["pts"][j, 0] - (u[:, 0] + u[:, 2]) / 2, L[k]["pts"][j, 1] - (u[:, 1] + 0.2 * h)) / h
                near += int((d < frac).any())
    return near, total


def match_idx(pred, gt, radius):
    if len(pred) == 0 or len(gt) == 0:
        return set(), set(), []
    D = np.hypot(pred[:, None, 0] - gt[None, :, 0], pred[:, None, 1] - gt[None, :, 1])
    r, c = linear_sum_assignment(D)
    good = D[r, c] <= radius
    return set(c[good].tolist()), set(r[good].tolist()), D[r, c][good].tolist()


def visible_cams(ds, gt):
    n = np.zeros(len(gt), int)
    for v, cam in ds.cameras.items():
        uv0, ok0 = cam.project(np.column_stack([gt[:, :2], np.zeros(len(gt))]))
        _, okh = cam.project(np.column_stack([gt[:, :2], gt[:, 2]]))
        ok = ok0 & okh
        roi = ds.roi.get(v)
        if roi is not None and ok.any():
            u = np.clip(uv0[:, 0].astype(int), 0, roi.shape[1] - 1)
            w = np.clip(uv0[:, 1].astype(int), 0, roi.shape[0] - 1)
            ok &= roi[w, u] > 0
        n += ok
    return n


def gt_region(ds, pad=REGION_PAD):
    g = ds.gt()
    if not len(g):
        return None
    X, Y = groundplane_px_to_world_m(g[:, 2], g[:, 3])
    return (float(X.min()) - pad, float(X.max()) + pad, float(Y.min()) - pad, float(Y.max()) + pad)


def in_region(xy, reg):
    if reg is None or not len(xy):
        return np.ones(len(xy), bool)
    return (xy[:, 0] >= reg[0]) & (xy[:, 0] <= reg[1]) & (xy[:, 1] >= reg[2]) & (xy[:, 1] <= reg[3])


def box_top_pixels(b):
    if not len(b):
        return np.zeros((0, 2))
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 1]])


def ground_eval(ds, dets, frames, thr, mode, mvs=(1, 2), clip=True):
    res = {mv: dict(tp=0, fp=0, fn=0, d=[], err=[], gt=[], pred=[]) for mv in mvs}
    gt_vis = []
    reg = gt_region(ds) if clip else None
    for fid in frames:
        gt = ds.gt_points(fid)
        if not len(gt):
            continue
        if mode == "tri":
            uvs, scs = {}, {}
            for v in ds.cameras:
                b, s = dets[(fid, v)]
                sel = s >= thr
                uvs[v], scs[v] = box_top_pixels(b[sel]), s[sel]
            fused, nv, _, _ = fuse_pixels(ds.cameras, uvs, scs, ASSOC_TOL)
        else:
            per = {}
            for v, cam in ds.cameras.items():
                b, s = dets[(fid, v)]
                sel = s >= thr
                xy, ok = boxes_to_ground(cam, b[sel], mode, HEAD_H)
                per[v] = (xy[ok], s[sel][ok])
            fused, nv, _ = fuse_views(per, FUSE_RADIUS)
        keep = in_region(fused, reg)
        fused, nv = fused[keep], nv[keep]
        nc = visible_cams(ds, gt)
        for mv in mvs:
            pred = fused[nv >= mv]
            mg, _, d = match_idx(pred, gt[:, :2], MATCH_RADIUS)
            r = res[mv]
            r["tp"] += len(mg); r["fp"] += len(pred) - len(mg); r["fn"] += len(gt) - len(mg)
            r["d"] += d; r["err"].append(len(pred) - len(gt)); r["gt"].append(len(gt)); r["pred"].append(len(pred))
            if mv == 1:
                gt_vis += [(int(nc[i]), i in mg) for i in range(len(gt))]
    return res, gt_vis


def score_points(pred, gt):
    mg, _, d = match_idx(pred, gt, MATCH_RADIUS)
    return len(mg), len(pred) - len(mg), len(gt) - len(mg)


def oracle_report(ds, L, frames):
    reg = gt_region(ds)
    print(f"\nORACLE FUSION: ground-truth head labels used as detections (frames {frames}, match {MATCH_RADIUS} m)")
    print("  method              min_views | pred/frame  GT/frame |   TP   FP   FN   Prec   Rec")
    methods = [(f"radius {r} m", ("radius", r)) for r in (0.5, 1.0, 1.5, 2.0)] + [(f"triangulate {ASSOC_TOL} m", ("tri", ASSOC_TOL))]
    for name, (kind, par) in methods:
        acc = {1: np.zeros(5), 2: np.zeros(5)}
        for fid in frames:
            gt = ds.gt_points(fid)
            if not len(gt):
                continue
            if kind == "radius":
                per = {}
                for v, cam in ds.cameras.items():
                    G, ok = cam.backproject_ground(L[(fid, v)]["pts"], HEAD_H)
                    per[v] = (G[ok, :2], np.ones(int(ok.sum())))
                fused, nv, _ = fuse_views(per, par)
            else:
                uvs = {v: L[(fid, v)]["pts"] for v in ds.cameras}
                fused, nv, _, _ = fuse_pixels(ds.cameras, uvs, None, par)
            keep = in_region(fused, reg)
            fused, nv = fused[keep], nv[keep]
            for mv in (1, 2):
                p = fused[nv >= mv]
                tp, fp, fn = score_points(p, gt[:, :2])
                acc[mv] += np.array([len(p), len(gt), tp, fp, fn])
        for mv, a in acc.items():
            n = max(len(frames), 1)
            p, r, _ = prf(a[2], a[3], a[4])
            print(f"  {name:19s} {mv:9d} | {a[0] / n:10.1f} {a[1] / n:9.1f} | {int(a[2]):4d} {int(a[3]):4d} {int(a[4]):4d}  {p:.3f} {r:.3f}")


def reproj_report(ds, L, frames, gate=80.0):
    bands = [(0, 600), (600, 800), (800, 1000), (1000, 4000)]
    print(f"\nREPROJECTION CHECK: ground-truth 3D head points projected into each camera vs the image labels (frames {frames}, gate {gate:.0f} px)")
    print("  view | GT in image  matched  <=8 px | median err  p90 err | mean dx  mean dy | median err by image row: " + "  ".join(f"{a}-{b}" for a, b in bands))
    for v, cam in ds.cameras.items():
        errs, dxy, rows = [], [], []
        total = 0
        for fid in frames:
            gt = ds.gt_points(fid)
            if not len(gt):
                continue
            uv, ok = cam.project(gt)
            uv = uv[ok]
            total += len(uv)
            lab = np.asarray(L[(fid, v)]["pts"], float).reshape(-1, 2)
            if not len(uv) or not len(lab):
                continue
            D = np.hypot(uv[:, None, 0] - lab[None, :, 0], uv[:, None, 1] - lab[None, :, 1])
            a, b = linear_sum_assignment(D)
            good = D[a, b] <= gate
            errs += list(D[a, b][good])
            dxy += list((lab[b[good]] - uv[a[good]]))
            rows += list(uv[a[good], 1])
        errs, rows = np.array(errs), np.array(rows)
        dxy = np.array(dxy).reshape(-1, 2)
        if not len(errs):
            print(f"  {v:5s}| no matches")
            continue
        band_txt = "  ".join(
            (f"{np.median(errs[(rows >= a) & (rows < b)]):7.1f}" if ((rows >= a) & (rows < b)).sum() > 5 else "      -")
            for a, b in bands)
        print(f"  {v:5s}| {total:11d} {len(errs) / max(total, 1):8.1%} {(errs <= 8).sum() / max(total, 1):7.1%} | {np.median(errs):10.1f} {np.percentile(errs, 90):8.1f} | "
              f"{dxy[:, 0].mean():+7.1f} {dxy[:, 1].mean():+8.1f} | {band_txt}")


def block_counts(d, grid, size_m):
    b = int(round(size_m / grid.cell))
    ny, nx = d.shape
    d = d[:ny // b * b, :nx // b * b]
    return d.reshape(ny // b, b, nx // b, b).sum(axis=(1, 3)) * grid.cell ** 2


def density_report(ds, dets, tune, test, thr, out_dir):
    grid = GroundGrid()
    reg = gt_region(ds)
    cell2 = grid.cell ** 2
    modes = {"head": ("top", HEAD_H), "mid": ("mid", 0.85), "feet": ("bottom", 0.0)}
    sigmas = (0.6, 1.0, 1.5, 2.0)
    views = list(ds.cameras)
    cache = {}

    def pts(fid, v, mode):
        key = (fid, v, mode)
        if key not in cache:
            b, s_ = dets[(fid, v)]
            b = b[s_ >= thr]
            if not len(b):
                cache[key] = np.zeros((0, 2))
            else:
                which, z = modes[mode]
                y = b[:, 1] if which == "top" else (b[:, 3] if which == "bottom" else (b[:, 1] + b[:, 3]) / 2)
                p, ok = ds.cameras[v].backproject_ground(np.column_stack([(b[:, 0] + b[:, 2]) / 2, y]), z)
                xy = p[:, :2][ok]
                cache[key] = xy[in_region(xy, reg)]
        return cache[key]

    scale = {}
    for mode in modes:
        for v in views:
            g = sum(len(ds.gt_points(f)) for f in tune)
            p = sum(len(pts(f, v, mode)) for f in tune)
            scale[(mode, v)] = g / p if p and g else 1.0

    xs = grid.x_min + (np.arange(grid.shape[1]) + 0.5) * grid.cell
    ys = grid.y_min + (np.arange(grid.shape[0]) + 0.5) * grid.cell
    mask = ((ys[:, None] >= reg[2]) & (ys[:, None] <= reg[3]) & (xs[None, :] >= reg[0]) & (xs[None, :] <= reg[1])).astype(np.float32)
    gt_maps = {(f, sg): ground_density(ds.gt_points(f)[:, :2], grid, sg) for f in test for sg in sigmas}
    gtc = float(np.mean([len(ds.gt_points(f)) for f in test]))

    def maps_for(mode, sg, source, f):
        vm = {v: ground_density(pts(f, v, mode), grid, sg) for v in views}
        if source in views:
            return vm[source]
        if source == "avg3":
            return sum(vm.values()) / len(views)
        return sum(scale[(mode, v)] * vm[v] for v in views) / len(views)

    def score(mode, sg, source):
        bias, e5, e10, P, G = [], [], [], [], []
        for f in test:
            p, g = maps_for(mode, sg, source, f), gt_maps[(f, sg)]
            bias.append((p.sum() - g.sum()) * cell2)
            b5p, b5g = block_counts(p, grid, 5), block_counts(g, grid, 5)
            e5.append(0.5 * np.abs(b5p - b5g).sum())
            e10.append(0.5 * np.abs(block_counts(p, grid, 10) - block_counts(g, grid, 10)).sum())
            P.append(b5p.ravel())
            G.append(b5g.ravel())
        corr = float(np.corrcoef(np.concatenate(P), np.concatenate(G))[0, 1])
        return float(np.mean(bias)), float(np.mean(e5)), float(np.mean(e10)), corr

    def line(label, r):
        b, e5, e10, c = r
        return f"{label} | {b:+6.1f} ({b / gtc:+5.0%}) | {e5:5.1f} ({e5 / gtc:4.0%})  corr {c:.2f} | {e10:5.1f} ({e10 / gtc:4.0%})"

    cams_model = next(iter(ds.cameras.values())).dist_model if hasattr(next(iter(ds.cameras.values())), "dist_model") else "n/a"
    print(f"\nGROUND-PLANE DENSITY MAPS from per-view detections (conf {thr}, test frames {test}, camera distortion model: {cams_model})")
    print(f"  average ground-truth count per frame: {gtc:.1f}. Each person is splatted as a Gaussian; per-view maps are averaged, so nobody has to be matched across cameras.")
    print("  block error = people sitting in the wrong block (half the summed absolute difference of block counts); lower is better; corr = correlation of 5 m block counts")
    print(f"  {'mode':5s} {'source':14s} | count bias per frame | 5 m block error        | 10 m block error   (kernel sigma 1.0 m)")
    results = {}
    for mode in modes:
        for source in views + ["avg3", "avg3_calibrated"]:
            r = score(mode, 1.0, source)
            results[(mode, 1.0, source)] = r
            print("  " + line(f"{mode:5s} {source:14s}", r))
    print("\n  averaged map (avg3) for different kernel widths:")
    print(f"  {'mode':5s} {'sigma':14s} | count bias per frame | 5 m block error        | 10 m block error")
    for mode in modes:
        for sg in sigmas:
            r = score(mode, sg, "avg3")
            results[(mode, sg, "avg3")] = r
            print("  " + line(f"{mode:5s} {sg:<14.1f}", r))
    uni = []
    for f in test:
        p = maps_for("head", 1.0, "avg3", f)
        u = mask * (p.sum() * cell2 / (mask.sum() * cell2))
        uni.append(0.5 * np.abs(block_counts(u, grid, 5) - block_counts(gt_maps[(f, 1.0)], grid, 5)).sum())
    print(f"  reference: spreading the same total evenly over the street gives a 5 m block error of {np.mean(uni):.1f} ({np.mean(uni) / gtc:.0%})")
    best = min(((k, v) for k, v in results.items() if k[2] in ("avg3", "avg3_calibrated")), key=lambda kv: kv[1][1])
    print(f"  best averaged map by 5 m block error: mode {best[0][0]}, sigma {best[0][1]}, {best[0][2]} -> {best[1][1]:.1f} people ({best[1][1] / gtc:.0%})")

    os.makedirs(out_dir, exist_ok=True)
    for f in test[:2]:
        fig, axes = plt.subplots(len(modes), len(views) + 2, figsize=(4 * (len(views) + 2), 3.6 * len(modes)))
        ext = (grid.x_min, grid.x_max, grid.y_max, grid.y_min)
        for i, mode in enumerate(modes):
            panels = [("ground truth", gt_maps[(f, 1.0)])] + [(v, maps_for(mode, 1.0, v, f)) for v in views] + [("average", maps_for(mode, 1.0, "avg3", f))]
            vmax = max(float(p.max()) for _, p in panels)
            for j, (name, p) in enumerate(panels):
                ax = axes[i, j]
                ax.imshow(p, extent=ext, vmin=0, vmax=vmax, cmap="magma")
                ax.set_title(f"{mode}: {name} ({p.sum() * cell2:.0f})", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"density_{f}.png"), dpi=90)
        plt.close(fig)
    print(f"  pictures saved to {out_dir}/density_<frame>.png (rows: head / mid / feet projection; columns: ground truth, each camera, average)")


LOS_EDGES = [0.31, 0.43, 0.72, 1.08, 2.17]
LOS_LETTERS = "ABCDEF"
OCCUPIED = 0.05


def los_letter(d):
    return LOS_LETTERS[int(np.searchsorted(LOS_EDGES, d, side="right"))]


def heatmap_report(ds, dets, tune, test, thr, out_dir, mode="auto", point="mid", abs_max=1.0, n_frames=2, sigma=1.0):
    from matplotlib import cm, colors
    import matplotlib.patches as mpatches
    grid = GroundGrid()
    reg = gt_region(ds)
    cell2 = grid.cell ** 2
    ny, nx = grid.shape
    which, z = {"head": ("top", HEAD_H), "mid": ("mid", 0.85), "feet": ("bottom", 0.0)}[point]
    views = list(ds.cameras)
    xs = grid.x_min + (np.arange(nx) + 0.5) * grid.cell
    ys = grid.y_min + (np.arange(ny) + 0.5) * grid.cell
    mask = (ys[:, None] >= reg[2]) & (ys[:, None] <= reg[3]) & (xs[None, :] >= reg[0]) & (xs[None, :] <= reg[1])
    area = mask.sum() * cell2
    ext = (grid.x_min, grid.x_max, grid.y_max, grid.y_min)
    cmap_abs = plt.get_cmap("turbo")
    rel_cols = [plt.get_cmap("YlOrRd")(x) for x in (0.12, 0.32, 0.52, 0.74, 0.96)]
    rel_edges = [0.5, 0.75, 0.9, 0.97]
    rel_names = ["lowest 50% of occupied area", "next 25%", "next 15%", "next 7%", "hottest 3%"]

    def view_pts(fid, v):
        b, s_ = dets[(fid, v)]
        b = b[s_ >= thr]
        if not len(b):
            return np.zeros((0, 2))
        y = b[:, 1] if which == "top" else (b[:, 3] if which == "bottom" else (b[:, 1] + b[:, 3]) / 2)
        p, ok = ds.cameras[v].backproject_ground(np.column_stack([(b[:, 0] + b[:, 2]) / 2, y]), z)
        xy = p[:, :2][ok]
        return xy[in_region(xy, reg)]

    scale = {}
    for v in views:
        g = sum(len(ds.gt_points(f)) for f in tune)
        p = sum(len(view_pts(f, v)) for f in tune)
        scale[v] = g / p if p and g else 1.0
    print(f"\nCROWD DENSITY HEATMAPS (people per m2) | projection point: {point} | kernel: each person spread over about a 2 m radius (sigma {sigma} m) | mode request: {mode}")
    print("  per-camera count correction (fitted on tune frames): " + ", ".join(f"{v} x{scale[v]:.2f}" for v in views))
    print("  reference levels (Fruin walkway level of service, people/m2): A <0.31 | B 0.31-0.43 | C 0.43-0.72 | D 0.72-1.08 | E 1.08-2.17 | F >2.17")
    print("  auto rule: if the busiest 10% of occupied area (p90) reaches 0.72 people/m2 (level D) the scene counts as crowded and the relative colour scale is used; otherwise the absolute scale.")

    def stats(d):
        occ = mask & (d >= OCCUPIED)
        vals = d[occ]
        out = dict(count=float((d * mask).sum() * cell2), occ_area=float(occ.sum() * cell2),
                   mean=float(vals.mean()) if vals.size else 0.0, p90=float(np.percentile(vals, 90)) if vals.size else 0.0,
                   peak=float((d * mask).max()))
        edges = [OCCUPIED] + LOS_EDGES + [1e9]
        out["shares"] = [float(((vals >= edges[i]) & (vals < edges[i + 1])).mean()) if vals.size else 0.0 for i in range(6)]
        return out

    def colorize(d, m, valid, alpha, ref):
        rgba = np.zeros(d.shape + (4,), np.float32)
        if m == "absolute":
            rgba[...] = cmap_abs(np.clip(d / abs_max, 0, 1))
            rgba[..., 3] = np.where(valid & (d >= 0.02), alpha, 0.0)
        else:
            occ = valid & (d >= OCCUPIED)
            if ref.size:
                r = np.searchsorted(ref, d, side="right") / ref.size
                band = np.digitize(r, rel_edges)
                for k in range(5):
                    rgba[band == k] = rel_cols[k]
            rgba[..., 3] = np.where(occ, alpha, 0.0)
        return rgba

    def ref_of(d):
        return np.sort(d[mask & (d >= OCCUPIED)])

    def overlay_samples(cam, dmap, stride=8):
        uu, vv = np.meshgrid(np.arange(0, cam.img_w, stride) + stride / 2, np.arange(0, cam.img_h, stride) + stride / 2)
        uv = np.column_stack([uu.ravel(), vv.ravel()])
        G, ok = cam.backproject_ground(uv, 0.0)
        with np.errstate(all="ignore"):
            ix = np.floor((G[:, 0] - grid.x_min) / grid.cell)
            iy = np.floor((G[:, 1] - grid.y_min) / grid.cell)
        inb = ok & np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix = np.where(inb, ix, 0).astype(int)
        iy = np.where(inb, iy, 0).astype(int)
        inb &= mask[iy, ix]
        d = np.where(inb, dmap[iy, ix], 0.0)
        return d.reshape(uu.shape), inb.reshape(uu.shape)

    os.makedirs(out_dir, exist_ok=True)
    for f in test[:n_frames]:
        vm = {v: scale[v] * ground_density(view_pts(f, v), grid, sigma) for v in views}
        fused = sum(vm.values()) / len(views)
        gtm = ground_density(ds.gt_points(f)[:, :2], grid, sigma)
        st = {v: stats(vm[v]) for v in views}
        st["fused"] = stats(fused)
        st["ground truth"] = stats(gtm)
        crowded = st["fused"]["p90"] >= 0.72
        chosen = mode if mode != "auto" else ("relative" if crowded else "absolute")
        print(f"\n  frame {f}: fused p90 of occupied area {st['fused']['p90']:.2f} people/m2 (level {los_letter(st['fused']['p90'])}) -> {'crowded' if crowded else 'not crowded'} -> colour scale used for the final picture: {chosen}")
        print("    map            people | occupied area m2 | mean   p90   peak (people/m2) | share of occupied area per level A / B / C / D / E / F")
        for name in views + ["fused", "ground truth"]:
            r = st[name]
            print(f"    {name:13s} {r['count']:7.1f} | {r['occ_area']:8.0f} of {area:.0f}  | {r['mean']:.2f}  {r['p90']:.2f}  {r['peak']:.2f}  | " + " / ".join(f"{x:.0%}" for x in r["shares"]))

        imgs = {}
        try:
            imgs = ds.load_frame_images(f)
        except Exception:
            imgs = {}
        fig, axes = plt.subplots(3, 5, figsize=(23, 12.5))
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        for j, v in enumerate(views):
            ax = axes[0, j]
            if v in imgs:
                im = cv2.resize(imgs[v], (imgs[v].shape[1] // 4, imgs[v].shape[0] // 4))
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                d, valid = overlay_samples(ds.cameras[v], vm[v])
                rgba = colorize(d, chosen, valid, 0.6, ref_of(vm[v]))
                ax.imshow(rgba, extent=(0, im.shape[1], im.shape[0], 0), interpolation="nearest")
            ax.set_title(f"{v} camera view, own heatmap ({chosen} scale)", fontsize=10)
        for row, m in ((1, "absolute"), (2, "relative")):
            for j, (name, d) in enumerate([(v, vm[v]) for v in views] + [("fused (average of 3)", fused), ("ground truth", gtm)]):
                ax = axes[row, j]
                ax.set_facecolor("#1b1b1b")
                ax.imshow(colorize(d, m, mask, 0.95, ref_of(d)), extent=ext, interpolation="nearest")
                ax.set_title(f"ground plane, {m}: {name}\n{st['fused' if 'fused' in name else ('ground truth' if name == 'ground truth' else name)]['count']:.0f} people, p90 {st['fused' if 'fused' in name else ('ground truth' if name == 'ground truth' else name)]['p90']:.2f}/m2", fontsize=9)
        axl = axes[0, 3]
        axl.axis("off")
        if chosen == "absolute":
            sm = cm.ScalarMappable(norm=colors.Normalize(0, abs_max), cmap=cmap_abs)
            cb = fig.colorbar(sm, ax=axl, fraction=0.3, shrink=0.8, pad=0.0)
            ticks = [0.0] + [e for e in LOS_EDGES if e <= abs_max] + [abs_max]
            cb.set_ticks(ticks)
            cb.set_ticklabels(["0"] + [f"{e:.2f}  ({LOS_LETTERS[i]}|{LOS_LETTERS[i + 1]})" for i, e in enumerate(LOS_EDGES) if e <= abs_max] + [f">= {abs_max:.2f}"][:1])
            cb.set_label("people per m2 (absolute)")
        else:
            ref = ref_of(fused)
            handles = []
            for k in range(5):
                lo = ref[int(rel_edges[k - 1] * ref.size)] if k > 0 and ref.size else 0.0
                handles.append(mpatches.Patch(color=rel_cols[k], label=f"{rel_names[k]}" + (f"  (>= {lo:.2f}/m2)" if k > 0 else "")))
            axl.legend(handles=handles, loc="center", fontsize=10, title="relative scale: where it is busier than elsewhere in this frame")
        axes[0, 4].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"heatmap_{f}.png"), dpi=80)
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(9, 8))
        ax2.set_facecolor("#1b1b1b")
        ax2.imshow(colorize(fused, chosen, mask, 0.95, ref_of(fused)), extent=ext, interpolation="bilinear")
        ax2.set_xlabel("x (m)")
        ax2.set_ylabel("y (m)")
        ax2.set_title(f"frame {f}: fused crowd density, {chosen} scale | {st['fused']['count']:.0f} people | busiest 10%: {st['fused']['p90']:.2f}/m2 (level {los_letter(st['fused']['p90'])}), peak {st['fused']['peak']:.2f}/m2", fontsize=10)
        if chosen == "absolute":
            sm = cm.ScalarMappable(norm=colors.Normalize(0, abs_max), cmap=cmap_abs)
            cb = fig2.colorbar(sm, ax=ax2, fraction=0.046, pad=0.02)
            cb.set_label("people per m2")
            cb.set_ticks([0.0] + [e for e in LOS_EDGES if e <= abs_max] + [abs_max])
        else:
            ref = ref_of(fused)
            hs = [mpatches.Patch(color=rel_cols[k], label=rel_names[k] + (f" (>= {ref[int(rel_edges[k - 1] * ref.size)]:.2f}/m2)" if k > 0 and ref.size else "")) for k in range(5)]
            ax2.legend(handles=hs, loc="lower right", fontsize=8)
        fig2.tight_layout()
        fig2.savefig(os.path.join(out_dir, f"heatmap_final_{f}.png"), dpi=100)
        plt.close(fig2)
    print(f"\n  pictures saved to {out_dir}/heatmap_<frame>.png (rows: camera views with their own heatmap; ground plane absolute scale; ground plane relative scale) and heatmap_final_<frame>.png (fused map, chosen scale)")


def epipolar_report(ds, L, frames, tol=8.0):
    hs = np.linspace(1.3, 2.1, 17)
    variants = [("as loaded", dict(ds.cameras))]
    if all(hasattr(c, "dist_model") for c in ds.cameras.values()):
        variants = [(m, {v: replace(c, dist_model=m) for v, c in ds.cameras.items()}) for m in ("tsai", "quartic", "official")]
    print(f"\nEPIPOLAR CONSISTENCY (labels only, no ground truth): for each label in view A, is there a label in view B within {tol:.0f} px of its line of sight (heads 1.3-2.1 m)?")
    print("  distortion model: tsai = kappa1 only (official Image2World) | quartic = kappa1 r^2 + kappa2 r^4 | official = official World2Image and its exact inverse")
    print("  model        A -> B   | partner within 8 px | within 20 px | chance level (labels from another frame, 8 px)")
    for name, cams in variants:
        for a in cams:
            for b in cams:
                if a == b:
                    continue
                hit8 = hit20 = chance = total = 0
                for i, fid in enumerate(frames):
                    la = np.asarray(L[(fid, a)]["pts"], float).reshape(-1, 2)
                    lb = np.asarray(L[(fid, b)]["pts"], float).reshape(-1, 2)
                    lo = np.asarray(L[(frames[(i + 1) % len(frames)], b)]["pts"], float).reshape(-1, 2)
                    if not len(la) or not len(lb):
                        continue
                    samples = []
                    for h in hs:
                        G, ok = cams[a].backproject_ground(la, h)
                        uv, vb = cams[b].project(G, check_bounds=False)
                        uv = np.where((ok & vb)[:, None], uv, 1e9)
                        samples.append(uv)
                    S = np.stack(samples, axis=1)

                    def best(lab):
                        if not len(lab):
                            return np.full(len(la), np.inf)
                        D = np.hypot(S[:, :, None, 0] - lab[None, None, :, 0], S[:, :, None, 1] - lab[None, None, :, 1])
                        return D.min(axis=(1, 2))

                    d = best(lb)
                    hit8 += int((d <= 8).sum())
                    hit20 += int((d <= 20).sum())
                    chance += int((best(lo) <= 8).sum())
                    total += len(la)
                print(f"  {name:11s} {a}->{b} | {hit8 / max(total, 1):18.1%} | {hit20 / max(total, 1):11.1%} | {chance / max(total, 1):.1%}")


def offset_report(ds, L, frames, radius=120.0, bin_px=4.0, near_px=8.0):
    rows_b = [(0, 700), (700, 900), (900, 1520)]
    cols_b = [(0, 900), (900, 1800), (1800, 2704)]
    nb = int(2 * radius / bin_px)
    print(f"\nOFFSET PATTERN: where do the labels sit relative to the projected ground-truth heads? (frames {frames})")
    print("  each cell: dominant offset dx,dy in px (label minus projection) | share of GT heads with a label within 8 px of that offset | share within 8 px with no offset")
    for v, cam in ds.cameras.items():
        recs = []
        for fid in frames:
            gt = ds.gt_points(fid)
            lab = np.asarray(L[(fid, v)]["pts"], float).reshape(-1, 2)
            if not len(gt) or not len(lab):
                continue
            uv, ok = cam.project(gt)
            for p in uv[ok]:
                d = lab - p
                recs.append((p[0], p[1], d[np.hypot(d[:, 0], d[:, 1]) <= radius + near_px]))
        print(f"  {v}")
        print("    image row \\ column " + "".join(f"{f'{a}-{b}':>30s}" for a, b in cols_b))
        for ra, rb in rows_b:
            cells = []
            for ca, cb in cols_b:
                sel = [r for r in recs if ra <= r[1] < rb and ca <= r[0] < cb]
                if len(sel) < 15:
                    cells.append(f"{'(few points)':>30s}")
                    continue
                allv = np.concatenate([r[2] for r in sel]) if any(len(r[2]) for r in sel) else np.zeros((0, 2))
                if not len(allv):
                    cells.append(f"{'(no labels)':>30s}")
                    continue
                H, xe, ye = np.histogram2d(allv[:, 0], allv[:, 1], bins=nb, range=[[-radius, radius], [-radius, radius]])
                Hs = H.copy()
                Hs[1:-1, 1:-1] = sum(H[1 + i:H.shape[0] - 1 + i, 1 + j:H.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
                i, j = np.unravel_index(np.argmax(Hs), Hs.shape)
                pk = np.array([(xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2])
                hit_pk = np.mean([bool(len(r[2]) and (np.hypot(r[2][:, 0] - pk[0], r[2][:, 1] - pk[1]) <= near_px).any()) for r in sel])
                hit_0 = np.mean([bool(len(r[2]) and (np.hypot(r[2][:, 0], r[2][:, 1]) <= near_px).any()) for r in sel])
                cells.append(f"{f'{pk[0]:+.0f},{pk[1]:+.0f} | {hit_pk:.0%} | {hit_0:.0%} (n={len(sel)})':>30s}")
            print(f"    {ra:4d}-{rb:<4d}" + " " * 9 + "".join(cells))


def refit_cameras(ds, L, tune, test, frames, views):
    print(f"\nCAMERA REFIT: fitting {', '.join(views)} on tune frames {tune} (ground-truth 3D head points vs image labels), checking on test frames")
    reproj_report(ds, L, test)
    saved = {}
    for v in views:
        cam = ds.cameras[v]
        world = [ds.gt_points(f) for f in tune]
        labels = [L[(f, v)]["pts"] for f in tune]
        new, info = refine_camera(cam, world, labels)
        th = info["params"]
        print(f"  {v}: {info['pairs']} pairs used | rotation {np.degrees(th[:3]).round(2)} deg | shift {th[3:6].round(0)} mm | focal x{np.exp(th[6]):.4f} | kappa {th[7]:+.4f}")
        ds.cameras[v] = new
        saved[v] = dict(R=new.R.tolist(), t=new.t.tolist(), focal=float(new.focal), kappa1=float(new.kappa1), cx=float(new.cx), cy=float(new.cy))
    L = build_labels(ds, frames)
    print("AFTER REFIT:")
    reproj_report(ds, L, test)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "camera_refit.json"), "w") as f:
        json.dump(saved, f, indent=1)
    print(f"  refined camera parameters saved to {OUT_DIR}/camera_refit.json")
    return L


def fmt_pct(x):
    return "  n/a" if x != x else f"{100 * x:5.1f}%"


def print_sweep(title, rows, mark=None):
    print(f"\n{title}\n conf   boxes  labels    TP    FP    FN   Prec   Rec    F1")
    for r in rows:
        star = "  <-- chosen" if mark is not None and abs(r["conf"] - mark) < 1e-9 else ""
        print(f" {r['conf']:4.2f}  {r['boxes']:6d} {r['labels']:7d} {r['tp']:5d} {r['fp']:5d} {r['fn']:5d}  "
              f"{r['p']:.3f} {r['r']:.3f} {r['f1']:.3f}{star}")


def save_error_overlays(ds, dets, L, frames, thr, out_dir, limit):
    os.makedirs(out_dir, exist_ok=True)
    for fid in frames[:limit]:
        imgs = ds.load_frame_images(fid)
        for v, img in imgs.items():
            k = (fid, v)
            _, _, _, rows = image_metrics(dets, L, [k], thr, detail=True)
            _, bt, m, hit = rows[0]
            matched_b = {i for i, _ in m}
            out = img.copy()
            for i, (x0, y0, x1, y1) in enumerate(bt):
                col = (0, 200, 0) if i in matched_b else (0, 0, 255)
                cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), col, 3)
            for j, (x, y) in enumerate(L[k]["pts"]):
                if not hit[j]:
                    cv2.circle(out, (int(x), int(y)), 16, (0, 255, 255), 4)
            cv2.putText(out, f"green=TP red=FP yellow circle=missed label | {v} frame {fid} conf>={thr}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
            cv2.imwrite(os.path.join(out_dir, f"errors_{fid}_{v}.jpg"), cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def plot_summary(path, tune_sw, test_sw, thr, size_tbl, gt_counts, view_tbl, dist_tbl, split):
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    a = ax[0, 0]
    for sw, name, ls in ((tune_sw, "tune", "--"), (test_sw, "test", "-")):
        if sw:
            a.plot([r["r"] for r in sw], [r["p"] for r in sw], ls, marker="o", ms=3, label=f"{name} (AP~{average_precision(sw):.2f})")
    a.set_xlabel("recall"); a.set_ylabel("precision"); a.set_title("Precision-recall (image space)"); allr = [r["r"] for sw in (tune_sw, test_sw) for r in sw] or [0.0]
    allp = [r["p"] for sw in (tune_sw, test_sw) for r in sw] or [0.0]
    a.set_xlim(max(0.0, min(allr) - 0.08), 1.01); a.set_ylim(max(0.0, min(allp) - 0.08), 1.01); a.legend(); a.grid(alpha=0.3)
    a = ax[0, 1]
    sw = test_sw or tune_sw
    for key, lab in (("p", "precision"), ("r", "recall"), ("f1", "F1")):
        a.plot([r["conf"] for r in sw], [r[key] for r in sw], marker="o", ms=3, label=lab)
    a.axvline(thr, color="k", ls=":", label=f"chosen {thr}")
    a.set_xlabel("confidence threshold"); a.set_title("Metrics vs confidence"); a.legend(); a.grid(alpha=0.3)
    a = ax[0, 2]
    labels = [f"{lo:.0f}-{hi:.0f}" if hi < 1e8 else f">{lo:.0f}" for lo, hi, _, _ in size_tbl]
    a.bar(labels, [0 if r != r else r for _, _, _, r in size_tbl], color="#3b7dd8")
    for i, (_, _, n, r) in enumerate(size_tbl):
        a.text(i, (0 if r != r else r) + 0.02, f"n={n}", ha="center", fontsize=8)
    a.set_ylim(0, 1.12); a.set_xlabel("expected person height in image (px)"); a.set_ylabel("recall"); a.set_title(f"Recall by apparent size ({split})")
    a = ax[1, 0]
    for mv, c in ((1, "#d83b3b"), (2, "#3b9d3b")):
        if mv in gt_counts and gt_counts[mv][0]:
            g, p = np.array(gt_counts[mv][0]), np.array(gt_counts[mv][1])
            a.scatter(g, p, c=c, label=f"min_views={mv}", alpha=0.8)
    allv = [x for mv in gt_counts for x in gt_counts[mv][0] + gt_counts[mv][1]]
    if allv:
        lim = [min(allv) - 2, max(allv) + 2]
        a.plot(lim, lim, "k--", lw=1)
    a.set_xlabel("ground-truth count"); a.set_ylabel("predicted count"); a.set_title("Count per frame (ground plane)"); a.legend(); a.grid(alpha=0.3)
    a = ax[1, 1]
    a.bar([str(k) for k, _, _ in view_tbl], [0 if r != r else r for _, _, r in view_tbl], color="#8a4fd8")
    for i, (_, n, r) in enumerate(view_tbl):
        a.text(i, (0 if r != r else r) + 0.02, f"n={n}", ha="center", fontsize=8)
    a.set_ylim(0, 1.12); a.set_xlabel("cameras that can see the person"); a.set_ylabel("ground-plane recall"); a.set_title(f"Recall vs camera coverage ({split})")
    a = ax[1, 2]
    dl = [f"{lo:.0f}-{hi:.0f}" if hi < 1e8 else f">{lo:.0f}" for lo, hi, _, _ in dist_tbl]
    a.bar(dl, [0 if r != r else r for _, _, _, r in dist_tbl], color="#d8943b")
    for i, (_, _, n, r) in enumerate(dist_tbl):
        a.text(i, (0 if r != r else r) + 0.02, f"n={n}", ha="center", fontsize=8)
    a.set_ylim(0, 1.12); a.set_xlabel("distance from camera (m)"); a.set_ylabel("recall"); a.set_title(f"Recall by distance ({split})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def compare_strategies(ds, base, frames, L, use_cache):
    keys = [(f, v) for f in frames for v in ds.cameras]
    rows = []
    print("\n" + "=" * 78 + "\nSTRATEGY COMPARISON (all selected frames, best-F1 threshold per strategy)\n" + "=" * 78)
    for name, over in STRATEGIES.items():
        cfg = YoloConfig(**{**base, **over, "conf": SWEEP_MIN})
        dets, sec = detect_all(ds, cfg, frames, use_cache)
        sw = sweep(dets, L, keys)
        best = max(sw, key=lambda r: r["f1"])
        H, _, hit, _, _ = collect_label_hits(dets, L, keys, best["conf"])
        small = hit[np.isfinite(H) & (H < 60)]
        rows.append((name, best["conf"], best["p"], best["r"], best["f1"], float(small.mean()) if len(small) else float("nan"), sec))
    print(f"{'strategy':30s} {'conf':>5s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'recall<60px':>12s} {'s/view':>13s}")
    for n, c, p, r, f1, sm, sec in rows:
        print(f"{n:30s} {c:5.2f} {p:6.3f} {r:6.3f} {f1:6.3f} {fmt_pct(sm):>12s} {('n/a (cached)' if sec is None else f'{sec:5.1f}'):>13s}")
    write_csv(os.path.join(OUT_DIR, "strategy_comparison.csv"), ["strategy", "conf", "precision", "recall", "f1", "recall_under_60px", "sec_per_view"], rows)


# ======================= COUNTING-ACCURACY EXPERIMENTS (--count-exp) =======================
# Objective everywhere: ground-plane count MAE (|predicted count - GT count| per frame, same GT-region crop as the
# rest of this script). Every choice is made on TUNE frames only; TEST frames are only ever evaluated for reporting.
COUNT_MVS = (1, 2, 3)
FUSE_RADII = (0.5, 0.75, 1.0, 1.5)
PROJECTIONS = ("head", "mid", "feet")


@dataclass(frozen=True)
class CountCfg:
    thr: tuple                      # confidence threshold per camera, in ds.cameras order
    proj: str = "head"              # head | mid | feet (ignored by fusion="tri", which uses the box top pixel)
    fusion: str = "greedy"          # greedy (fuse_views) | global (fuse_views_global) | tri (fuse_pixels)
    radius: float = FUSE_RADIUS     # metres (greedy/global) or triangulation tolerance (tri)
    on: tuple = (1, 1, 1)           # 1 = this camera contributes detections

    def describe(self, names):
        thr = "/".join(f"{n}:{t:.2f}" if o else f"{n}:off" for n, t, o in zip(names, self.thr, self.on))
        return f"proj={self.proj} fusion={self.fusion} r={self.radius} thr[{thr}]"


def build_proj_cache(ds, dets, frames):
    """Project every cached box (conf >= SWEEP_MIN) once per frame/view/projection, so a threshold change is only a mask."""
    pc = {}
    for fid in frames:
        for v, cam in ds.cameras.items():
            b, s = dets[(fid, v)]
            for m in PROJECTIONS:
                xy, ok = boxes_to_ground(cam, b, m, HEAD_H)
                pc[(fid, v, m)] = (xy, ok, s)
            pc[(fid, v, "tri")] = (box_top_pixels(b), np.ones(len(b), bool), s)
    return pc


def build_cov_cache(ds, dets, frames):
    """Cache per-box ground positions + covariance ellipses. Requires geometry_cov."""
    if not _COV_AVAILABLE:
        return {}
    cc = {}
    for fid in frames:
        for v, cam in ds.cameras.items():
            b, s = dets[(fid, v)]
            xy, Sigma, valid = ground_covariance(cam, b, Z0=HEAD_H)
            cc[(fid, v)] = (xy, Sigma, s, valid)
    return cc


def fused_points(ds, pc, fid, cfg, reg, memo):
    key = (fid, cfg)
    if key in memo:
        return memo[key]
    act = [(v, t) for v, t, o in zip(ds.cameras, cfg.thr, cfg.on) if o]
    if cfg.fusion == "tri":
        uvs, scs = {}, {}
        for v, t in act:
            uv, _, s = pc[(fid, v, "tri")]
            sel = s >= t
            uvs[v], scs[v] = uv[sel], s[sel]
        fused, nv, _, _ = fuse_pixels({v: ds.cameras[v] for v, _ in act}, uvs, scs, cfg.radius)
    elif cfg.fusion == "cov":
        thr_dict = {v: t for v, t in act}
        return fused_points_cov(ds, pc["cov_cache"], fid, thr_dict, reg, memo)
    else:
        per = {}
        for v, t in act:
            xy, ok, s = pc[(fid, v, cfg.proj)]
            sel = (s >= t) & ok
            per[v] = (xy[sel], s[sel])
        fused, nv, _ = (fuse_views_global if cfg.fusion == "global" else fuse_views)(per, cfg.radius)
    keep = in_region(fused, reg)
    memo[key] = (fused[keep], nv[keep])
    return memo[key]


def fused_points_cov(ds, cc, fid, thr_dict, reg, memo):
    """Like fused_points but uses Mahalanobis-gated precision-weighted fusion."""
    key = ("cov", fid, tuple(sorted(thr_dict.items())))
    if key in memo:
        return memo[key]
    per = {}
    for v in ds.cameras:
        if v not in thr_dict or thr_dict[v] is None:
            continue
        xy, Sigma, s, valid = cc[(fid, v)]
        sel = (s >= thr_dict[v]) & valid
        per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
    if not per:
        memo[key] = (np.zeros((0, 2)), np.zeros(0, int))
        return memo[key]
    fused, nv, _ = fuse_views_covariance(per)
    keep = in_region(fused, reg)
    memo[key] = (fused[keep], nv[keep])
    return memo[key]


def eval_counts(ds, pc, frames, cfg, mv, reg, memo):
    rows = []
    for fid in frames:
        gt = ds.gt_points(fid)
        if not len(gt):
            continue
        fused, nv = fused_points(ds, pc, fid, cfg, reg, memo)
        pred = fused[nv >= mv]
        mg, _, _ = match_idx(pred, gt[:, :2], MATCH_RADIUS)
        rows.append((fid, len(gt), len(pred), len(mg), len(pred) - len(mg), len(gt) - len(mg)))
    return rows


def summarize(rows):
    a = np.array(rows, float).reshape(-1, 6)
    if not len(a):
        return dict(n=0, mae=np.nan, mae_se=np.nan, nae=np.nan, rmse=np.nan, bias=np.nan, precision=np.nan, recall=np.nan, f1=np.nan)
    err = a[:, 2] - a[:, 1]
    p, r, f1 = prf(a[:, 3].sum(), a[:, 4].sum(), a[:, 5].sum())
    ae = np.abs(err)
    nae = float((ae / np.maximum(a[:, 1], 1.0)).mean())
    return dict(n=len(a), mae=float(ae.mean()), mae_se=float(ae.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan"),
                nae=nae, rmse=float(np.sqrt(np.mean(err ** 2))), bias=float(err.mean()), precision=p, recall=r, f1=f1)


def best_over_mv(ds, pc, tune, cfg, reg, memo, log=None, tag=""):
    """Evaluate cfg on TUNE frames at each min_views; return (mv, metrics) with the lowest tune MAE (ties: higher F1, lower mv)."""
    best = None
    for mv in COUNT_MVS:
        if mv > sum(cfg.on):
            continue
        m = summarize(eval_counts(ds, pc, tune, cfg, mv, reg, memo))
        if log is not None:
            log.append(dict(tag=tag, min_views=mv, thr="/".join(f"{t:.2f}" for t in cfg.thr), **m))
        key = (m["mae"], -m["f1"], mv)
        if best is None or key < best[0]:
            best = (key, mv, m)
    return best[1], best[2]


def tune_common(ds, pc, tune, base, reg, memo, log=None, tag=""):
    best = None
    for t in THRESHOLDS:
        cfg = replace(base, thr=(t,) * len(base.thr))
        mv, m = best_over_mv(ds, pc, tune, cfg, reg, memo, log, tag)
        key = (m["mae"], -m["f1"], t)
        if best is None or key < best[0]:
            best = (key, cfg, mv, m)
    return best[1], best[2], best[3]


def tune_per_view(ds, pc, tune, start, reg, memo, passes=3, log=None, tag=""):
    """Coordinate descent over per-camera thresholds (not an exhaustive grid): accept a change only if tune MAE (then F1) strictly improves."""
    cfg = start
    mv, m = best_over_mv(ds, pc, tune, cfg, reg, memo)
    cur = (m["mae"], -m["f1"])
    for _ in range(passes):
        moved = False
        for i in range(len(cfg.thr)):
            if not cfg.on[i]:
                continue
            pick = None
            for t in THRESHOLDS:
                if t == cfg.thr[i]:
                    continue
                cand = replace(cfg, thr=tuple(t if k == i else x for k, x in enumerate(cfg.thr)))
                mv2, m2 = best_over_mv(ds, pc, tune, cand, reg, memo, log, tag)
                key = (m2["mae"], -m2["f1"])
                if key < (pick[0] if pick else cur):
                    pick = (key, cand, mv2, m2)
            if pick:
                cur, cfg, mv, m = pick[0], pick[1], pick[2], pick[3]
                moved = True
        if not moved:
            break
    return cfg, mv, m


def run_count_experiments(ds, dets, tune, test, base_conf, out_dir):
    assert tune and test, "need both tune and test frames"
    assert not (set(tune) & set(test)), f"tune/test frames overlap: {sorted(set(tune) & set(test))}"
    os.makedirs(out_dir, exist_ok=True)
    names = list(ds.cameras)
    reg = gt_region(ds)
    pc = build_proj_cache(ds, dets, tune + test)
    memo, recs, perframe, sweep_log, lines = {}, [], [], [], []

    def say(s=""):
        print(s)
        lines.append(s)

    def record(exp, name, cfg, mv):
        for split, fr in (("tune", tune), ("test", test)):
            rows = eval_counts(ds, pc, fr, cfg, mv, reg, memo)
            m = summarize(rows)
            recs.append(dict(exp=exp, name=name, split=split, min_views=mv, config=cfg.describe(names), **m))
            perframe.extend([exp, name, split, mv, *r, r[2] - r[1]] for r in rows)

    def key_of(m):
        return (m["mae"], -m["f1"])

    say(f"COUNTING EXPERIMENTS | tune frames {tune} | test frames {test} (held out: never used to select anything)")
    say(f"camera distortion model: {next(iter(ds.cameras.values())).dist_model} (calibration fixed) | match radius {MATCH_RADIUS} m | GT-region crop as in the rest of this script")
    say("selection rule everywhere: lowest tune MAE, ties -> higher tune F1; min_views in {1,2,3} is tuned together with the thresholds")

    # E0 baseline: existing behaviour (image-space-F1 confidence, head projection, greedy fusion 1.0 m)
    cfg0 = CountCfg((base_conf,) * 3)
    for mv in (1, 2):
        record("E0 baseline", f"baseline conf={base_conf} min_views={mv}", cfg0, mv)

    # E1 confidence thresholds (head, greedy 1.0 m)
    base1 = CountCfg((base_conf,) * 3, "head", "greedy", FUSE_RADIUS)
    cfg_c, mv_c, m_c = tune_common(ds, pc, tune, base1, reg, memo, sweep_log, "E1 common")
    record("E1 confidence", f"common thr={cfg_c.thr[0]:.2f} mv={mv_c}", cfg_c, mv_c)
    cfg_pv, mv_pv, m_pv = tune_per_view(ds, pc, tune, cfg_c, reg, memo)
    record("E1 confidence", f"per-view thr mv={mv_pv}", cfg_pv, mv_pv)

    # E2 projection (greedy 1.0 m): (a) at the E1 threshold, (b) threshold re-tuned for each projection
    best2 = None
    for pr in PROJECTIONS:
        record("E2 projection", f"{pr} @E1 thr={cfg_c.thr[0]:.2f} mv={mv_c}", replace(cfg_c, proj=pr), mv_c)
        c, mv, m = tune_common(ds, pc, tune, replace(base1, proj=pr), reg, memo)
        record("E2 projection", f"{pr} re-tuned thr={c.thr[0]:.2f} mv={mv}", c, mv)
        if best2 is None or key_of(m) < key_of(best2[2]):
            best2 = (c, mv, m)
    cfg_p, mv_p, m_p = best2

    # E3 fusion (projection from E2; each variant gets its own re-tuned common threshold)
    best3 = (cfg_p, mv_p, m_p)
    variants = [("greedy", r) for r in FUSE_RADII] + [("global", r) for r in FUSE_RADII] + [("tri", ASSOC_TOL)]
    for fu, r in variants:
        c, mv, m = tune_common(ds, pc, tune, replace(cfg_p, fusion=fu, radius=r), reg, memo)
        record("E3 fusion", f"{fu} r={r} thr={c.thr[0]:.2f} mv={mv}", c, mv)
        if key_of(m) < key_of(best3[2]):
            best3 = (c, mv, m)
    cfg_f, mv_f, m_f = best3

    # E4 camera-specific (fusion/projection from E3): per-view thresholds, camera subsets, both
    cands = [("E3 winner", cfg_f, mv_f, m_f)]
    c, mv, m = tune_per_view(ds, pc, tune, cfg_f, reg, memo)
    record("E4 camera-specific", f"per-view thr mv={mv}", c, mv)
    cands.append(("per-view thr", c, mv, m))
    best_sub = None
    for mask in range(1, 8):
        on = tuple((mask >> i) & 1 for i in range(3))
        if on == (1, 1, 1):
            continue
        c, mv, m = tune_common(ds, pc, tune, replace(cfg_f, on=on), reg, memo)
        lbl = "+".join(n for n, o in zip(names, on) if o)
        record("E4 camera-specific", f"cameras {lbl} thr={c.thr[0]:.2f} mv={mv}", c, mv)
        if best_sub is None or key_of(m) < key_of(best_sub[2]):
            best_sub = (c, mv, m)
    cands.append(("best camera subset", *best_sub))
    c, mv, m = tune_per_view(ds, pc, tune, best_sub[0], reg, memo)
    record("E4 camera-specific", f"best subset + per-view thr mv={mv}", c, mv)
    cands.append(("subset + per-view thr", c, mv, m))
    final_name, cfg_final, mv_final, m_final = min(cands, key=lambda x: key_of(x[3]))
    record("FINAL (selected on tune)", f"{final_name} mv={mv_final}", cfg_final, mv_final)

    # ------------- report -------------
    hdr = f"{'experiment':26s} {'configuration':44s} {'split':5s} mv |    MAE (se)   RMSE   Bias |  Prec   Rec    F1"
    say("\n" + hdr)
    last = None
    for r in recs:
        if last and r["exp"] != last:
            say()
        last = r["exp"]
        say(f"{r['exp']:26s} {r['name']:44s} {r['split']:5s} {r['min_views']:2d} | {r['mae']:6.2f} ({r['mae_se']:4.2f}) {r['rmse']:6.2f} {r['bias']:+6.2f} | "
            f"{r['precision']:.3f} {r['recall']:.3f} {r['f1']:.3f}")
    base_rows = eval_counts(ds, pc, test, cfg0, 1, reg, memo)
    fin_rows = eval_counts(ds, pc, test, cfg_final, mv_final, reg, memo)
    d = np.array([abs(b[2] - b[1]) - abs(f[2] - f[1]) for b, f in zip(base_rows, fin_rows)], float)
    say(f"\nSELECTED ON TUNE FRAMES: {final_name}: {cfg_final.describe(names)}, min_views={mv_final}")
    fm, bm = summarize(fin_rows), summarize(base_rows)
    say(f"HELD-OUT TEST: MAE {fm['mae']:.2f} (se {fm['mae_se']:.2f}) RMSE {fm['rmse']:.2f} bias {fm['bias']:+.2f} | P {fm['precision']:.3f} R {fm['recall']:.3f} F1 {fm['f1']:.3f}")
    say(f"baseline (min_views=1) on the same test frames: MAE {bm['mae']:.2f}; paired per-frame MAE improvement {d.mean():+.2f} "
        f"(se {d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan'):.2f}, {len(d)} test frames)")
    say("test rows above are descriptive only; the configuration to trust is the tune-selected one, because choosing by test MAE would be optimising on test.")

    # ------------- files -------------
    write_csv(os.path.join(out_dir, "count_exp_summary.csv"),
              ["experiment", "name", "split", "min_views", "n_frames", "mae", "mae_se", "rmse", "bias", "precision", "recall", "f1", "config"],
              [[r["exp"], r["name"], r["split"], r["min_views"], r["n"], r["mae"], r["mae_se"], r["rmse"], r["bias"], r["precision"], r["recall"], r["f1"], r["config"]] for r in recs])
    write_csv(os.path.join(out_dir, "count_exp_per_frame.csv"),
              ["experiment", "name", "split", "min_views", "frame", "gt_count", "pred_count", "tp", "fp", "fn", "error"], perframe)
    write_csv(os.path.join(out_dir, "count_exp_conf_sweep_tune.csv"),
              ["sweep", "conf", "min_views", "n_frames", "mae", "rmse", "bias", "precision", "recall", "f1"],
              [[r["tag"], r["thr"], r["min_views"], r["n"], r["mae"], r["rmse"], r["bias"], r["precision"], r["recall"], r["f1"]] for r in sweep_log])
    with open(os.path.join(out_dir, "count_exp_selected.json"), "w") as fh:
        json.dump(dict(name=final_name, min_views=mv_final, config=cfg_final.describe(names), thr=list(cfg_final.thr), proj=cfg_final.proj,
                       fusion=cfg_final.fusion, radius=cfg_final.radius, cameras_on=list(cfg_final.on), tune_frames=tune, test_frames=test), fh, indent=2)
    with open(os.path.join(out_dir, "count_exp_results.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for mv in COUNT_MVS:
        rr = [r for r in sweep_log if r["min_views"] == mv]
        ax.plot([float(r["thr"].split("/")[0]) for r in rr], [r["mae"] for r in rr], marker="o", label=f"min_views={mv}")
    ax.set_xlabel("confidence threshold (common to all cameras)")
    ax.set_ylabel("tune-frame count MAE")
    ax.set_title("E1: ground-plane count MAE vs confidence (head, greedy 1.0 m)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "count_exp_conf_sweep.png"), dpi=110)
    plt.close(fig)

    groups = []
    for r in recs:
        if r["exp"] not in groups:
            groups.append(r["exp"])
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 1.0 + 1.7 * sum(len([1 for r in recs if r["exp"] == g and r["split"] == "test"]) for g in groups) / 2 + 1.5 * len(groups)),
                             gridspec_kw=dict(height_ratios=[max(len([1 for r in recs if r["exp"] == g and r["split"] == "test"]), 1) for g in groups]))
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, groups):
        tt = [r for r in recs if r["exp"] == g and r["split"] == "test"]
        tr = {r["name"]: r for r in recs if r["exp"] == g and r["split"] == "tune"}
        y = np.arange(len(tt))
        ax.barh(y - 0.2, [tr[r["name"]]["mae"] for r in tt], 0.4, label="tune MAE")
        ax.barh(y + 0.2, [r["mae"] for r in tt], 0.4, xerr=[0 if r["mae_se"] != r["mae_se"] else r["mae_se"] for r in tt], label="test MAE (held out, +/- se)")
        ax.set_yticks(y)
        ax.set_yticklabels([r["name"] for r in tt], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(g, fontsize=9, loc="left")
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("count MAE (people per frame)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "count_exp_mae_comparison.png"), dpi=110)
    plt.close(fig)
    say(f"files written to {out_dir}/: count_exp_summary.csv, count_exp_per_frame.csv, count_exp_conf_sweep_tune.csv, count_exp_selected.json, "
        "count_exp_results.txt, count_exp_conf_sweep.png, count_exp_mae_comparison.png")
    return cfg_final, mv_final


# ====================================================================================================
# --count-robust: leakage-aware, constrained counting evaluation
#   time-block train/val/test split -> constrained search on train -> finalists compared on val -> bootstrap stability
#   -> config frozen (JSON) -> test evaluated once. Reuses the cached detections and the CountCfg/fused_points code above.
# ====================================================================================================
SHARED_GRID = [round(float(t), 2) for t in np.arange(0.05, 0.901, 0.05)]   # 0.05 .. 0.90 (the original grid stopped at 0.70)
CAM_GRID = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]                              # coarse grid for per-camera thresholds
PROJS = ("head", "feet")
FUSION, RADIUS = "global", 1.0                                               # fixed: the original runs found them flat/best
F1_FLOOR = 0.90                                                              # a candidate needs >= 90 % of the pool's best F1
TERMS = ("train", "val", "test")


# --------------------------------------------------------------------------------------------- split
def make_split(usable, seed, block, guard, sizes):
    """Return (rows, block_split, lo). Whole time blocks go to one split; chunks of 4 consecutive blocks are shuffled into
    [train, train, val, test] so every split covers the whole sequence; frames within `guard` of another split are dropped."""
    usable = sorted(int(f) for f in usable)
    lo = usable[0]
    bid = {f: (f - lo) // block for f in usable}
    ids = sorted(set(bid.values()))
    if len(ids) < 4:
        raise SystemExit(f"only {len(ids)} time blocks of {block} frames: use a smaller --block (usable frames {usable[0]}..{usable[-1]})")
    rng = np.random.RandomState(seed)
    block_split = {}
    for k in range(0, len(ids), 4):
        chunk = ids[k:k + 4]
        labs = list(rng.permutation(["train", "train", "val", "test"]))[:len(chunk)]
        if len(chunk) < 4 and "test" not in labs and len(chunk) >= 2:      # keep the partial tail usable but never starve test
            labs[-1] = "test"
        block_split.update(dict(zip(chunk, labs)))
    sp = {f: block_split[bid[f]] for f in usable}
    status = {}
    for f in usable:
        near = [g for g in usable if sp[g] != sp[f] and abs(g - f) < guard]
        status[f] = "guard_dropped" if near else sp[f]
    final = {}
    for s, n in zip(TERMS, sizes):
        pool = [f for f in usable if status[f] == s]
        if n == 0:
            final[s] = []
        elif n < 0 or len(pool) <= n:
            final[s] = sorted(pool)
        else:
            final[s] = sorted([pool[int(i)] for i in np.linspace(0, len(pool) - 1, n).round()])
    rows = []
    for f in usable:
        st = next((s for s in TERMS if f in final[s]), None)
        rows.append(dict(frame=f, block=bid[f], block_split=sp[f], split=st or ("guard_dropped" if status[f] == "guard_dropped" else "unused_subsample")))
    return rows, block_split, lo


def make_standard_split(usable, sizes=None):
    """Standard CityStreet 300/200 chronological split:
      - frames 636..1034 (200 frames) -> train
      - frames 1036..1234 (100 frames) -> val   (train+val = standard 300 train frames)
      - frames 1236..1634 (200 frames) -> test  (standard 200 test frames, strictly held out)
    Uses block=200 anchored at lo=636 so region_excluding() drops every test frame cleanly."""
    usable = sorted(int(f) for f in usable)
    lo, block = TUNE_RANGE[0], 200
    block_split = {0: "train", 1: "train", 2: "val", 3: "test", 4: "test"}
    sp = {f: ("test" if f >= TEST_RANGE[0] else ("train" if f < lo + 2 * block else "val")) for f in usable}
    if sizes is None:
        sizes = [-1, -1, -1]
    final = {}
    for s, n in zip(TERMS, sizes):
        pool = [f for f in usable if sp[f] == s]
        if n == 0:
            final[s] = []
        elif n < 0 or len(pool) <= n:
            final[s] = sorted(pool)
        else:
            final[s] = sorted([pool[int(i)] for i in np.linspace(0, len(pool) - 1, n).round()])
    rows = []
    for f in usable:
        st = next((s for s in TERMS if f in final[s]), None)
        bid = (f - lo) // block
        rows.append(dict(frame=f, block=bid, block_split=sp[f], split=st or "unused_subsample"))
    return rows, block_split, lo, block


def region_excluding(ds, block_split, lo, block, pad=1.0):
    """GT bounding box from every GT frame that is NOT in a test block (the original box used all GT frames, test included)."""
    g = ds.gt()
    fid = g[:, 0].astype(int)
    in_test = np.array([block_split.get((f - lo) // block) == "test" for f in fid])
    g = g[~in_test]
    X, Y = groundplane_px_to_world_m(g[:, 2], g[:, 3])
    return (float(X.min()) - pad, float(X.max()) + pad, float(Y.min()) - pad, float(Y.max()) + pad)


# ------------------------------------------------------------------------------------ candidate space
def build_candidates(names):
    nc = len(names)
    C = []

    def add(group, family, on, idx, grid, proj, mv):
        thr, k = [0.5] * nc, 0
        for i in range(nc):
            if on[i]:
                thr[i] = grid[idx[k if len(idx) > 1 else 0]]      # shared families carry one index for all active cameras
                k += 1
        cfg = CountCfg(tuple(thr), proj, FUSION, RADIUS, tuple(on))
        C.append(dict(group=group, family=family, on=tuple(on), idx=tuple(idx), grid=grid, proj=proj, mv=mv, cfg=cfg,
                      nparam=(1 if family.endswith("shared") or family == "single" else int(sum(on)))))

    for proj in PROJS:
        for mv in (1, 2):
            for i in range(len(SHARED_GRID)):
                add("all3_shared", "all3_shared", (1,) * nc, (i,), SHARED_GRID, proj, mv)
            for idx in itertools.product(range(len(CAM_GRID)), repeat=nc):
                add("all3_percam", "all3_percam", (1,) * nc, idx, CAM_GRID, proj, mv)
        for pair in itertools.combinations(range(nc), 2):
            on = tuple(int(i in pair) for i in range(nc))
            lab = "pair:" + "+".join(names[i] for i in pair)
            for mv in (1, 2):
                for i in range(len(SHARED_GRID)):
                    add(lab + ":shared", "pair_shared", on, (i,), SHARED_GRID, proj, mv)
                for idx in itertools.product(range(len(CAM_GRID)), repeat=2):
                    add(lab + ":percam", "pair_percam", on, idx, CAM_GRID, proj, mv)
        for c in range(nc):
            on = tuple(int(i == c) for i in range(nc))
            for i in range(len(SHARED_GRID)):
                add("single:" + names[c], "single", on, (i,), SHARED_GRID, proj, 1)
    return C


def smoothing_matrix(C):
    """Row i averages candidate i with its grid neighbours (one threshold moved one step): a parameter-space smoothing so a
    sharp, lucky minimum is ranked by what its neighbourhood does, not by the spike."""
    key = {(c["group"], c["proj"], c["mv"], c["idx"]): i for i, c in enumerate(C)}
    N = np.zeros((len(C), len(C)), np.float32)
    for i, c in enumerate(C):
        nb = [i]
        for k in range(len(c["idx"])):
            for d in (-1, 1):
                j = key.get((c["group"], c["proj"], c["mv"], tuple(x + d if t == k else x for t, x in enumerate(c["idx"]))))
                if j is not None:
                    nb.append(j)
        N[i, nb] = 1.0 / len(nb)
    return N


# --------------------------------------------------------------------------------------------- matching
def match_gated(pred, gt, radius):
    """One-to-one matching that MAXIMISES the number of pairs within `radius` (ties: smallest total distance).
    The original match_idx runs linear_sum_assignment on raw distances, which minimises total distance over *forced* pairs and can
    give up a valid pair to avoid a long forced one. Same return convention as match_idx: (gt idx set, pred idx set, distances)."""
    if len(pred) == 0 or len(gt) == 0:
        return set(), set(), []
    D = np.hypot(pred[:, None, 0] - gt[None, :, 0], pred[:, None, 1] - gt[None, :, 1])
    r, c = linear_sum_assignment(np.where(D <= radius, D, 1e4))
    good = D[r, c] <= radius
    return set(c[good].tolist()), set(r[good].tolist()), D[r, c][good].tolist()


# --------------------------------------------------------------------------------------------- tables
def eval_table(ds, pc, frames, cfgs_mv, reg, memo):
    """T[c, f] = (pred, tp, fp, fn). Same code path (fused_points + match_idx, radius MATCH_RADIUS) as the original script."""
    T = np.zeros((len(cfgs_mv), len(frames), 4))
    gt_n = np.zeros(len(frames))
    for fi, fid in enumerate(frames):
        gt = ds.gt_points(fid)[:, :2]
        gt_n[fi] = len(gt)
        for ci, (cfg, mv) in enumerate(cfgs_mv):
            fused, nv = fused_points(ds, pc, fid, cfg, reg, memo)
            pred = fused[nv >= mv]
            mg, _, _ = match_gated(pred, gt, MATCH_RADIUS)
            T[ci, fi] = (len(pred), len(mg), len(pred) - len(mg), len(gt) - len(mg))
    return T, gt_n


def agg(T, gt, W):
    """Pooled metrics for every candidate under frame weights W (B, F): B=1 ones for plain, multinomial counts for bootstrap."""
    err = T[:, :, 0] - gt[None, :]
    n = W.sum(1)[None, :]
    z = lambda a: np.zeros_like(a)
    tp, fp, fn = T[:, :, 1] @ W.T, T[:, :, 2] @ W.T, T[:, :, 3] @ W.T
    p = np.divide(tp, tp + fp, out=z(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=z(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * p * r, p + r, out=z(p), where=(p + r) > 0)
    nae = ((np.abs(err) / np.maximum(gt[None, :], 1.0)) @ W.T) / n
    return dict(mae=(np.abs(err) @ W.T) / n, nae=nae, rmse=np.sqrt((err ** 2 @ W.T) / n), bias=(err @ W.T) / n, p=p, r=r, f1=f1)


def pick(score, f1, mask, floor=F1_FLOOR):
    ids = np.flatnonzero(mask)
    feas = ids[f1[ids] >= floor * f1[ids].max()]
    return int(feas[np.lexsort((-f1[feas], np.round(score[feas], 6)))[0]])


def frame_stats(T1, gt, rng, B=2000):
    """Robustness numbers for ONE configuration on one frame set. T1 is (F,4)."""
    err = T1[:, 0] - gt
    ae = np.abs(err)
    F = len(ae)
    if F == 0:
        return dict(n_frames=0, mae=float("nan"), abs_err_sd=float("nan"), mae_se=float("nan"), nae=float("nan"),
                    median_abs=float("nan"), max_abs=float("nan"), top_frame_share=float("nan"),
                    loo_mae_min=float("nan"), loo_mae_max=float("nan"), mae_ci_lo=float("nan"),
                    mae_ci_hi=float("nan"), rmse=float("nan"), bias=float("nan"),
                    err_sd=float("nan"), precision=float("nan"), recall=float("nan"), f1=float("nan"))
    tp, fp, fn = T1[:, 1].sum(), T1[:, 2].sum(), T1[:, 3].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    nae = float((ae / np.maximum(gt, 1.0)).mean())
    loo = [np.delete(ae, i).mean() for i in range(F)] if F > 1 else [ae.mean()]
    boots = rng.randint(0, F, size=(B, F))
    bm = ae[boots].mean(1)
    return dict(n_frames=F, mae=ae.mean(), abs_err_sd=ae.std(ddof=1) if F > 1 else float("nan"),
                mae_se=ae.std(ddof=1) / np.sqrt(F) if F > 1 else float("nan"), nae=nae,
                median_abs=float(np.median(ae)), max_abs=ae.max(),
                top_frame_share=ae.max() / ae.sum() if ae.sum() else 0.0, loo_mae_min=min(loo), loo_mae_max=max(loo),
                mae_ci_lo=float(np.percentile(bm, 2.5)), mae_ci_hi=float(np.percentile(bm, 97.5)), rmse=float(np.sqrt((err ** 2).mean())),
                bias=err.mean(), err_sd=err.std(ddof=1) if F > 1 else float("nan"), precision=p, recall=r, f1=f1)


# ------------------------------------------------------------------------------------- diagnostics
def camera_visibility(ds, gt):
    """Fraction of GT people each camera can see (projects inside image + ROI), as in evaluate_yolo.visible_cams but per camera."""
    out = {}
    for v, cam in ds.cameras.items():
        uv0, ok0 = cam.project(np.column_stack([gt[:, :2], np.zeros(len(gt))]))
        _, okh = cam.project(np.column_stack([gt[:, :2], gt[:, 2]]))
        ok = ok0 & okh
        roi = ds.roi.get(v)
        if roi is not None and ok.any():
            u = np.clip(uv0[:, 0].astype(int), 0, roi.shape[1] - 1)
            w = np.clip(uv0[:, 1].astype(int), 0, roi.shape[0] - 1)
            ok &= roi[w, u] > 0
        out[v] = ok
    return out


def complementarity(ds, pc, frames, thr, proj, reg, vis_fn):
    """Per camera: which GT people its own detections hit (1 m, one-to-one). Then union / unique contribution / overlap, and the
    precision of fused tracks by number of supporting cameras."""
    names = list(ds.cameras)
    hits = {v: [] for v in names}
    vis = {v: [] for v in names}
    prec_by_nv = {}
    for fid in frames:
        gt = ds.gt_points(fid)
        vf = vis_fn(ds, gt) if vis_fn else {v: np.ones(len(gt), bool) for v in names}
        for v in names:
            xy, ok, s = pc[(fid, v, proj)]
            sel = (s >= thr[v]) & ok
            mg, _, _ = match_gated(xy[sel], gt[:, :2], MATCH_RADIUS)
            hits[v].append(np.array([i in mg for i in range(len(gt))]))
            vis[v].append(vf[v])
        cfg = CountCfg(tuple(thr[v] for v in names), proj, FUSION, RADIUS, (1,) * len(names))
        fused, nv = fused_points(ds, pc, fid, cfg, reg, {})
        mg, mp, _ = match_gated(fused, gt[:, :2], MATCH_RADIUS)
        for k in np.unique(nv):
            m = nv == k
            a, b = prec_by_nv.get(int(k), (0, 0))
            prec_by_nv[int(k)] = (a + sum(1 for i in np.flatnonzero(m) if i in mp), b + int(m.sum()))
    H = {v: np.concatenate(hits[v]) for v in names}
    V = {v: np.concatenate(vis[v]) for v in names}
    rows = []
    allhit = np.any([H[v] for v in names], axis=0)
    for v in names:
        others = np.any([H[u] for u in names if u != v], axis=0)
        rows.append(dict(item=f"{v}", thr=thr[v], visible_frac=V[v].mean(), recall_all_gt=H[v].mean(),
                         recall_if_visible=(H[v] & V[v]).sum() / max(V[v].sum(), 1), unique_hits=int((H[v] & ~others).sum()),
                         unique_share_of_union=(H[v] & ~others).sum() / max(allhit.sum(), 1)))
    for a, b in itertools.combinations(names, 2):
        u = (H[a] | H[b]).sum()
        rows.append(dict(item=f"{a}&{b}", jaccard_of_hits=(H[a] & H[b]).sum() / max(u, 1), union_recall=u / len(H[a]),
                         gain_over_best_single=u / len(H[a]) - max(H[a].mean(), H[b].mean())))
    rows.append(dict(item="all_cameras", union_recall=allhit.mean(), gain_over_best_single=allhit.mean() - max(H[v].mean() for v in names)))
    for k, (a, b) in sorted(prec_by_nv.items()):
        rows.append(dict(item=f"fused_tracks_seen_by_{k}_cams", n_tracks=b, precision=a / max(b, 1)))
    return rows


# ------------------------------------------------------------------------------------------- driver
def run_robust(ds, base, args, out_dir=None, dets=None, pc=None, vis_fn=camera_visibility, region_fn=region_excluding,
               region_all_fn=None):
    std_mode = bool(getattr(args, "standard_split", False))
    out_dir = out_dir or os.path.join(OUT_DIR, "count_robust_standard" if std_mode else "count_robust")
    os.makedirs(out_dir, exist_ok=True)
    names = list(ds.cameras)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    # ---- 1. split --------------------------------------------------------------------------------
    _, _, usable = pick_frames(ds, args)
    if std_mode:
        sizes = [int(x) for x in args.split_sizes.split(",")] if args.split_sizes is not None else [-1, -1, -1]
        srows, block_split, lo, eff_block = make_standard_split(usable, sizes)
    else:
        sizes = [int(x) for x in (args.split_sizes or "24,12,16").split(",")]
        eff_block = args.block
        srows, block_split, lo = make_split(usable, args.seed, eff_block, args.guard, sizes)
    split = {s: [r["frame"] for r in srows if r["split"] == s] for s in TERMS}
    assert not (set(split["train"]) & set(split["val"])) and not (set(split["train"]) & set(split["test"])) and not (set(split["val"]) & set(split["test"]))
    gaps = {(a, b): min((abs(x - y) for x in split[a] for y in split[b]), default=None) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    old = json.load(open(args.old_selected)) if args.old_selected and os.path.exists(args.old_selected) else {}
    old_seen = set(old.get("tune_frames", [])) | set(old.get("test_frames", []))
    for r in srows:
        r["gt_count"] = len(ds.gt_points(r["frame"]))
        r["seen_in_original_run"] = int(r["frame"] in old_seen)
    write_csv(os.path.join(out_dir, "count_robust_split.csv"), list(srows[0].keys()), [list(r.values()) for r in srows])
    if std_mode:
        say(f"COUNT ROBUST (STANDARD 300/200 SPLIT: 636..1034 train / 1036..1234 val / 1236..1634 test) | usable labelled frames: {len(usable)} ({usable[0]}..{usable[-1]})")
    else:
        say(f"COUNT ROBUST | seed {args.seed} | block {eff_block} frames | guard {args.guard} frames | usable labelled frames: {len(usable)} ({usable[0]}..{usable[-1]})")
    for s in TERMS:
        preview = f"{split[s][0]}..{split[s][-1]}" if len(split[s]) > 30 else str(split[s])
        say(f"  {s:5s} ({len(split[s])} frames): {preview}")
    say(f"  minimum frame gap between splits: {', '.join(f'{a}-{b}: {g}' for (a, b), g in gaps.items())}")
    seen = sorted(set(split["test"]) & old_seen)
    say(f"  test frames that were already inspected in the original run: {seen}" + (" -> this test split is not 100 % virgin (they were only reported descriptively, never used to select)" if seen else ""))
    dev = sorted(split["train"] + split["val"])

    # ---- detections / projections (cached) --------------------------------------------------------
    allf = sorted(set(split["train"]) | set(split["val"]) | set(split["test"]))
    if pc is None:
        cfg_y = YoloConfig(**{**base, "conf": SWEEP_MIN})
        dets, _ = detect_all(ds, cfg_y, allf, not args.no_cache)
        pc = build_proj_cache(ds, dets, allf)
        if _COV_AVAILABLE:
            pc["cov_cache"] = build_cov_cache(ds, dets, allf)
    reg = region_fn(ds, block_split, lo, eff_block)          # GT region WITHOUT test-block GT
    reg_all = region_all_fn(ds) if region_all_fn else gt_region(ds)
    say(f"  GT-region crop (x0,x1,y0,y1): from non-test GT = {tuple(round(x, 1) for x in reg) if reg else None} | original (all GT) = "
        f"{tuple(round(x, 1) for x in reg_all) if reg_all else None}")

    # ---- 2. TRAIN search ---------------------------------------------------------------------------
    C = build_candidates(names)
    N = smoothing_matrix(C)
    cm = [(c["cfg"], c["mv"]) for c in C]
    memo = {}
    say(f"\nsearching {len(C)} candidate configurations (fusion={FUSION} r={RADIUS} m fixed) on {len(dev)} train+val frames ...")
    T_dev, gt_dev = eval_table(ds, pc, dev, cm, reg, memo)
    pos = {f: i for i, f in enumerate(dev)}
    tr_i = [pos[f] for f in split["train"]]
    va_i = [pos[f] for f in split["val"]]
    Wtr = np.ones((1, len(tr_i)))
    M_tr = agg(T_dev[:, tr_i], gt_dev[tr_i], Wtr)
    mae_tr, f1_tr = M_tr["mae"][:, 0], M_tr["f1"][:, 0]
    smooth_tr = N @ mae_tr
    fam = np.array([c["family"] for c in C])
    grp = np.array([c["group"] for c in C])
    fin = {}                                                     # role -> candidate index

    def best_in(mask):
        return pick(smooth_tr, f1_tr, mask)

    fin["A all3 shared thr"] = best_in(grp == "all3_shared")
    fin["B all3 per-camera thr"] = best_in(grp == "all3_percam")
    fin["C2s best pair shared thr"] = best_in(fam == "pair_shared")
    fin["C2p best pair per-camera thr"] = best_in(fam == "pair_percam")
    for v in names:
        fin[f"D single {v}"] = best_in(grp == f"single:{v}")

    cov_candidates = []
    if _COV_AVAILABLE and "cov_cache" in pc:
        say(f"\nevaluating covariance fusion candidates on {len(dev)} train+val frames ...")
        # Build candidate covariance configurations
        for i_s in range(len(SHARED_GRID)):
            for mv_c in (1, 2):
                cfg_c = CountCfg((SHARED_GRID[i_s],) * len(names), "head", "cov", 0.0, (1,) * len(names))
                cov_candidates.append(dict(group="cov_shared", family="cov_shared", on=(1,) * len(names), mv=mv_c, cfg=cfg_c, nparam=1))
        for idx_c in itertools.product(range(len(CAM_GRID)), repeat=len(names)):
            for mv_c in (1, 2):
                thr_c = tuple(CAM_GRID[k] for k in idx_c)
                cfg_c = CountCfg(thr_c, "head", "cov", 0.0, (1,) * len(names))
                cov_candidates.append(dict(group="cov_percam", family="cov_percam", on=(1,) * len(names), mv=mv_c, cfg=cfg_c, nparam=len(names)))
        
        cm_cov = [(c["cfg"], c["mv"]) for c in cov_candidates]
        T_cov, _ = eval_table(ds, pc, dev, cm_cov, reg, memo)
        M_tr_cov = agg(T_cov[:, tr_i], gt_dev[tr_i], Wtr)
        mae_cov_tr, f1_cov_tr = M_tr_cov["mae"][:, 0], M_tr_cov["f1"][:, 0]
        
        # Select best shared & best per-camera covariance finalists on TRAIN
        grp_cov = np.array([c["group"] for c in cov_candidates])
        def best_in_cov(mask):
            return pick(mae_cov_tr, f1_cov_tr, mask)
        
        best_cov_shared_idx = best_in_cov(grp_cov == "cov_shared")
        best_cov_percam_idx = best_in_cov(grp_cov == "cov_percam")
        cov_shared_cand = cov_candidates[best_cov_shared_idx]
        cov_percam_cand = cov_candidates[best_cov_percam_idx]
    
    originals = {
        "orig E1 per-view (head greedy)": (CountCfg((0.60, 0.70, 0.70), "head", "greedy", 1.0, (1, 1, 1)), 1),
        "orig E3 global r1 feet": (CountCfg((0.65, 0.65, 0.65), "feet", "global", 1.0, (1, 1, 1)), 1),
        "orig E4 selected (view1 off)": (CountCfg((0.5, 0.5, 0.4), "feet", "global", 1.0, (0, 1, 1)), 1),
    }
    fin_idx = list(fin.values())
    roles = list(fin)
    fcfg = [(C[i]["cfg"], C[i]["mv"]) for i in fin.values()]
    
    if _COV_AVAILABLE and "cov_cache" in pc:
        roles.append("COV all3 shared thr")
        fcfg.append((cov_shared_cand["cfg"], cov_shared_cand["mv"]))
        roles.append("COV all3 per-camera thr")
        fcfg.append((cov_percam_cand["cfg"], cov_percam_cand["mv"]))
    
    roles += list(originals)
    fcfg += list(originals.values())

    # ---- 3. VAL comparison of finalists ----------------------------------------------------------------
    rng = np.random.RandomState(args.seed + 1)
    tabs, gts = {}, {}
    tabs["train"], gts["train"] = eval_table(ds, pc, split["train"], fcfg, reg, memo)
    tabs["val"], gts["val"] = eval_table(ds, pc, split["val"], fcfg, reg, memo)
    mv_ = agg(tabs["val"], gts["val"], np.ones((1, len(split["val"]))))
    has_cov = _COV_AVAILABLE and "cov_cache" in pc
    nrole = len(fin) + (2 if has_cov else 0)
    
    # helper for candidate params and descriptions across Euclidean and Covariance finalists
    def get_fcfg_info(idx):
        if idx < len(fin):
            c_entry = C[fin_idx[idx]]
            return c_entry["nparam"], c_entry["cfg"].describe(names) + " mv=" + str(c_entry["mv"])
        elif idx == len(fin):
            return 1, cov_shared_cand["cfg"].describe(names) + " mv=" + str(cov_shared_cand["mv"])
        elif idx == len(fin) + 1:
            return len(names), cov_percam_cand["cfg"].describe(names) + " mv=" + str(cov_percam_cand["mv"])
        else:
            cfg_o, mv_o = list(originals.values())[idx - nrole]
            return 3, cfg_o.describe(names) + " mv=" + str(mv_o)

    val_mae, val_f1 = mv_["mae"][:nrole, 0], mv_["f1"][:nrole, 0]
    feas = [i for i in range(nrole) if val_f1[i] >= F1_FLOOR * val_f1[:nrole].max()]
    b = min(feas, key=lambda i: (round(val_mae[i], 6), -val_f1[i]))
    ae_b = np.abs(tabs["val"][b, :, 0] - gts["val"])
    se_b = ae_b.std(ddof=1) / np.sqrt(len(ae_b)) if len(ae_b) > 1 else 0.0
    within = [i for i in feas if val_mae[i] <= val_mae[b] + se_b]
    cplx = lambda i: get_fcfg_info(i)[0]
    rec = min(within, key=lambda i: (cplx(i), -val_f1[i], val_mae[i]))
    rec_role = roles[rec]
    say(f"\nVALIDATION (rule: F1 >= {F1_FLOOR:.0%} of best finalist F1, then lowest MAE, then simplest config within 1 s.e. of best)")
    say(f"{'finalist':32s} {'config':74s} | train MAE  val MAE   val F1")
    for i, r_ in enumerate(roles[:nrole]):
        nparam_i, desc_i = get_fcfg_info(i)
        mt = agg(tabs["train"][i:i + 1], gts["train"], np.ones((1, len(split["train"]))))
        say(f"{r_:32s} {desc_i:74s} | {mt['mae'][0, 0]:9.2f} {val_mae[i]:8.2f} {val_f1[i]:8.3f}" + ("   <== recommended" if i == rec else ""))

    # ---- 4. stability by bootstrap (train+val only) -----------------------------------------------------
    B = args.boot
    Wb = rng.multinomial(len(dev), [1 / len(dev)] * len(dev), size=B).astype(float)
    Mb = agg(T_dev, gt_dev, Wb)
    sm_b = N @ Mb["mae"]
    pool_pc = np.isin(fam, ["all3_percam", "pair_percam", "single"])
    pool_a3 = grp == "all3_percam"
    stab, thr_draw = [], {"constrained (F1 floor + smoothed)": [], "MAE-only (original rule)": []}
    for bi in range(B):
        for rule in thr_draw:
            if rule.startswith("MAE-only"):
                i = pick(Mb["mae"][:, bi], Mb["f1"][:, bi], pool_pc, floor=0.0)
            else:
                i = pick(sm_b[:, bi], Mb["f1"][:, bi], pool_pc)
            thr_draw[rule].append((C[i]["on"], C[i]["cfg"].thr, C[i]["family"]))
    rows_st = []
    for rule, d in thr_draw.items():
        for on in sorted({x[0] for x in d}):
            rows_st.append([rule, "cameras_on=" + "".join(map(str, on)), sum(x[0] == on for x in d) / B])
        for k, v in enumerate(names):
            rows_st.append([rule, f"P({v} enabled)", float(np.mean([x[0][k] for x in d]))])
    a3_thr = []
    for bi in range(B):
        i = pick(sm_b[:, bi], Mb["f1"][:, bi], pool_a3)
        a3_thr.append(C[i]["cfg"].thr)
    a3_thr = np.array(a3_thr)
    for k, v in enumerate(names):
        rows_st.append(["all3_percam re-selected per bootstrap", f"thr {v} mean/sd/min/max", f"{a3_thr[:, k].mean():.2f}/{a3_thr[:, k].std():.2f}/{a3_thr[:, k].min():.2f}/{a3_thr[:, k].max():.2f}"])
    write_csv(os.path.join(out_dir, "count_robust_stability.csv"), ["rule_or_pool", "item", "value"], rows_st)
    say(f"\nSTABILITY (bootstrap B={B} over {len(dev)} train+val frames; pool = per-camera-threshold configs over every camera subset)")
    for r_ in rows_st:
        if "enabled" in r_[1] or r_[0].startswith("all3"):
            say(f"  {r_[0]:42s} {r_[1]:28s} {r_[2] if isinstance(r_[2], str) else f'{r_[2]:.2f}'}")

    # ---- camera diagnostics (dev frames) --------------------------------------------------------------
    sg = [i for i, c in enumerate(C) if c["family"] == "single"]
    Msg = agg(T_dev[sg], gt_dev, np.ones((1, len(dev))))
    write_csv(os.path.join(out_dir, "count_robust_camera_single.csv"),
                ["camera", "proj", "thr", "mae", "bias", "precision", "recall", "f1"],
                [[C[i]["group"].split(":")[1], C[i]["proj"], C[i]["cfg"].thr[C[i]["on"].index(1)], Msg["mae"][k, 0], Msg["bias"][k, 0], Msg["p"][k, 0], Msg["r"][k, 0], Msg["f1"][k, 0]]
                 for k, i in enumerate(sg)])
    a_idx = fin["A all3 shared thr"]
    proj_a = C[a_idx]["proj"]
    thr_cam = {}
    for v in names:
        cand = [k for k, i in enumerate(sg) if C[i]["group"] == f"single:{v}" and C[i]["proj"] == proj_a]
        k = max(cand, key=lambda k: Msg["f1"][k, 0])
        thr_cam[v] = C[sg[k]]["cfg"].thr[names.index(v)]
    comp = complementarity(ds, pc, dev, thr_cam, proj_a, reg, vis_fn)
    keys = ["item", "thr", "visible_frac", "recall_all_gt", "recall_if_visible", "unique_hits", "unique_share_of_union", "jaccard_of_hits", "union_recall", "gain_over_best_single", "n_tracks", "precision"]
    write_csv(os.path.join(out_dir, "count_robust_complementarity.csv"), keys, [[r.get(k, "") for k in keys] for r in comp])
    say(f"\nCOMPLEMENTARITY (train+val frames, each camera alone at its best-F1 threshold {thr_cam}, proj={proj_a})")
    for r_ in comp:
        say("  " + " ".join(f"{k}={r_[k]:.3f}" if isinstance(r_[k], float) else f"{k}={r_[k]}" for k in r_))

    # ---- 5. FREEZE, then the single test evaluation --------------------------------------------------------
    frozen = dict(recommended=rec_role, protocol=dict(split_mode="standard_300_200" if std_mode else "block_cv", seed=args.seed, block=eff_block, guard=0 if std_mode else args.guard, split_sizes=sizes, f1_floor=F1_FLOOR,
                  fusion=FUSION, radius=RADIUS, shared_grid=SHARED_GRID, per_camera_grid=CAM_GRID, selection="train: smoothed MAE under F1 floor; val: F1 floor, MAE, simplest within 1 s.e."),
                  finalists={r_: dict(config=c.describe(names), min_views=mv, thr=list(c.thr), proj=c.proj, fusion=c.fusion, radius=c.radius, cameras_on=list(c.on))
                             for r_, (c, mv) in zip(roles, fcfg)},
                  frames={s: split[s] for s in TERMS}, gt_region_from_non_test_gt=list(reg) if reg else None)
    with open(os.path.join(out_dir, "count_robust_config.json"), "w") as fh:
        json.dump(frozen, fh, indent=2)
    say(f"\nFROZEN (config JSON written before any test frame is evaluated): recommended = {rec_role}")
    tabs["test"], gts["test"] = eval_table(ds, pc, split["test"], fcfg, reg, memo)

    # ---- reports ------------------------------------------------------------------------------------------------
    srec, per = [], []
    for si, s in enumerate(TERMS):
        for ri, r_ in enumerate(roles):
            st = frame_stats(tabs[s][ri], gts[s], np.random.RandomState(args.seed + 7))
            c, mv = fcfg[ri]
            srec.append(dict(config=r_, split=s, role="original" if r_.startswith("orig") else ("recommended" if ri == rec else "finalist"),
                             min_views=mv, description=c.describe(names), **st))
            for fi, f in enumerate(split[s]):
                p_, tp, fp, fn = tabs[s][ri, fi]
                per.append([r_, s, f, int(gts[s][fi]), int(p_), int(tp), int(fp), int(fn), int(p_ - gts[s][fi]), int(abs(p_ - gts[s][fi]))])
    cols = list(srec[0].keys())
    write_csv(os.path.join(out_dir, "count_robust_summary.csv"), cols, [[r[k] for k in cols] for r in srec])
    write_csv(os.path.join(out_dir, "count_robust_per_frame.csv"),
                ["config", "split", "frame", "gt_count", "pred_count", "tp", "fp", "fn", "error", "abs_error"], per)

    # matcher audit: original match_idx vs gated matcher, same fused predictions
    aud = []
    for ri, r_ in enumerate(roles):
        for s_ in TERMS:
            to = tg = 0
            for fid in split[s_]:
                gt = ds.gt_points(fid)[:, :2]
                fused, nv = fused_points(ds, pc, fid, fcfg[ri][0], reg, memo)
                pred = fused[nv >= fcfg[ri][1]]
                to += len(match_idx(pred, gt, MATCH_RADIUS)[0])
                tg += len(match_gated(pred, gt, MATCH_RADIUS)[0])
            aud.append([r_, s_, to, tg, tg - to])
    write_csv(os.path.join(out_dir, "count_robust_matcher_audit.csv"), ["config", "split", "tp_original_match_idx", "tp_gated_match", "extra_tp_found"], aud)

    # temporal subsets: terciles of the whole frame range, per split
    cuts = np.percentile(allf, [33.3, 66.7])
    sub = []
    for ri, r_ in enumerate(roles):
        for s in TERMS:
            fr = np.array(split[s])
            ter = np.digitize(fr, cuts)
            for t in range(3):
                m = ter == t
                if m.sum() == 0:
                    continue
                a = agg(tabs[s][ri:ri + 1][:, m], gts[s][m], np.ones((1, int(m.sum()))))
                sub.append([r_, s, f"time_tercile_{t + 1}", int(m.sum()), a["mae"][0, 0], a["bias"][0, 0], a["f1"][0, 0]])
    write_csv(os.path.join(out_dir, "count_robust_subsets.csv"), ["config", "split", "subset", "n_frames", "mae", "bias", "f1"], sub)

    # crop sensitivity on test (recommended, orig E4, A)
    sens = []
    if len(split["test"]) > 0:
        for lab, rg in (("non-test-GT box (used)", reg), ("original all-GT box", reg_all), ("no crop", None)):
            sel = [rec, roles.index("orig E4 selected (view1 off)"), 0]
            t_, g_ = eval_table(ds, pc, split["test"], [fcfg[i] for i in sel], rg, {})
            a = agg(t_, g_, np.ones((1, len(split["test"]))))
            for k, i in enumerate(sel):
                sens.append([roles[i], lab, a["mae"][k, 0], a["bias"][k, 0], a["p"][k, 0], a["r"][k, 0], a["f1"][k, 0]])
    write_csv(os.path.join(out_dir, "count_robust_crop_sensitivity_test.csv"), ["config", "region", "mae", "bias", "precision", "recall", "f1"], sens)

    by = {(r["config"], r["split"]): r for r in srec}
    say("\nRESULTS (every config, same protocol)   [train/val = used for choosing; TEST = held out, evaluated once after the freeze]")
    say(f"{'config':32s} {'split':5s} | MAE  (sd|e|)  NAE    RMSE  bias | Prec  Rec   F1  | maxFrame% LOO-MAE range | boot95% MAE")
    for r_ in roles:
        for s in TERMS:
            x = by[(r_, s)]
            say(f"{r_:32s} {s:5s} | {x['mae']:5.2f} ({x['abs_err_sd']:5.2f}) {x['nae']:5.3f} {x['rmse']:5.2f} {x['bias']:+6.2f} | {x['precision']:.3f} {x['recall']:.3f} {x['f1']:.3f} | "
                f"{100 * x['top_frame_share']:5.1f}%   {x['loo_mae_min']:5.2f}-{x['loo_mae_max']:5.2f} | {x['mae_ci_lo']:5.2f}-{x['mae_ci_hi']:5.2f}")
        say()
    ri_rec, ri_e4, ri_a = rec, roles.index("orig E4 selected (view1 off)"), 0
    if len(split["test"]) > 0:
        for lab, j in (("orig E4 selected", ri_e4), ("A all3 shared thr", ri_a)):
            d = np.abs(tabs["test"][j, :, 0] - gts["test"]) - np.abs(tabs["test"][ri_rec, :, 0] - gts["test"])
            say(f"paired TEST per-frame |error|, {lab} minus recommended: {d.mean():+.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}, {len(d)} frames; positive = recommended better)")
        say("matcher audit (TP found by original match_idx -> gated matcher, test split): " + ", ".join(f"{a[0]}: {a[2]}->{a[3]}" for a in aud if a[1] == "test"))
    gen = [by[(r_, "val")]["mae"] - by[(r_, "train")]["mae"] for r_ in roles]
    say("train->val MAE change per config (overfitting indicator): " + ", ".join(f"{r_}: {g:+.1f}" for r_, g in zip(roles, gen)))
    say("\nLIMITATIONS\n"
        f"  - {len(split['train'])}/{len(split['val'])}/{len(split['test'])} train/val/test frames; frames inside a time block are near-duplicates, so the effective sample size is closer to the\n"
        "    number of blocks than the number of frames. Bootstrap CIs over frames are therefore optimistic. Differences smaller than the CI are not evidence.\n"
        "  - the GT-region crop is an oracle scene prior; it is now derived without test-block GT, but any crop inherits knowledge of where people stand.\n"
        "  - count MAE rewards cancelling false positives against misses; read it together with precision/recall/F1 (low F1 with a low MAE means the count is right for the wrong reasons).\n"
        "  - camera calibration, YOLO weights and fusion algorithm are unchanged by design; poor ground-plane precision (all configs) is a calibration/association limit, not tuned away here.")
    say(f"\nRECOMMENDED (chosen before test): {rec_role}: {fcfg[rec][0].describe(names)} min_views={fcfg[rec][1]}")
    x = by[(rec_role, 'test')]
    say(f"HELD-OUT TEST for it: MAE {x['mae']:.2f} (bootstrap 95% {x['mae_ci_lo']:.2f}-{x['mae_ci_hi']:.2f}) RMSE {x['rmse']:.2f} bias {x['bias']:+.2f} P {x['precision']:.3f} R {x['recall']:.3f} F1 {x['f1']:.3f}")
    best_t = min(roles, key=lambda r_: by[(r_, 'test')]['mae'])
    if best_t != rec_role:
        say(f"note: {best_t} has a lower test MAE ({by[(best_t, 'test')]['mae']:.2f}); that is NOT used to change the choice (selecting on test would be optimising on test).")

    # ---- plots ----------------------------------------------------------------------------------------------------------
    colors = {f: c for f, c in zip(["all3_shared", "all3_percam", "pair_shared", "pair_percam", "single"], plt.cm.tab10.colors)}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for f_, col in colors.items():
        m = fam == f_
        ax.scatter(mae_tr[m], f1_tr[m], s=6, alpha=0.25, color=col, label=f"{f_} (train, all candidates)")
    for i, r_ in enumerate(roles):
        ax.scatter(by[(r_, "val")]["mae"], by[(r_, "val")]["f1"], marker="*" if i != rec else "P", s=120 if i != rec else 170, edgecolor="k", color="none" if r_.startswith("orig") else "gold", zorder=5)
        ax.annotate(r_.split(" ")[0] + " " + r_.split(" ")[1], (by[(r_, "val")]["mae"], by[(r_, "val")]["f1"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("count MAE (people/frame)"); ax.set_ylabel("F1 (1 m match)"); ax.grid(alpha=0.3)
    ax.set_title("Train candidates (dots) and finalists on VAL (stars): low MAE does not imply good F1", fontsize=9)
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "count_robust_mae_vs_f1.png"), dpi=110); plt.close(fig)

    show = [rec_role, "A all3 shared thr", "B all3 per-camera thr", "orig E4 selected (view1 off)"]
    show = list(dict.fromkeys(show))
    fr_all = [(s, f) for s in TERMS for f in split[s]]
    fig, ax = plt.subplots(figsize=(min(40, max(8, 0.5 * len(fr_all))), 4.2))
    w = 0.8 / len(show)
    for k, r_ in enumerate(show):
        ri = roles.index(r_)
        vals = [abs(tabs[s][ri, split[s].index(f), 0] - gts[s][split[s].index(f)]) for s, f in fr_all]
        ax.bar(np.arange(len(fr_all)) + k * w, vals, w, label=r_)
    for s, col in zip(TERMS, ("#dfe8f5", "#e8f5df", "#f5e1df")):
        idx = [i for i, (ss, _) in enumerate(fr_all) if ss == s]
        if idx:
            ax.axvspan(min(idx) - 0.45, max(idx) + 0.85, color=col, alpha=0.6, zorder=0)
            ax.text((min(idx) + max(idx)) / 2, ax.get_ylim()[1] * 0.97, s.upper() + (" (held out)" if s == "test" else ""), ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(fr_all)) + 0.4 - w / 2); ax.set_xticklabels([str(f) for _, f in fr_all], rotation=90, fontsize=7)
    ax.set_ylabel("|count error| (people)"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-frame absolute count error (same frames, same protocol for every config)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "count_robust_per_frame_error.png"), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 0.9 + 0.45 * len(roles)), sharey=True)
    y = np.arange(len(roles))
    for k, s in enumerate(TERMS):
        axes[0].barh(y + (k - 1) * 0.27, [by[(r_, s)]["mae"] for r_ in roles], 0.27, label=s,
                     xerr=None if s != "test" else [[by[(r_, s)]["mae"] - by[(r_, s)]["mae_ci_lo"] for r_ in roles], [by[(r_, s)]["mae_ci_hi"] - by[(r_, s)]["mae"] for r_ in roles]])
        axes[1].barh(y + (k - 1) * 0.27, [by[(r_, s)]["f1"] for r_ in roles], 0.27, label=s)
    axes[0].set_yticks(y); axes[0].set_yticklabels([r_ + (" *" if i == rec else "") for i, r_ in enumerate(roles)], fontsize=7); axes[0].invert_yaxis()
    axes[0].set_xlabel("count MAE (test bars: bootstrap 95% CI)"); axes[1].set_xlabel("F1"); axes[0].legend(fontsize=7)
    for a in axes:
        a.grid(axis="x", alpha=0.3)
    fig.suptitle("train / val / TEST: * = recommended (chosen before test)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "count_robust_split_comparison.png"), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    allk = sorted({"".join(map(str, x[0])) for d in thr_draw.values() for x in d})
    for j, (rule, d) in enumerate(thr_draw.items()):
        fr_ = [np.mean(["".join(map(str, x[0])) == k for x in d]) for k in allk]
        axes[0].bar(np.arange(len(allk)) + (j - 0.5) * 0.4, fr_, 0.4, label=rule)
    axes[0].set_xticks(np.arange(len(allk))); axes[0].set_xticklabels(allk); axes[0].set_xlabel("cameras enabled (" + ",".join(names) + ")"); axes[0].set_ylabel("selection frequency in bootstrap")
    axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
    for k, v in enumerate(names):
        axes[1].hist(a3_thr[:, k] + (k - 1) * 0.012, bins=np.arange(0.275, 0.84, 0.05), alpha=0.5, label=v)
    axes[1].set_xlabel("selected threshold (all-3 per-camera family, per bootstrap resample)"); axes[1].legend(fontsize=7)
    fig.suptitle("Selection stability over resampled train+val frames", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "count_robust_stability.png"), dpi=110); plt.close(fig)

    say(f"\nfiles in {out_dir}: count_robust_split.csv, _config.json, _summary.csv, _per_frame.csv, _subsets.csv, _stability.csv, _camera_single.csv, "
        "_complementarity.csv, _crop_sensitivity_test.csv, _matcher_audit.csv, _report.txt and 4 PNGs")
    with open(os.path.join(out_dir, "count_robust_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return frozen


def main():
    global ASSOC_TOL
    ap = argparse.ArgumentParser(description="Evaluate YOLO person detection on CityStreet")
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-tune", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--tune-frames", default="")
    ap.add_argument("--test-frames", default="")
    ap.add_argument("--conf", type=float, default=None, help="force the final threshold instead of tuning it")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--cache-zip", default=None, help="optional path to a downloaded Colab eval_cache*.zip bundle")
    ap.add_argument("--save-errors", type=int, default=2)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--reproj", action="store_true")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--offsets", action="store_true")
    ap.add_argument("--epipolar", action="store_true")
    ap.add_argument("--density", action="store_true")
    ap.add_argument("--heatmaps", action="store_true")
    ap.add_argument("--heatmap-mode", choices=["auto", "absolute", "relative"], default="auto")
    ap.add_argument("--heat-point", choices=["head", "mid", "feet"], default="mid")
    ap.add_argument("--abs-max", type=float, default=1.0)
    ap.add_argument("--heat-frames", type=int, default=2)
    ap.add_argument("--dist-model", choices=["tsai", "quartic", "official"], default=None)
    ap.add_argument("--refit-views", default="view2,view3")
    ap.add_argument("--assoc-tol", type=float, default=ASSOC_TOL)
    ap.add_argument("--count-exp", action="store_true", help="run the counting-accuracy experiments (confidence, projection, fusion, per-camera); writes eval_outputs/count_experiments/")
    ap.add_argument("--count-robust", action="store_true", help="block-split train/val/test, constrained search, bootstrap stability; writes eval_outputs/count_robust/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=100, help="--count-robust: frames per contiguous time block (whole blocks go to one split)")
    ap.add_argument("--guard", type=int, default=25, help="--count-robust: frames dropped around every split boundary")
    ap.add_argument("--standard-split", action="store_true", help="--count-robust: use standard CityStreet 300/200 split (200 train 636..1034, 100 val 1036..1234, 200 test 1236..1634); writes eval_outputs/count_robust_standard/")
    ap.add_argument("--split-sizes", default=None, help="--count-robust: max frames per train,val,test (-1 = all, 0 = none; default 24,12,16 or -1,-1,-1 with --standard-split)")
    ap.add_argument("--boot", type=int, default=300, help="--count-robust: bootstrap replicates for the stability analysis")
    ap.add_argument("--old-selected", default=os.path.join(OUT_DIR, "count_experiments", "count_exp_selected.json"))
    args = ap.parse_args()
    if args.cache_zip and not args.no_cache:
        ensure_cache_bundles(CACHE_DIR, [args.cache_zip])
    ASSOC_TOL = args.assoc_tol
    if (args.density or args.heatmaps) and not args.dist_model:
        args.dist_model = "tsai"

    base = dict(YOLO)
    if args.model:
        base["model"] = args.model
    if args.device:
        base["device"] = args.device
    ds = CityStreetData(args.data_root)
    if args.dist_model:
        ds.cameras = {v: replace(c, dist_model=args.dist_model) for v, c in ds.cameras.items()}
        print(f"distortion model for all cameras: {args.dist_model}")
    if not len(ds.gt()):
        sys.exit(f"No ground truth found under {args.data_root} (expected {ds.gt_h5})")
    if args.count_robust:  # leakage-aware, constrained re-run of the counting experiments (see run_robust above)
        run_robust(ds, base, args)
        return
    tune, test, usable = pick_frames(ds, args)
    if not (tune or test):
        sys.exit(f"No frames with GT + VIA labels in all views were found ({len(usable)} usable).")
    frames = sorted(set(tune) | set(test))
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"model {base['model']} | tune frames {tune} | test frames {test}")
    print(f"est. detection time without cache: {len(frames) * 3} views (about 40 s/view on CPU, about 1 s/view on GPU)")

    cfg = YoloConfig(**{**base, "conf": SWEEP_MIN})
    dets, _ = detect_all(ds, cfg, frames, not args.no_cache)
    L = build_labels(ds, frames)
    if args.refit:
        L = refit_cameras(ds, L, tune, test or tune, frames, [x.strip() for x in args.refit_views.split(",") if x.strip()])
    if args.oracle:
        oracle_report(ds, L, test or tune)
    if args.reproj:
        reproj_report(ds, L, test or tune)
    if args.offsets:
        offset_report(ds, L, test or tune)
    if args.epipolar:
        epipolar_report(ds, L, test or tune)
    keys_t = [(f, v) for f in tune for v in ds.cameras]
    keys_e = [(f, v) for f in test for v in ds.cameras]
    keys_all = keys_t + keys_e

    n_labels = sum(len(L[k]["pts"]) for k in keys_all)
    out_roi = sum(int((~L[k]["inroi"]).sum()) for k in keys_all)
    print(f"\nlabels: {n_labels} across {len(keys_all)} views | outside camera ROI (unreachable by the ROI filter): {out_roi}")

    tune_sw = sweep(dets, L, keys_t) if keys_t else []
    test_sw = sweep(dets, L, keys_e) if keys_e else []
    if args.conf is not None:
        thr, how = args.conf, "forced by --conf"
    elif tune_sw:
        thr, how = max(tune_sw, key=lambda r: r["f1"])["conf"], "best F1 on tune frames"
    else:
        thr, how = max(test_sw, key=lambda r: r["f1"])["conf"], "best F1 on TEST frames (no tune frames: optimistic)"
    print(f"chosen confidence threshold: {thr} ({how})")
    if args.count_exp:
        if not (tune and test):
            sys.exit("--count-exp needs both tune frames and test frames (it never selects parameters on test frames).")
        run_count_experiments(ds, dets, tune, test, thr, os.path.join(OUT_DIR, "count_experiments"))
        return
    if args.density:
        density_report(ds, dets, tune, test or tune, thr, OUT_DIR)
        return
    if args.heatmaps:
        heatmap_report(ds, dets, tune, test or tune, thr, OUT_DIR, args.heatmap_mode, args.heat_point, args.abs_max, args.heat_frames)
        return
    if tune_sw:
        print_sweep("IMAGE-SPACE SWEEP: tune frames", tune_sw, thr)
    if test_sw:
        print_sweep("IMAGE-SPACE SWEEP: test frames (held out)", test_sw, thr)
    rep_keys = keys_e or keys_t
    rep_sw = test_sw or tune_sw
    at = min(rep_sw, key=lambda r: abs(r["conf"] - thr))
    print(f"\nHEADLINE (image space, {'test' if keys_e else 'tune'} frames, conf {thr}): "
          f"P {at['p']:.3f}  R {at['r']:.3f}  F1 {at['f1']:.3f}  AP~{average_precision(rep_sw):.3f}")

    H, D, hit, view, inroi = collect_label_hits(dets, L, rep_keys, thr)
    _, _, _, rows = image_metrics(dets, L, rep_keys, thr, detail=True)
    rel = []
    for k, bt, m, _ in rows:
        for i, j in m:
            rel.append((L[k]["pts"][j, 1] - bt[i, 1]) / max(bt[i, 3] - bt[i, 1], 1.0))
    rel_med = float(np.median(rel)) if rel else float("nan")
    print(f"label position inside matched boxes (0=top, 1=bottom): {rel_med:.2f}"
          f"  ({'looks like HEAD labels' if rel_med < 0.3 else 'looks like body-centre labels: size/ground estimates are biased'})")

    near, missed = near_miss_stats(rows, L)
    if missed:
        print(f"missed labels: {missed} | of these {near} ({fmt_pct(near / missed).strip()}) have an UNMATCHED box right next to them"
              " -> the person was found but the label fell outside the box (label/box alignment), not a true miss")

    size_tbl = recall_by(H, hit, SIZE_BINS)
    print("\nRECALL BY EXPECTED PERSON HEIGHT IN IMAGE")
    for lo, hi, n, r in size_tbl:
        print(f"  {lo:4.0f}-{hi if hi < 1e8 else 'inf':>4} px : recall {fmt_pct(r)}  (n={n})")
    dist_edges = [0, 15, 25, 35, 50, 1e9]
    dist_tbl = recall_by(D, hit, dist_edges)
    print("RECALL BY DISTANCE FROM CAMERA")
    for lo, hi, n, r in dist_tbl:
        print(f"  {lo:4.0f}-{hi if hi < 1e8 else 'inf':>4} m  : recall {fmt_pct(r)}  (n={n})")
    print("RECALL BY CAMERA")
    for v in ds.cameras:
        m = view == v
        print(f"  {v}: recall {fmt_pct(float(hit[m].mean()) if m.any() else float('nan'))}  (n={int(m.sum())})")
    write_csv(os.path.join(OUT_DIR, "size_recall.csv"), ["h_lo_px", "h_hi_px", "n_labels", "recall"], size_tbl)
    write_csv(os.path.join(OUT_DIR, "conf_sweep.csv"), ["split", "conf", "boxes", "labels", "tp", "fp", "fn", "precision", "recall", "f1"],
              [[s, r["conf"], r["boxes"], r["labels"], r["tp"], r["fp"], r["fn"], r["p"], r["r"], r["f1"]]
               for s, sw in (("tune", tune_sw), ("test", test_sw)) for r in sw])

    gframes = test or tune
    print(f"\nGROUND-PLANE EVALUATION ({'test' if test else 'tune'} frames {gframes}, conf {thr}, "
          f"fuse {FUSE_RADIUS} m, match {MATCH_RADIUS} m)")
    reg = gt_region(ds)
    print(f"  predictions clipped to GT region x [{reg[0]:.1f}, {reg[1]:.1f}] y [{reg[2]:.1f}, {reg[3]:.1f}] (head/noclip row is unclipped); triang = height-aware association, tol {ASSOC_TOL} m")
    print("  projection    min_views |   TP   FP   FN   Prec   Rec    F1 | count MAE  RMSE  bias  rel.err | median loc err")
    store, gt_counts, view_tbl, tri_tbl = {}, {}, [], []
    variants = [("head", "head", True), ("head/noclip", "head", False), ("feet", "feet", True), ("triang", "tri", True)]
    for label, mode, clip in variants:
        res, gt_vis = ground_eval(ds, dets, gframes, thr, mode, clip=clip)
        store[label] = (res, gt_vis)
        for mv, r in res.items():
            p, rc, f1 = prf(r["tp"], r["fp"], r["fn"])
            e = np.array(r["err"], float)
            rel_e = float(np.mean(np.abs(e) / np.maximum(np.array(r["gt"], float), 1))) if len(e) else float("nan")
            print(f"  {label:12s}  {mv:9d} | {r['tp']:4d} {r['fp']:4d} {r['fn']:4d}  {p:.3f} {rc:.3f} {f1:.3f} | "
                  f"{np.mean(np.abs(e)):9.1f} {np.sqrt(np.mean(e ** 2)):5.1f} {np.mean(e):+5.1f}  {fmt_pct(rel_e)} | "
                  f"{(np.median(r['d']) if r['d'] else float('nan')):.2f} m")
        if label in ("head", "triang"):
            vis = np.array(gt_vis) if gt_vis else np.zeros((0, 2), int)
            tbl = []
            for k in range(0, 4):
                m = vis[:, 0] == k if len(vis) else np.zeros(0, bool)
                tbl.append((k, int(m.sum()), float(vis[m, 1].mean()) if m.any() else float("nan")))
            if label == "head":
                gt_counts = {mv: (r["gt"], r["pred"]) for mv, r in res.items()}
                view_tbl = tbl
            else:
                tri_tbl = tbl
    print("GROUND-PLANE RECALL vs NUMBER OF CAMERAS THAT CAN SEE THE PERSON (min_views=1)")
    for (k, n, r), (_, _, r2) in zip(view_tbl, tri_tbl):
        print(f"  {k} camera(s): head {fmt_pct(r)} | triang {fmt_pct(r2)}  (n={n})")

    pf = []
    for fid in frames:
        row = [fid, "tune" if fid in tune else "test", len(ds.gt_points(fid))]
        for v in ds.cameras:
            k = (fid, v)
            tp, fp, fn = image_metrics(dets, L, [k], thr)
            row += [int((dets[k][1] >= thr).sum()), tp, fp, fn]
        r1, _ = ground_eval(ds, dets, [fid], thr, "head")
        row += [r1[1]["pred"][0] if r1[1]["pred"] else 0, r1[2]["pred"][0] if r1[2]["pred"] else 0]
        pf.append(row)
    hdr = ["frame", "split", "gt_count"] + [f"{v}_{x}" for v in ds.cameras for x in ("boxes", "tp", "fp", "fn")] + ["pred_minviews1", "pred_minviews2"]
    write_csv(os.path.join(OUT_DIR, "per_frame.csv"), hdr, pf)

    plot_summary(os.path.join(OUT_DIR, "summary.png"), tune_sw, test_sw, thr, size_tbl, gt_counts, view_tbl, dist_tbl, "test" if test else "tune")
    if args.save_errors > 0:
        save_error_overlays(ds, dets, L, gframes, thr, os.path.join(OUT_DIR, "errors"), args.save_errors)

    weak = [(lo, hi, r) for lo, hi, n, r in size_tbl if n >= 10 and r == r]
    print("\nREADING THE RESULTS")
    if weak:
        lo, hi, r = min(weak, key=lambda x: x[2])
        print(f"  weakest size bucket: {lo:.0f}-{hi if hi < 1e8 else 'inf'} px with recall {fmt_pct(r)}"
              + ("  -> small people limit accuracy: try --tile 640 --tile-imgsz 960 style settings or a larger model" if r < 0.7 else ""))
    print(f"  count bias at min_views=1: {np.mean(store['head'][0][1]['err']):+.1f} people/frame"
          " (positive = over-count: duplicates/false positives; negative = missed people)")
    print(f"  outputs written to {OUT_DIR}/  (summary.png, conf_sweep.csv, size_recall.csv, per_frame.csv, errors/)")

    if args.compare:
        compare_strategies(ds, base, frames, L, not args.no_cache)


if __name__ == "__main__":
    main()