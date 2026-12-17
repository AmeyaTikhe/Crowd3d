from __future__ import annotations

import argparse
import os
import queue
import re
import sys
import threading
import time
import types
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_yolo as ev
import geometry_cov as gc
from crowd3d.crowd3d_all import (VIEW_TO_CAMERA_DIR, CityStreetData, GroundGrid, PersonDetector, YoloConfig,
                                 ground_density)

TILE_W, TILE_H, PANEL_W, GROUND_ZOOM = 560, 315, 360, 4
REL_BGR = np.array([(160, 237, 255), (76, 178, 254), (60, 141, 253), (28, 26, 227), (38, 0, 128)], np.uint8)
REL_EDGES = [0.5, 0.75, 0.9, 0.97]
REL_NAMES = ["lowest 50% of occupied area", "next 25%", "next 15%", "next 7%", "hottest 3%"]
POINT_MODES = {"head": ("top", ev.HEAD_H), "mid": ("mid", ev.HEAD_H / 2.0), "feet": ("bottom", 0.0)}


def colorize(d, mode, valid, abs_max, ref):
    if mode == "absolute":
        u8 = (np.clip(d / abs_max, 0, 1) * 255).astype(np.uint8)
        return cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), valid & (d >= 0.02)
    occ = valid & (d >= ev.OCCUPIED)
    if ref.size == 0:
        return np.zeros(d.shape + (3,), np.uint8), np.zeros_like(occ)
    band = np.digitize(np.searchsorted(ref, d, side="right") / ref.size, REL_EDGES)
    return REL_BGR[band], occ


def blend(base, bgr, a, alpha):
    out = base.copy()
    out[a] = ((1 - alpha) * base[a] + alpha * bgr[a]).astype(np.uint8)
    return out


def text(img, s, org, scale=0.55, color=(235, 235, 235), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def list_frame_ids(ds, spec, step):
    avail = None
    for d in VIEW_TO_CAMERA_DIR.values():
        p = os.path.join(ds.images_dir, d)
        if not os.path.isdir(p):
            sys.exit(f"Frame folder not found: {p}")
        ids = {int(m.group(1)) for fn in os.listdir(p) for m in [re.match(r"frame_(\d+)\.jpg$", fn)] if m}
        avail = ids if avail is None else avail & ids
    ids = sorted(avail)
    if spec:
        if ":" in spec:
            a, b = [int(x) for x in spec.split(":")[:2]]
            ids = [f for f in ids if a <= f <= b]
        else:
            want = {int(x) for x in spec.split(",") if x.strip()}
            ids = [f for f in ids if f in want]
    return ids[:: max(1, step)]


def dataset_source(ds, ids):
    for fid in ids:
        yield fid, ds.load_frame_images(fid)


def video_source(paths, views, skip):
    caps = [cv2.VideoCapture(p) for p in paths]
    try:
        i = 0
        while True:
            imgs = {}
            for v, cap in zip(views, caps):
                ok, im = cap.read()
                if not ok:
                    return
                if im.shape[1] != 2704 or im.shape[0] != 1520:
                    im = cv2.resize(im, (2704, 1520))
                imgs[v] = im
            if i % max(1, skip) == 0:
                yield i, imgs
            i += 1
    finally:
        for cap in caps:
            cap.release()


class Live:
    def __init__(self, ds, args, get_dets):
        self.ds, self.args, self.get_dets = ds, args, get_dets
        self.grid = GroundGrid()
        g = self.grid
        self.ny, self.nx = g.shape
        self.cell2 = g.cell ** 2
        self.views = list(ds.cameras)
        self.reg = ev.gt_region(ds) if len(ds.gt()) else (g.x_min, g.x_max, g.y_min, g.y_max)
        xs = g.x_min + (np.arange(self.nx) + 0.5) * g.cell
        ys = g.y_min + (np.arange(self.ny) + 0.5) * g.cell
        r = self.reg
        self.mask = (ys[:, None] >= r[2]) & (ys[:, None] <= r[3]) & (xs[None, :] >= r[0]) & (xs[None, :] <= r[1])
        self.which, self.z = POINT_MODES[args.point]
        self.index = {v: self._pixel_index(ds.cameras[v]) for v in self.views}
        self.scale = {v: 1.0 for v in self.views}
        self.maps = {}
        self.fused_map = None
        self.mode = args.mode if args.mode != "auto" else "absolute"
        self.raw_history = []
        self.history = []

    def _pixel_index(self, cam, stride=8):
        uu, vv = np.meshgrid(np.arange(0, cam.img_w, stride) + stride / 2, np.arange(0, cam.img_h, stride) + stride / 2)
        G, ok = cam.backproject_ground(np.column_stack([uu.ravel(), vv.ravel()]), 0.0)
        with np.errstate(all="ignore"):
            ix = np.floor((G[:, 0] - self.grid.x_min) / self.grid.cell)
            iy = np.floor((G[:, 1] - self.grid.y_min) / self.grid.cell)
        inb = ok & np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix, iy = np.where(inb, ix, 0).astype(int), np.where(inb, iy, 0).astype(int)
        inb &= self.mask[iy, ix]
        return iy.reshape(uu.shape), ix.reshape(uu.shape), inb.reshape(uu.shape)

    def points(self, v, boxes, scores):
        b = boxes[scores >= self.args.conf]
        if not len(b):
            return np.zeros((0, 2))
        y = b[:, 1] if self.which == "top" else (b[:, 3] if self.which == "bottom" else (b[:, 1] + b[:, 3]) / 2)
        p, ok = self.ds.cameras[v].backproject_ground(np.column_stack([(b[:, 0] + b[:, 2]) / 2, y]), self.z)
        xy = p[:, :2][ok]
        return xy[ev.in_region(xy, self.reg)]

    def calibrate(self, tune, dets):
        for v in self.views:
            g = sum(len(self.ds.gt_points(f)) for f in tune)
            p = sum(len(self.points(v, *dets[(f, v)])) for f in tune)
            self.scale[v] = g / p if g and p else 1.0

    def _fuse_points_cov(self, dets):
        a = self.args
        per_view = {}
        for v in self.views:
            b, s = dets[v]
            keep = s >= a.conf
            if not np.any(keep):
                continue
            xy, Sig, val = gc.ground_covariance(self.ds.cameras[v], b[keep], Z0=self.z, sigma_cal=0.20)
            per_view[v] = (xy, Sig, s[keep], val)
        if not per_view:
            return np.zeros((0, 2), dtype=float)
        fxy, nv, msc, details = gc.fuse_views_covariance(per_view, return_details=True)
        single_thr = {"view1": a.v1_conf, "view2": None, "view3": None}
        fxy, _, _, _ = gc.filter_fused_clusters(
            fxy, nv, msc, details, single_thr=single_thr, multi_thr=getattr(a, "multi_thr", 0.0)
        )
        return fxy[ev.in_region(fxy, self.reg)] if len(fxy) else np.zeros((0, 2), dtype=float)

    def _smooth_count(self, raw_count: float) -> float:
        self.raw_history.append(raw_count)
        mode = getattr(self.args, "count_smooth", "ema")
        if mode == "ema":
            if not self.history:
                return raw_count
            return 0.70 * raw_count + 0.30 * self.history[-1]
        if mode == "median":
            return float(np.median(self.raw_history[-3:]))
        return raw_count

    def step(self, fid, imgs, dets, elapsed, idx=0, total=0, buf=0):
        a = self.args
        for v in self.views:
            b, s = dets[v]
            new = self.scale[v] * ground_density(self.points(v, b, s), self.grid, a.sigma)
            old = self.maps.get(v)
            self.maps[v] = new if old is None or a.smooth <= 0 else (1 - a.smooth) * new + a.smooth * old
        if getattr(a, "fusion", "cov") == "cov":
            fused_xy = self._fuse_points_cov(dets)
            fused_new = ground_density(fused_xy, self.grid, a.sigma)
            self.fused_map = (
                fused_new if self.fused_map is None or a.smooth <= 0
                else (1 - a.smooth) * fused_new + a.smooth * self.fused_map
            )
            fused = self.fused_map
            raw_count = float(len(fused_xy))
        else:
            fused = sum(self.maps.values()) / len(self.views)
            raw_count = float((fused * self.mask).sum() * self.cell2)
        occ = self.mask & (fused >= ev.OCCUPIED)
        vals = fused[occ]
        p90 = float(np.percentile(vals, 90)) if vals.size else 0.0
        count = self._smooth_count(raw_count)
        peak = float((fused * self.mask).max())
        if a.mode == "auto":
            if self.mode == "absolute" and p90 >= 0.72:
                self.mode = "relative"
            elif self.mode == "relative" and p90 < 0.60:
                self.mode = "absolute"
        else:
            self.mode = a.mode
        self.history.append(count)
        gt_n = len(self.ds.gt_points(fid)) if len(self.ds.gt()) else 0
        return self.render(fid, imgs, fused, dict(count=count, p90=p90, peak=peak, gt=gt_n, sec=elapsed, idx=idx, total=total, buf=buf))

    def ref_of(self, d):
        return np.sort(d[self.mask & (d >= ev.OCCUPIED)])

    def _draw_cameras(self, ground):
        """Draw approximate camera positions and viewing directions on the ground-plane map."""
        g = self.grid
        H, W = ground.shape[:2]
        cam_colors = {
            "view1": (255, 220, 80),   # cyan-sky (BGR)
            "view2": (100, 255, 160),  # mint green
            "view3": (255, 140, 230),  # light magenta
        }
        margin_x, top_m, bot_m = 22, 46, 30
        for v in self.views:
            cam = self.ds.cameras[v]
            C = (-cam.R.T @ cam.t) / 1000.0
            fwd = cam.R.T @ np.array([0.0, 0.0, 1.0])
            fxy = fwd[:2]
            fnorm = float(np.linalg.norm(fxy))
            if fnorm < 1e-6:
                continue
            u = fxy / fnorm
            raw_px = (C[0] - g.x_min) / g.cell * GROUND_ZOOM
            raw_py = (C[1] - g.y_min) / g.cell * GROUND_ZOOM
            off_map = not (margin_x <= raw_px <= W - margin_x and top_m <= raw_py <= H - bot_m)
            px = int(np.clip(raw_px, margin_x, W - margin_x))
            py = int(np.clip(raw_py, top_m, H - bot_m))
            col = cam_colors.get(v, (235, 235, 235))

            # Translucent FOV cone (32 deg half-angle, 55 px reach)
            fov_len = 58.0
            ang = np.arctan2(u[1], u[0])
            da = np.deg2rad(28.0)
            p_l = (int(px + fov_len * np.cos(ang - da)), int(py + fov_len * np.sin(ang - da)))
            p_r = (int(px + fov_len * np.cos(ang + da)), int(py + fov_len * np.sin(ang + da)))
            overlay = ground.copy()
            cv2.fillConvexPoly(overlay, np.array([(px, py), p_l, p_r], np.int32), col, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.16, ground, 0.84, 0, ground)
            cv2.line(ground, (px, py), p_l, col, 1, cv2.LINE_AA)
            cv2.line(ground, (px, py), p_r, col, 1, cv2.LINE_AA)

            # Viewing-direction arrow + camera marker
            tip = (int(px + 34 * u[0]), int(py + 34 * u[1]))
            cv2.arrowedLine(ground, (px, py), tip, col, 2, cv2.LINE_AA, tipLength=0.32)
            cv2.circle(ground, (px, py), 6, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(ground, (px, py), 6, col, 2, cv2.LINE_AA)

            # Readable label placed away from borders
            lbl = f"{v}" + (" (edge)" if off_map else "")
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx = px + 10 if px < W - tw - 24 else px - tw - 10
            ly = py - 10 if py > top_m + 14 else py + th + 12
            lx = int(np.clip(lx, 6, W - tw - 6))
            ly = int(np.clip(ly, th + 28, H - 22))
            cv2.rectangle(ground, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 3), (20, 20, 20), -1)
            text(ground, lbl, (lx, ly), 0.45, col, 1)

    def render(self, fid, imgs, fused, st):
        a, mode = self.args, self.mode
        tiles, originals = [], []
        for v in self.views:
            raw = cv2.resize(imgs[v], (TILE_W, TILE_H))
            o = raw.copy()
            text(o, f"{v} original", (8, 22), 0.6, (255, 255, 255), 2)
            originals.append(o)
            img = raw
            iy, ix, inb = self.index[v]
            d = np.where(inb, self.maps[v][iy, ix], 0.0)
            bgr, m = colorize(d, mode, inb, a.abs_max, self.ref_of(self.maps[v]))
            bgr = cv2.resize(bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
            m = cv2.resize(m.astype(np.uint8), (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST) > 0
            img = blend(img, bgr, m, 0.6)
            text(img, f"{v} with heatmap", (8, 22), 0.6, (255, 255, 255), 2)
            tiles.append(img)
        height = TILE_H * 3
        left = np.vstack(tiles)
        if not getattr(a, "no_originals", False):
            left = np.hstack([np.vstack(originals), left])

        base = np.full((self.ny, self.nx, 3), 27, np.uint8)
        bgr, m = colorize(fused, mode, self.mask, a.abs_max, self.ref_of(fused))
        ground = cv2.resize(blend(base, bgr, m, 0.95), (self.nx * GROUND_ZOOM, self.ny * GROUND_ZOOM), interpolation=cv2.INTER_LINEAR)
        g = self.grid
        for x in range(int(np.ceil(g.x_min / 10)) * 10, int(g.x_max) + 1, 10):
            px = int((x - g.x_min) / g.cell * GROUND_ZOOM)
            cv2.line(ground, (px, 0), (px, ground.shape[0]), (70, 70, 70), 1)
            text(ground, f"{x} m", (px + 3, ground.shape[0] - 6), 0.4, (150, 150, 150))
        for y in range(int(np.ceil(g.y_min / 10)) * 10, int(g.y_max) + 1, 10):
            py = int((y - g.y_min) / g.cell * GROUND_ZOOM)
            cv2.line(ground, (0, py), (ground.shape[1], py), (70, 70, 70), 1)
            text(ground, f"{y} m", (4, py - 4), 0.4, (150, 150, 150))
        if a.show_gt and len(self.ds.gt()):
            for X, Y in self.ds.gt_points(fid)[:, :2]:
                cv2.circle(ground, (int((X - g.x_min) / g.cell * GROUND_ZOOM), int((Y - g.y_min) / g.cell * GROUND_ZOOM)), 3, (255, 255, 255), -1)
        self._draw_cameras(ground)
        text(ground, f"fused ground-plane heatmap ({mode} scale)", (8, 22), 0.6, (255, 255, 255), 2)
        pad = max(0, height - ground.shape[0])
        mid = np.vstack([ground, np.full((pad, ground.shape[1], 3), 27, np.uint8)]) if pad else ground[:height]

        panel = np.full((height, PANEL_W, 3), 35, np.uint8)
        y = 30
        prog = f"  ({st['idx']}/{st['total']})" if st["total"] else ""
        cs_mode = getattr(a, "count_smooth", "none")
        cs_tag = f" ({cs_mode})" if cs_mode != "none" else ""
        for s, sc, col in ((f"frame {fid}{prog}", 0.7, (255, 255, 255)),
                           (f"detection {st['sec']:.1f} s/frame" + (f", {st['buf']} frames buffered" if getattr(a, "prefetch", 0) > 0 else ""), 0.5, (180, 180, 180)),
                           (f"scale: {mode}" + (" (auto)" if a.mode == "auto" else ""), 0.6, (80, 220, 255)),
                           (f"people (fused{cs_tag}): {st['count']:.0f}", 0.65, (255, 255, 255)),
                           (f"ground truth: {st['gt']}" if st["gt"] else "ground truth: n/a", 0.55, (180, 180, 180)),
                           (f"busiest 10%: {st['p90']:.2f} /m2  level {ev.los_letter(st['p90'])}", 0.55, (255, 255, 255)),
                           (f"peak: {st['peak']:.2f} /m2", 0.55, (255, 255, 255))):
            text(panel, s, (12, y), sc, col, 1)
            y += 32
        hist = np.array(self.history[-150:])
        text(panel, "people over time", (12, y + 8), 0.5, (180, 180, 180))
        top, bot = y + 20, y + 120
        if len(hist) > 1:
            lo, hi = float(hist.min()), max(float(hist.max()), float(hist.min()) + 1.0)
            pts = np.column_stack([12 + np.arange(len(hist)) * (PANEL_W - 24) / max(len(hist) - 1, 1), bot - (hist - lo) / (hi - lo) * (bot - top)]).astype(np.int32)
            cv2.polylines(panel, [pts], False, (80, 220, 255), 2, cv2.LINE_AA)
            text(panel, f"{hi:.0f}", (PANEL_W - 50, top + 10), 0.4, (150, 150, 150))
            text(panel, f"{lo:.0f}", (PANEL_W - 50, bot), 0.4, (150, 150, 150))
        y = bot + 40
        if mode == "absolute":
            text(panel, f"people per m2 (0 to {a.abs_max:.1f})", (12, y), 0.5, (200, 200, 200))
            bar_top, bar_h = y + 14, 260
            grad = np.linspace(255, 0, bar_h).astype(np.uint8)[:, None]
            bar = cv2.applyColorMap(np.repeat(grad, 36, axis=1), cv2.COLORMAP_TURBO)
            panel[bar_top:bar_top + bar_h, 12:48] = bar
            for i, e in enumerate(ev.LOS_EDGES):
                if e <= a.abs_max:
                    py = int(bar_top + (1 - e / a.abs_max) * bar_h)
                    cv2.line(panel, (12, py), (56, py), (255, 255, 255), 1)
                    text(panel, f"{e:.2f}  {ev.LOS_LETTERS[i]}|{ev.LOS_LETTERS[i + 1]}", (62, py + 4), 0.45, (220, 220, 220))
            text(panel, "0", (62, bar_top + bar_h), 0.45, (220, 220, 220))
        else:
            text(panel, "busier than elsewhere in this frame", (12, y), 0.5, (200, 200, 200))
            ref = self.ref_of(fused)
            for k in range(5):
                py = y + 20 + k * 30
                cv2.rectangle(panel, (12, py), (40, py + 20), tuple(int(c) for c in REL_BGR[k]), -1)
                lo = ref[int(REL_EDGES[k - 1] * ref.size)] if k > 0 and ref.size else 0.0
                text(panel, REL_NAMES[k] + (f"  >= {lo:.2f}" if k > 0 else ""), (48, py + 15), 0.42, (220, 220, 220))
        return np.hstack([left, mid, panel])


def build_detector(args, ds):
    base = dict(ev.YOLO)
    if args.fast:
        base.update(model="yolo11s.pt", use_tiles=False, imgsz_full=960)
    if args.model:
        base["model"] = args.model
    if args.device:
        base["device"] = args.device
    cfg = YoloConfig(**{**base, "conf": ev.SWEEP_MIN})
    tag = ev.cfg_tag(cfg)
    ev.ensure_cache_bundles(ev.CACHE_DIR)
    os.makedirs(ev.CACHE_DIR, exist_ok=True)
    holder = {}
    det_lock = threading.Lock()

    def path(fid, v):
        return os.path.join(ev.CACHE_DIR, f"{tag}_{fid}_{v}.npz")

    def cached(fid, v):
        return os.path.exists(path(fid, v))

    def ensure():
        with det_lock:
            if "det" not in holder:
                holder["det"] = PersonDetector(cfg)
            return holder["det"]

    def get_dets(fid, v, img):
        p = path(fid, v)
        if os.path.exists(p):
            try:
                with np.load(p) as d:
                    return np.array(d["boxes"]), np.array(d["scores"])
            except Exception:
                pass
        if img is None:
            raise FileNotFoundError(f"Missing cached detections for frame {fid} {v}: {p}")
        det = ensure()
        b, s = det.detect(img, ds.roi.get(v))
        tmp = os.path.join(ev.CACHE_DIR, f".tmp_{tag}_{fid}_{v}_{os.getpid()}_{threading.get_ident()}.npz")
        try:
            np.savez(tmp, boxes=b, scores=s)
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return b, s

    get_dets.ensure = ensure
    return cfg, get_dets, cached


def precompute(ds, ids, get_dets, cached):
    todo = [f for f in ids if not all(cached(f, v) for v in ds.cameras)]
    print(f"{len(ids)} frames selected, {len(todo)} still need detection (the rest are already cached)", flush=True)
    if todo:
        get_dets.ensure()
    t0 = time.time()
    views = list(ds.cameras)
    for k, fid in enumerate(todo, 1):
        imgs = ds.load_frame_images(fid)
        for vi, v in enumerate(views, 1):
            if not cached(fid, v):
                print(f"  [{k}/{len(todo)}] detecting frame {fid} {v} ({vi}/{len(views)})...", flush=True)
            get_dets(fid, v, imgs[v])
        el = time.time() - t0
        print(f"[{k}/{len(todo)}] frame {fid} | {el / k:.1f} s per frame | about {(len(todo) - k) * el / k / 60:.0f} min left", flush=True)


def _configure_cpu_threads():
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    try:
        import torch
        if not torch.cuda.is_available():
            n = max(1, (os.cpu_count() or 4) - 2)
            if torch.get_num_threads() > n:
                torch.set_num_threads(n)
    except Exception:
        pass


def run(args, ds, source, get_dets, calib=None, total=0, cached=None):
    live = Live(ds, args, get_dets)
    if calib:
        live.calibrate(*calib)
        print("count correction per camera: " + ", ".join(f"{v} x{s:.2f}" for v, s in live.scale.items()), flush=True)
    stop = threading.Event()
    prefetch = getattr(args, "prefetch", 0)
    if prefetch > 0:
        _configure_cpu_threads()
    q, it, worker_thread = None, None, None
    prog_lock = threading.Lock()
    prog = dict(fid=None, view="", vi=0, nv=len(live.views), frame_t0=0.0, is_cached=True)

    def put_q(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    if prefetch > 0:
        q = queue.Queue(maxsize=prefetch)

        def worker():
            try:
                for fid, imgs in source:
                    if stop.is_set():
                        return
                    t0 = time.time()
                    dets = {}
                    for vi, v in enumerate(live.views, 1):
                        if stop.is_set():
                            return
                        hit = cached(fid, v) if cached is not None else False
                        with prog_lock:
                            prog.update(fid=fid, view=v, vi=vi, nv=len(live.views), frame_t0=t0, is_cached=hit)
                        dets[v] = get_dets(fid, v, imgs[v])
                    with prog_lock:
                        prog.update(fid=None, view="", vi=0, is_cached=True)
                    if not put_q((fid, imgs, dets, time.time() - t0)):
                        return
                put_q(None)
            except Exception as e:
                put_q(e)

        worker_thread = threading.Thread(target=worker, daemon=True)
        worker_thread.start()
    else:
        def sync_items():
            for fid, imgs in source:
                t0 = time.time()
                yield fid, imgs, {v: get_dets(fid, v, imgs[v]) for v in live.views}, time.time() - t0

        it = sync_items()

    state = dict(writer=None, window=not args.no_window, shown=False, paused=False, fid=0)
    last = {"canvas": None, "wait_msg": None}

    def ui(canvas, redraw=True):
        if not state["window"]:
            return False
        try:
            if redraw and canvas is not None:
                cv2.imshow("crowd heatmap", canvas)
                state["shown"] = True
            key = cv2.waitKey(1) & 0xFF
            if state["shown"] and cv2.getWindowProperty("crowd heatmap", cv2.WND_PROP_VISIBLE) < 1:
                return True
        except cv2.error:
            print("No display available (this OpenCV build has no window support); continuing without a window.")
            state["window"] = False
            return False
        if key in (ord("q"), 27):
            return True
        if key == ord(" "):
            state["paused"] = not state["paused"]
        if key == ord("m") and args.mode == "auto":
            live.mode = "relative" if live.mode == "absolute" else "absolute"
        if key == ord("s") and last["canvas"] is not None:
            out = os.path.join(ev.OUT_DIR, f"live_snapshot_{state['fid']}.png")
            os.makedirs(ev.OUT_DIR, exist_ok=True)
            cv2.imwrite(out, last["canvas"])
            print(f"saved {out}")
        return False

    def wait_message():
        with prog_lock:
            fid = prog["fid"]
            view = prog["view"]
            vi = prog["vi"]
            nv = prog["nv"]
            ft0 = prog["frame_t0"]
            hit = prog["is_cached"]
        if fid is not None and not hit:
            el = max(0, int(time.time() - ft0))
            return f"detecting frame {fid} ({view} {vi}/{nv}, {el}s) - press q to quit"
        return "waiting for YOLO detection on the next frame..."

    def waiting_canvas(msg):
        base = last["canvas"].copy() if last["canvas"] is not None else np.zeros((360, 900, 3), np.uint8)
        h = base.shape[0]
        cv2.rectangle(base, (0, max(0, h - 44)), (base.shape[1], h), (20, 20, 20), -1)
        text(base, msg, (16, h - 14), 0.75, (80, 220, 255), 2)
        return base

    def fetch():
        if q is None:
            nxt = next(it, None)
            return ("end", None) if nxt is None else ("item", nxt)
        last["wait_msg"] = None
        last_log_t = time.time()
        while True:
            try:
                nxt = q.get(timeout=0.05)
            except queue.Empty:
                msg = wait_message()
                redraw = (msg != last["wait_msg"])
                if redraw:
                    last["wait_msg"] = msg
                if time.time() - last_log_t >= 15.0:
                    print(f"  ... {msg}", flush=True)
                    last_log_t = time.time()
                if ui(waiting_canvas(msg) if (redraw and state["window"]) else None, redraw=redraw):
                    return ("quit", None)
                continue
            if nxt is None:
                return ("end", None)
            if isinstance(nxt, Exception):
                return ("error", nxt)
            return ("item", nxt)

    period = 1.0 / args.fps if args.fps > 0 else 0.0
    n, reason = 0, "end of the frames"
    try:
        while True:
            t0 = time.time()
            if not state["paused"] or last["canvas"] is None:
                kind, data = fetch()
                if kind == "quit":
                    reason = "q pressed"
                    break
                if kind == "end":
                    reason = f"reached the end of the {n} frames"
                    break
                if kind == "error":
                    stop.set()
                    raise data
                fid, imgs, dets, sec = data
                canvas = live.step(fid, imgs, dets, sec, idx=n + 1, total=total, buf=q.qsize() if q else 0)
                if args.display_scale != 1.0:
                    canvas = cv2.resize(canvas, None, fx=args.display_scale, fy=args.display_scale, interpolation=cv2.INTER_AREA)
                last["canvas"], state["fid"] = canvas, fid
                n += 1
                if n == 1 or n % 10 == 0 or sec >= 2.0:
                    print(f"frame {fid} shown ({n}{'/' + str(total) if total else ''}) | detection {sec:.1f} s | buffered {q.qsize() if q else 0}", flush=True)
                if args.save and state["writer"] is None:
                    state["writer"] = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), max(args.fps, 1.0), (canvas.shape[1], canvas.shape[0]))
                if state["writer"] is not None:
                    state["writer"].write(canvas)
            if ui(last["canvas"], redraw=True):
                reason = "q pressed"
                break
            if args.max_frames and n >= args.max_frames:
                reason = "--max-frames reached"
                break
            rest = period - (time.time() - t0)
            if rest > 0:
                time.sleep(rest)
    finally:
        stop.set()
        if worker_thread is not None:
            worker_thread.join(timeout=1.0)
        if state["writer"] is not None:
            state["writer"].release()
            print(f"video saved to {args.save}")
        if state["window"]:
            cv2.destroyAllWindows()
    print(f"stopped: {reason} | {n} frames shown")


def main():
    ap = argparse.ArgumentParser(description="Live crowd density heatmaps for the three CityStreet cameras")
    ap.add_argument("--data-root", default=ev.DATA_ROOT)
    ap.add_argument("--videos", nargs=3, metavar=("VIEW1", "VIEW2", "VIEW3"), default=None, help="use three synchronised video files instead of the frame folders")
    ap.add_argument("--video-skip", type=int, default=1)
    ap.add_argument("--frames", default=f"{ev.TEST_RANGE[0]}:{ev.TEST_RANGE[1]}", help="START:END or a comma list of frame numbers")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--fps", type=float, default=10.0, help="cap on playback speed; slower if detection is slower")
    ap.add_argument("--prefetch", type=int, default=6, help="frames detected ahead in a background thread (0 = off)")
    ap.add_argument("--precompute", action="store_true", help="detect all selected frames first (with progress and time left), then play")
    ap.add_argument("--cached-only", action="store_true", help="only play frames whose detections are already cached in eval_cache")
    ap.add_argument("--loop", action="store_true", help="start again when the frames run out")
    ap.add_argument("--conf", type=float, default=None, help="pre-fusion confidence threshold (default: 0.30 for fine-tuned *_ft models, 0.10 otherwise)")
    ap.add_argument("--v1-conf", type=float, default=None, help="view1 singleton confidence threshold (default: 0.30 for *_ft models, 0.15 otherwise)")
    ap.add_argument("--multi-thr", type=float, default=0.0, help="minimum mean score for 2-view fused clusters")
    ap.add_argument("--fusion", choices=["cov", "avg"], default="cov", help="cov = covariance point-fusion (undiluted), avg = legacy 1/3 map average")
    ap.add_argument("--count-smooth", choices=["none", "ema", "median"], default="ema", help="causal temporal count smoothing (ema alpha=0.70, median W=3)")
    ap.add_argument("--point", choices=list(POINT_MODES), default="head")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.5, help="0 = no temporal smoothing, 0.9 = very slow fade")
    ap.add_argument("--mode", choices=["auto", "absolute", "relative"], default="auto")
    ap.add_argument("--abs-max", type=float, default=1.0)
    ap.add_argument("--dist-model", choices=["tsai", "quartic", "official"], default="tsai")
    ap.add_argument("--fast", action="store_true", help="yolo11s at 960 px with no tiles: much quicker, a bit less accurate")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--show-gt", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--save", default=None, help="write the live view to this .mp4 file")
    ap.add_argument("--display-scale", type=float, default=0.6)
    ap.add_argument("--no-originals", action="store_true", help="hide the column of original camera frames")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    is_ft = bool(args.model and "_ft" in os.path.basename(args.model).lower())
    if args.conf is None:
        args.conf = 0.30 if is_ft else 0.10
    if args.v1_conf is None:
        args.v1_conf = 0.30 if is_ft else 0.15

    ds = CityStreetData(args.data_root)
    ds.cameras = {v: replace(c, dist_model=args.dist_model) for v, c in ds.cameras.items()}
    cfg, get_dets, cached = build_detector(args, ds)
    calib = None
    if args.fusion == "avg" and not args.no_calibrate and len(ds.gt()):
        ns = types.SimpleNamespace(tune_frames="", n_tune=4, test_frames="", n_test=8)
        tune, _, _ = ev.pick_frames(ds, ns)
        if tune:
            dets = {}
            for fid in tune:
                imgs = None
                for v in ds.cameras:
                    if cached(fid, v):
                        try:
                            dets[(fid, v)] = get_dets(fid, v, None)
                            continue
                        except FileNotFoundError:
                            pass
                    imgs = imgs or ds.load_frame_images(fid)
                    dets[(fid, v)] = get_dets(fid, v, imgs[v])
            calib = (tune, dets)
    total = 0
    if args.videos:
        get_dets.ensure()
        source = video_source(args.videos, list(ds.cameras), args.video_skip)
    else:
        ids = list_frame_ids(ds, args.frames, args.step)
        if not ids:
            sys.exit("No frames found for that range.")
        if args.cached_only:
            ids = [f for f in ids if all(cached(f, v) for v in ds.cameras)]
            if not ids:
                sys.exit("No cached frames found for that range/model. Run with --precompute or --fast.")
        todo = [f for f in ids if not all(cached(f, v) for v in ds.cameras)]
        print(f"{len(ids)} frames from {ids[0]} to {ids[-1]}; {len(todo)} of them still need YOLO detection | keys: q quit, space pause, m switch scale, s snapshot", flush=True)
        if args.precompute:
            precompute(ds, ids, get_dets, cached)
        elif todo:
            get_dets.ensure()
            try:
                import torch
                if not torch.cuda.is_available() and cfg.use_tiles:
                    print("note: running tiled YOLO on CPU (~2-3 min per uncached frame). For uninterrupted playback use --precompute, --cached-only, or --fast.", flush=True)
            except Exception:
                pass
        total = len(ids)

        def make():
            return dataset_source(ds, ids)

        def looped():
            while True:
                yield from make()

        source = looped() if args.loop else make()
    run(args, ds, source, get_dets, calib, total=0 if args.videos else total, cached=None if args.videos else cached)


if __name__ == "__main__":
    main()