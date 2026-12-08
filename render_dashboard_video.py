"""
render_dashboard_video.py
=========================
Multi-camera crowd density dashboard with animated bird's-eye view.

Outputs:
  eval_outputs/dashboard_frame_{fid}.png  — high-res freeze frame per key frame
  eval_outputs/dashboard_animation.gif    — animated clip over dense sequence

Dashboard layout (5 panels):
  Top row   : View1 | View2 | View3  (perspective camera + per-view heatmap overlay)
  Bottom row: BEV continuous density | 2m x 2m grid (blue->red) with obstacle masking
"""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, r"d:\CrowdDensity")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.animation as manim
from matplotlib.patches import Rectangle, Polygon
from matplotlib.collections import PatchCollection
from scipy.ndimage import gaussian_filter

from crowd3d.crowd3d_all import CityStreetData, YoloConfig, GroundGrid, ground_density
from evaluate_yolo import detect_all, YOLO, SWEEP_MIN
import geometry_cov as gc

# ── Config ────────────────────────────────────────────────────────────────────
OUT_DIR   = r"d:\CrowdDensity\eval_outputs"
DENSE_FID = [1234,1236,1240,1244,1248,1252,1256,1260,1264,1268,1270,1272,1276,1280,1284,1288,1292]
IMG_DIRS  = {
    'view1': r'd:\CrowdDensity\CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera1',
    'view2': r'd:\CrowdDensity\CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera3',
    'view3': r'd:\CrowdDensity\CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera4',
}
ZONE_SIZE      = 2.0      # metres per grid cell (4.0 m²)
SUB_CELL       = 0.25     # metres per obstacle sub-cell (8x8 = 64 sub-cells per zone)
OBS_BLOCK_FRAC = 0.85     # mark whole zone unwalkable only if >= 85% blocked
MIN_FREE_AREA  = 0.5      # m² floor for per-zone effective density division
SIGMA_PIX      = 40       # pixels — gaussian width for perspective heatmap
SIGMA_GND  = 0.8          # metres — gaussian width for BEV density
THR = {'view1': 0.40, 'view2': 0.70, 'view3': 0.80}

# Level-of-Service thresholds (persons / m²)
LOS = [(0.0, 'A Free', '#1565C0'), (0.25, 'B Walking', '#1E88E5'),
       (0.5,  'C Busy',  '#43A047'), (0.75, 'D Crowded', '#FDD835'),
       (1.0,  'E Heavy', '#FB8C00'), (1.5,  'F Crush',   '#E53935')]

# ── Setup ─────────────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
ds   = CityStreetData("CityStreet")
grid = GroundGrid()
cfg  = YoloConfig(**{**YOLO, "conf": SWEEP_MIN})

print("Loading detections...")
dets, _ = detect_all(ds, cfg, DENSE_FID, True)
names   = list(ds.cameras.keys())

# Build covariance cache
cc = {}
for fid in DENSE_FID:
    for v, cam in ds.cameras.items():
        b, s = dets[(fid, v)]
        xy, Sig, val = gc.ground_covariance(cam, b, Z0=1.70, sigma_cal=0.20)
        cc[(fid, v)] = (xy, Sig, s, val)

# Ground-truth scene boundary
x0, x1 = -17.1, 25.1
y0, y1  = -27.5, 23.4

def in_reg(xy):
    return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)

# ── Obstacle detection: load from pre-computed JSON ───────────────────────────
obs_path = r"d:\CrowdDensity\eval_cache\obstacle_detections_frame1236.json"
static_obstacle_ground_polys = []  # list of (N,2) arrays in metres — ground footprints

if os.path.exists(obs_path):
    with open(obs_path) as f:
        obs_data = json.load(f)

    for v, obs_list in obs_data.items():
        cam = ds.cameras[v]
        for obs in obs_list:
            x1b, y1b, x2b, y2b = obs['box']
            # Obstacle floor footprint: backproject bottom edge + estimated depth span
            w = x2b - x1b
            # Four corners of estimated ground contact area
            uv_corners = np.array([
                [x1b,       y2b],
                [x2b,       y2b],
                [x2b - w*0.1, y2b - w*0.6],
                [x1b + w*0.1, y2b - w*0.6],
            ])
            pts, valid = cam.backproject_ground(uv_corners, plane_z_m=0.0)
            if valid.all():
                poly = pts[:, :2]
                # Only keep if within scene bounds
                if np.all((poly[:, 0] >= x0) & (poly[:, 0] <= x1) &
                          (poly[:, 1] >= y0) & (poly[:, 1] <= y1)):
                    static_obstacle_ground_polys.append(poly)

print(f"Static obstacle ground polygons: {len(static_obstacle_ground_polys)}")

# ── Helper: build 2m x 2m grid occupancy with 0.25m fractional obstacle area ──
def build_zone_grid(person_xy, obs_polys):
    x_bins = np.arange(x0, x1 + ZONE_SIZE, ZONE_SIZE)
    y_bins = np.arange(y0, y1 + ZONE_SIZE, ZONE_SIZE)
    nx_z   = len(x_bins) - 1
    ny_z   = len(y_bins) - 1
    zone_area = ZONE_SIZE ** 2

    H, _, _ = np.histogram2d(person_xy[:, 0] if len(person_xy) else np.array([]),
                              person_xy[:, 1] if len(person_xy) else np.array([]),
                              bins=[x_bins, y_bins])
    H = H.T  # (ny, nx)

    # Rasterize obstacle polygons onto a fine SUB_CELL (0.25 m) sub-grid so each
    # 2m x 2m zone gets its exact fractional blocked area instead of all-or-nothing.
    obs_frac = np.zeros((ny_z, nx_z), dtype=np.float32)
    if obs_polys:
        from matplotlib.path import Path as MplPath
        n_sub = max(1, int(round(ZONE_SIZE / SUB_CELL)))
        sub_step = ZONE_SIZE / n_sub
        sx = x_bins[0] + (np.arange(nx_z * n_sub) + 0.5) * sub_step
        sy = y_bins[0] + (np.arange(ny_z * n_sub) + 0.5) * sub_step
        gx, gy = np.meshgrid(sx, sy)
        sub_pts = np.column_stack([gx.ravel(), gy.ravel()])
        blocked = np.zeros(len(sub_pts), dtype=bool)
        for poly in obs_polys:
            blocked |= MplPath(poly).contains_points(sub_pts)
        blocked_2d = blocked.reshape(ny_z, n_sub, nx_z, n_sub)
        obs_frac = blocked_2d.mean(axis=(1, 3)).astype(np.float32)

    free_area    = zone_area * (1.0 - obs_frac)
    obs_mask     = obs_frac >= OBS_BLOCK_FRAC
    zone_density = np.where(obs_mask, 0.0, H / np.maximum(free_area, MIN_FREE_AREA))

    area_free = float(free_area.sum())
    area_obs  = float((zone_area * obs_frac).sum())
    n_people  = len(person_xy) if len(person_xy) else 0
    eff_dens  = n_people / max(area_free, 1.0)

    return H, obs_mask, obs_frac, free_area, zone_density, x_bins, y_bins, area_free, area_obs, eff_dens

# ── Helper: perspective heatmap overlay ───────────────────────────────────────
def make_view_heatmap(img_bgr, boxes, scores, thr):
    h_img, w_img = img_bgr.shape[:2]
    heat = np.zeros((h_img, w_img), dtype=np.float32)
    for (x1b, y1b, x2b, y2b), s in zip(boxes, scores):
        if s < thr:
            continue
        cx = int((x1b + x2b) / 2)
        cy = int(y1b)   # head anchor
        sigma = max(int(SIGMA_PIX), 1)
        x_lo, x_hi = max(0, cx - 3*sigma), min(w_img, cx + 3*sigma)
        y_lo, y_hi = max(0, cy - 3*sigma), min(h_img, cy + 3*sigma)
        xs = np.arange(x_lo, x_hi) - cx
        ys = np.arange(y_lo, y_hi) - cy
        gx = np.exp(-xs**2 / (2 * sigma**2))
        gy = np.exp(-ys**2 / (2 * sigma**2))
        heat[y_lo:y_hi, x_lo:x_hi] += np.outer(gy, gx)

    if heat.max() > 0:
        heat /= heat.max()
    colormap = plt.cm.inferno
    heat_rgb = (colormap(heat)[:, :, :3] * 255).astype(np.uint8)
    heat_bgr = cv2.cvtColor(heat_rgb, cv2.COLOR_RGB2BGR)
    overlay  = cv2.addWeighted(img_bgr, 0.55, heat_bgr, 0.45, 0)
    # Draw bounding boxes
    for (x1b, y1b, x2b, y2b), s in zip(boxes, scores):
        if s < thr:
            continue
        cv2.rectangle(overlay, (int(x1b), int(y1b)), (int(x2b), int(y2b)), (0, 255, 120), 1)
    return overlay

# ── Helper: LOS tag from density ──────────────────────────────────────────────
def los_tag(density_ppm2):
    tag, col = 'F Crush', '#E53935'
    for thresh, name, color in LOS:
        if density_ppm2 >= thresh:
            tag, col = name, color
    return tag, col

# ── Build a custom blue->yellow->red colormap ─────────────────────────────────
BYR = mcolors.LinearSegmentedColormap.from_list(
    'byr', ['#1565C0', '#1E88E5', '#43A047', '#FDD835', '#FB8C00', '#E53935'])

# ── Fuse persons for one frame ─────────────────────────────────────────────────
def get_fused(fid):
    per = {}
    for v in names:
        if v not in THR:
            continue
        xy, Sigma, s, valid = cc[(fid, v)]
        sel = (s >= THR[v]) & valid
        per[v] = (xy[sel], Sigma[sel], s[sel], np.ones(sel.sum(), bool))
    if not per:
        return np.zeros((0, 2)), np.zeros(0, int)
    fused, nv, _ = gc.fuse_views_covariance(per)
    keep = in_reg(fused)
    return fused[keep], nv[keep]

# ── Draw one complete dashboard frame ─────────────────────────────────────────
def draw_frame(fid, fig=None, axes=None):
    """Draw all 5 panels for frame `fid`. Returns fig."""
    CREATE = fig is None
    if CREATE:
        fig = plt.figure(figsize=(22, 12), facecolor='#0d0d0d')
        fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.05,
                            wspace=0.08, hspace=0.3)
        gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.1],
                              width_ratios=[1, 1, 1, 1.2, 1.4])
        axes = [
            fig.add_subplot(gs[0, 0]),  # 0: view1
            fig.add_subplot(gs[0, 1]),  # 1: view2
            fig.add_subplot(gs[0, 2]),  # 2: view3
            fig.add_subplot(gs[1, :3]), # 3: BEV continuous
            fig.add_subplot(gs[:, 3:]),  # 4: 2m grid
        ]

    for ax in axes:
        ax.cla()
        ax.set_facecolor('#111111')
        for spine in ax.spines.values():
            spine.set_color('#333333')
        ax.tick_params(colors='#aaaaaa', labelsize=7)

    # ── Top row: per-view heatmaps ─────────────────────────────────────────
    view_names = ['view1', 'view2', 'view3']
    view_labels = ['Camera 1 (Primary)', 'Camera 2', 'Camera 3']
    for i, (v, label) in enumerate(zip(view_names, view_labels)):
        img_path = os.path.join(IMG_DIRS[v], f'frame_{fid:04d}.jpg')
        if os.path.exists(img_path):
            img_bgr = cv2.imread(img_path)
            # Resize for display
            img_bgr = cv2.resize(img_bgr, (640, 360))
            scale_x = 640 / img_bgr.shape[1] * (img_bgr.shape[1] / 640)
            scale_y = 360 / img_bgr.shape[0] * (img_bgr.shape[0] / 360)
            # Actually, boxes are in original image coords; get original size
            orig = cv2.imread(img_path)
            orig_h, orig_w = orig.shape[:2]
            b_raw, s_raw = dets[(fid, v)]
            # Scale boxes to 640x360 display
            b_disp = b_raw.copy()
            b_disp[:, [0, 2]] *= 640 / orig_w
            b_disp[:, [1, 3]] *= 360 / orig_h
            overlay = make_view_heatmap(img_bgr, b_disp, s_raw, THR[v])
            axes[i].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            n_det = int((s_raw >= THR[v]).sum())
            axes[i].set_title(f'{label}\n{n_det} detections', color='white',
                              fontsize=9, pad=4, fontweight='bold')
        else:
            axes[i].text(0.5, 0.5, 'Image not found', color='white',
                         ha='center', va='center', transform=axes[i].transAxes)
        axes[i].axis('off')

    # ── BEV: fused persons + density heatmap (bottom-left panel) ──────────
    fused, nv = get_fused(fid)
    n_people = len(fused)

    D = ground_density(fused if n_people else np.zeros((0, 2)), grid, sigma_m=SIGMA_GND)
    extent = (grid.x_min, grid.x_max, grid.y_max, grid.y_min)
    axes[3].imshow(D, extent=extent, cmap='inferno', aspect='equal',
                   interpolation='bilinear')
    if n_people:
        sc = axes[3].scatter(fused[:, 0], fused[:, 1],
                             c=nv, cmap='cool', vmin=1, vmax=3,
                             s=12, linewidths=0.3, edgecolors='white', zorder=5)
    axes[3].set_xlim(x0, x1)
    axes[3].set_ylim(y1, y0)
    axes[3].set_aspect('equal')
    axes[3].set_title(f'BEV Ground-Plane Density Map  |  {n_people} persons fused',
                      color='white', fontsize=9, pad=4, fontweight='bold')
    axes[3].set_xlabel('X (m)', color='#888888', fontsize=7)
    axes[3].set_ylabel('Y (m)', color='#888888', fontsize=7)

    # ── BEV: 2m x 2m discrete zone grid ──────────────────────────────────
    ax_g = axes[4]
    H, obs_mask, obs_frac, free_area, zone_density, x_bins, y_bins, area_free, area_obs, eff_dens = build_zone_grid(
        fused, static_obstacle_ground_polys)

    max_density = float(zone_density.max()) if zone_density.size and zone_density.max() > 0 else 1.0
    norm_cap = max(max_density, 2.0)  # min scale 2.0 ppl/m² so colours are meaningful

    patches_free = []
    patches_obs  = []
    colors_free  = []

    ny_z, nx_z = H.shape
    for iy in range(ny_z):
        for ix in range(nx_z):
            xc = x_bins[ix]
            yc = y_bins[iy]
            rect = Rectangle((xc, yc), ZONE_SIZE, ZONE_SIZE)
            if obs_mask[iy, ix]:
                patches_obs.append(rect)
            else:
                patches_free.append(rect)
                colors_free.append(zone_density[iy, ix] / max(norm_cap, 1e-6))

    # Free zones — colour-coded blue->red
    if patches_free:
        pc = PatchCollection(patches_free, cmap=BYR, linewidths=0.5,
                             edgecolors='#333333', alpha=0.88)
        pc.set_array(np.array(colors_free))
        pc.set_clim(0, 1)
        ax_g.add_collection(pc)
        cb = plt.colorbar(pc, ax=ax_g, fraction=0.028, pad=0.01)
        cb.set_label('Persons / m²', color='#aaaaaa', fontsize=7)
        cb.ax.tick_params(colors='#aaaaaa', labelsize=7)
        # Set colorbar tick labels to actual density values
        cb.set_ticks([0, 0.33, 0.67, 1.0])
        cb.set_ticklabels([f'0', f'{norm_cap/3:.1f}', f'{2*norm_cap/3:.1f}', f'>{norm_cap:.1f}'])

    # Obstacle zones — dark hatched
    if patches_obs:
        pc_obs = PatchCollection(patches_obs, facecolor='#1a1a1a',
                                 edgecolors='#555555', linewidths=0.5,
                                 hatch='////', alpha=0.9)
        ax_g.add_collection(pc_obs)

    # Draw person dots
    if n_people:
        ax_g.scatter(fused[:, 0], fused[:, 1],
                     c='white', s=6, alpha=0.6, zorder=6)

    # Draw obstacle polygons (shaded footprint + dashed orange border)
    for poly in static_obstacle_ground_polys:
        p_fill = Polygon(poly, closed=True, facecolor='#1a1a1a', edgecolor='#ff6600',
                         linewidth=1.5, linestyle='--', alpha=0.65, zorder=7)
        ax_g.add_patch(p_fill)
        cx, cy = poly.mean(axis=0)
        ax_g.text(cx, cy, 'OBJ', color='#ff6600', fontsize=6,
                  ha='center', va='center', zorder=8, fontweight='bold')

    ax_g.set_xlim(x0, x1)
    ax_g.set_ylim(y1, y0)
    ax_g.set_aspect('equal')
    ax_g.tick_params(colors='#aaaaaa', labelsize=7)
    ax_g.set_xlabel('X (m)', color='#888888', fontsize=7)
    ax_g.set_ylabel('Y (m)', color='#888888', fontsize=7)
    ax_g.grid(False)

    # HUD info box
    packing_pct = 100 * area_obs / max(area_free + area_obs, 1.0)
    los_name, los_col = los_tag(eff_dens)
    hud = (f'Frame: {fid}\n'
           f'People: {n_people}\n'
           f'Usable Area: {area_free:.0f} m²\n'
           f'Obstacles: {area_obs:.0f} m² ({packing_pct:.0f}%)\n'
           f'Eff. Density: {eff_dens:.3f} ppl/m²\n'
           f'LOS: {los_name}')
    ax_g.text(0.02, 0.97, hud, transform=ax_g.transAxes,
              fontsize=8, verticalalignment='top', family='monospace',
              color='white',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#111111',
                        edgecolor=los_col, linewidth=2, alpha=0.9))

    ax_g.set_title(f'2m × 2m Spatial Zone Grid  |  LOS: {los_name}',
                   color=los_col, fontsize=9, pad=4, fontweight='bold')

    # Main title
    fig.suptitle(
        f'Multi-Camera Crowd Density Dashboard  |  CityStreet Dataset  |  Frame {fid}',
        color='white', fontsize=12, fontweight='bold', y=0.97)

    return fig, axes


# ── Render individual freeze frames ───────────────────────────────────────────
print("\nRendering freeze frames...")
for fid in [1236, 1264, 1288]:
    fig, _ = draw_frame(fid)
    out = os.path.join(OUT_DIR, f'dashboard_frame_{fid}.png')
    fig.savefig(out, dpi=130, facecolor='#0d0d0d', bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out}")

# ── Render animation ───────────────────────────────────────────────────────────
print("\nBuilding animation...")
fig, axes = draw_frame(DENSE_FID[0])

def animate(fi):
    fid = DENSE_FID[fi]
    draw_frame(fid, fig=fig, axes=axes)
    return []

anim = manim.FuncAnimation(fig, animate, frames=len(DENSE_FID),
                           interval=500, blit=False)

gif_path = os.path.join(OUT_DIR, 'dashboard_animation.gif')
print(f"Saving animation to {gif_path} ...")
writer = manim.PillowWriter(fps=2)
anim.save(gif_path, writer=writer, dpi=90)
plt.close(fig)
print(f"Animation saved: {gif_path}")
print("Done.")
