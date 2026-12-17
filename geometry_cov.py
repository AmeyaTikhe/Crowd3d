"""geometry_cov.py -- Ground-plane covariance propagation for YOLO bounding boxes.

Each detected bounding box introduces pixel-domain uncertainty in its anchor
point (box top-centre, approximating the head position).  This module propagates
that 2-D pixel uncertainty through the camera backprojection onto the ground
plane (Z = Z0 metres), yielding an anisotropic 2-D Gaussian in metric ground
coordinates.  The resulting covariance ellipses are depth-dependent and
orientation-aware, providing a principled gate for cross-camera Mahalanobis
matching and information-theoretic fusion.

Public API
----------
box_anchor_cov(boxes)             -> uv, Sigma2D
jacobian_backproject(cam, uv)     -> J
ground_covariance(cam, boxes)     -> xy, Sigma, valid
mahalanobis_sq(pi, pj, Si, Sj)   -> D2
precision_merge(pi, Si, pj, Sj)   -> pf, Sf
fuse_views_covariance(per_view)   -> fused_xy, n_views, mean_score
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Module-level constants (exposed so ablation sweeps can override them)
# ---------------------------------------------------------------------------

EPS_PIX: float = 2.0    # Finite-difference step in pixels for Jacobian
ALPHA_X: float = 0.05   # sigma_x = ALPHA_X * box_width  (horizontal anchor uncertainty)
BETA_Y: float  = 0.08   # sigma_y = BETA_Y  * box_height (vertical  anchor uncertainty)
CHI2_95: float = 5.991  # 95th-percentile chi-squared gate, 2 DOF
REG: float     = 1e-4   # Tikhonov regularisation added to Sigma before inversion

# ---------------------------------------------------------------------------
# Calibration-error floor (Phase 4 fix, empirically chosen by sigma_cal sweep)
# ---------------------------------------------------------------------------
# The pixel-only covariance J Sigma_pix J^T underestimates true uncertainty
# because it ignores residual calibration error in the camera extrinsics.
# A floor of SIGMA_CAL^2 * I is added to every ground-plane covariance so
# that the chi-squared gate does not reject legitimate cross-camera matches
# purely because calibration offsets widen the apparent Mahalanobis distance.
# Value 0.20 m was selected by minimising val MAE on the train/val split
# (see Phase 4 diagnostic sweep in scratch/fix_phase4.py).
SIGMA_CAL: float = 0.20   # metres; calibration-error floor per axis


# ---------------------------------------------------------------------------
# 1. Pixel-domain anchor and covariance
# ---------------------------------------------------------------------------

def box_anchor_cov(
    boxes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute pixel anchor and diagonal pixel covariance for each detection.

    The anchor is placed at the top-centre of the bounding box, which
    approximates the head position and is used as the reprojection point
    onto the ground plane at a fixed height Z0.

    Parameters
    ----------
    boxes : ndarray, shape (N, 4)
        Bounding boxes in xyxy format (x1, y1, x2, y2), float.

    Returns
    -------
    uv : ndarray, shape (N, 2)
        Pixel anchors [u, v] = [cx, y_top] for each box.
    Sigma2D : ndarray, shape (N, 2, 2)
        Diagonal pixel-domain covariance matrices.  Off-diagonal terms are
        zero because horizontal and vertical anchor errors are assumed
        independent given a single detector.
    """
    boxes = np.asarray(boxes, dtype=float)
    if boxes.ndim == 1:
        boxes = boxes[np.newaxis, :]

    width  = boxes[:, 2] - boxes[:, 0]   # x2 - x1
    height = boxes[:, 3] - boxes[:, 1]   # y2 - y1

    cx   = (boxes[:, 0] + boxes[:, 2]) / 2.0
    ytop =  boxes[:, 1]

    uv = np.stack([cx, ytop], axis=1)    # (N, 2)

    sx2 = (ALPHA_X * width)  ** 2        # variance in u
    sy2 = (BETA_Y  * height) ** 2        # variance in v

    N = boxes.shape[0]
    Sigma2D = np.zeros((N, 2, 2), dtype=float)
    Sigma2D[:, 0, 0] = sx2
    Sigma2D[:, 1, 1] = sy2

    return uv, Sigma2D


# ---------------------------------------------------------------------------
# 2. Jacobian of backprojection (numerical, central differences)
# ---------------------------------------------------------------------------

def jacobian_backproject(
    cam,
    uv: np.ndarray,
    Z0: float = 1.62,
    eps: float = EPS_PIX,
) -> np.ndarray:
    """Numerical Jacobian of the ground-plane backprojection w.r.t. pixel coords.

    For each point uv[n] we compute the 2×2 matrix

        J[n] = d(ground_xy) / d(pixel_uv)

    using central finite differences with step ``eps`` pixels.  Where the
    displaced point falls outside the valid backprojection domain (behind the
    camera or beyond the ground plane), the corresponding Jacobian column is
    zeroed out, which inflates the covariance in that direction and makes the
    gate conservative.

    Parameters
    ----------
    cam : Camera
        A Camera instance from crowd3d.crowd3d_all.
    uv : ndarray, shape (N, 2)
        Pixel coordinates, [u, v].
    Z0 : float
        Height of the ground plane in metres (default 1.62 m = Indian adult mean head height).
    eps : float
        Finite-difference step in pixels.

    Returns
    -------
    J : ndarray, shape (N, 2, 2)
        J[n, :, 0]  =  d(xy) / du   (derivative w.r.t. u = column pixel)
        J[n, :, 1]  =  d(xy) / dv   (derivative w.r.t. v = row pixel)
    """
    uv = np.asarray(uv, dtype=float)
    N  = uv.shape[0]
    J  = np.zeros((N, 2, 2), dtype=float)

    for axis in range(2):           # 0 = u direction, 1 = v direction
        step       = np.zeros(2, dtype=float)
        step[axis] = eps

        uv_fwd = uv + step          # (N, 2)
        uv_bwd = uv - step          # (N, 2)

        pts_fwd, valid_fwd = cam.backproject_ground(uv_fwd, plane_z_m=Z0)
        pts_bwd, valid_bwd = cam.backproject_ground(uv_bwd, plane_z_m=Z0)

        # Both endpoints must be valid for a reliable finite difference
        both_valid = valid_fwd & valid_bwd   # (N,) bool

        # ground_xy is in the XY plane; backproject_ground returns (N, 3)
        diff_xy = (pts_fwd[:, :2] - pts_bwd[:, :2]) / (2.0 * eps)  # (N, 2)

        # Zero out columns where either endpoint was invalid
        diff_xy[~both_valid] = 0.0

        J[:, :, axis] = diff_xy    # column `axis` of the Jacobian

    return J


# ---------------------------------------------------------------------------
# 3. Full ground-plane covariance
# ---------------------------------------------------------------------------

def ground_covariance(
    cam,
    boxes: np.ndarray,
    Z0: float = 1.62,
    sigma_cal: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate pixel box uncertainty to a ground-plane covariance ellipse.

    Uses the law of error propagation:

        Sigma_ground = J * Sigma2D * J^T

    where J is the 2×2 Jacobian of backprojection and Sigma2D is the
    diagonal pixel covariance from ``box_anchor_cov``.

    Parameters
    ----------
    cam : Camera
        Camera instance.
    boxes : ndarray, shape (N, 4)
        Bounding boxes in xyxy format.
    Z0 : float
        Head height above ground in metres.
    sigma_cal : float, optional
        Calibration error floor in metres (defaults to module SIGMA_CAL = 0.20).

    Returns
    -------
    xy : ndarray, shape (N, 2)
        Ground-plane positions [X, Y] in metres.
    Sigma : ndarray, shape (N, 2, 2)
        Ground-plane covariance matrices (symmetric, positive-definite).
    valid : ndarray, shape (N,) bool
        True where backprojection onto the ground plane succeeded.
    """
    uv, S2d = box_anchor_cov(boxes)       # (N,2), (N,2,2)
    J       = jacobian_backproject(cam, uv, Z0)   # (N,2,2)

    # J S2d  →  (N,2,2) @ (N,2,2):  JS[n] = J[n] @ S2d[n]
    JS = np.einsum('nij,njk->nik', J, S2d)        # (N, 2, 2)

    # JS J^T  →  Sigma[n] = JS[n] @ J[n]^T
    Sigma = np.einsum('nij,nkj->nik', JS, J)      # (N, 2, 2)

    # Regularise: add REG * I to keep covariances well-conditioned
    Sigma += REG * np.eye(2)[np.newaxis, :, :]
    # Calibration-error floor: captures residual extrinsic errors (~0.20 m empirical)
    # Prevents chi-squared gate from rejecting valid cross-camera pairs due to
    # underestimated covariance from pixel noise alone.
    sc = SIGMA_CAL if sigma_cal is None else float(sigma_cal)
    if sc > 0:
        Sigma += (sc ** 2) * np.eye(2)[np.newaxis, :, :]

    # Ground-plane positions from canonical backprojection
    pts, valid = cam.backproject_ground(uv, plane_z_m=Z0)
    xy = pts[:, :2]                               # (N, 2)

    return xy, Sigma, valid


# ---------------------------------------------------------------------------
# 4. Mahalanobis-squared distance between detection sets
# ---------------------------------------------------------------------------

def mahalanobis_sq(
    pi: np.ndarray,
    pj: np.ndarray,
    Si: np.ndarray,
    Sj: np.ndarray,
) -> np.ndarray:
    """Pairwise squared Mahalanobis distance between two detection sets.

    Uses the sum covariance S_ij = Si + Sj as the metric tensor, which is
    the natural choice under the assumption that the two detections arise
    from independent measurements of the same underlying ground position.

    Parameters
    ----------
    pi : ndarray, shape (Ni, 2)
    pj : ndarray, shape (Nj, 2)
    Si : ndarray, shape (Ni, 2, 2)
    Sj : ndarray, shape (Nj, 2, 2)

    Returns
    -------
    D2 : ndarray, shape (Ni, Nj)
        D2[i, j] = (pi[i] - pj[j])^T (Si[i] + Sj[j])^{-1} (pi[i] - pj[j])
    """
    Ni = pi.shape[0]
    Nj = pj.shape[0]

    # Sum covariance: broadcast (Ni,1,2,2) + (1,Nj,2,2) → (Ni,Nj,2,2)
    Sij = Si[:, np.newaxis, :, :] + Sj[np.newaxis, :, :, :]

    # Regularise before inversion
    Sij = Sij + REG * np.eye(2)[np.newaxis, np.newaxis, :, :]

    # Invert each 2×2 matrix: (Ni, Nj, 2, 2)
    Sij_inv = np.linalg.inv(Sij)

    # Difference vectors: (Ni, Nj, 2)
    diff = pi[:, np.newaxis, :] - pj[np.newaxis, :, :]

    # tmp[i,j,:] = diff[i,j,:] @ Sij_inv[i,j,:,:]
    tmp = np.einsum('ijk,ijkl->ijl', diff, Sij_inv)   # (Ni, Nj, 2)

    # D2[i,j] = tmp[i,j,:] . diff[i,j,:]
    D2 = np.einsum('ijk,ijk->ij', tmp, diff)           # (Ni, Nj)

    return D2


# ---------------------------------------------------------------------------
# 5. Precision-weighted Gaussian merge
# ---------------------------------------------------------------------------

def precision_merge(
    pi: np.ndarray,
    Si: np.ndarray,
    pj: np.ndarray,
    Sj: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse two Gaussian estimates via precision (information-form) weighting.

    For two independent Gaussian measurements of the same state:

        Lambda_i = Si^{-1},  Lambda_j = Sj^{-1}
        Sigma_f  = (Lambda_i + Lambda_j)^{-1}
        p_f      = Sigma_f (Lambda_i p_i + Lambda_j p_j)

    The fused covariance is strictly smaller (in the Loewner order) than
    either input covariance, reflecting the information gain from combining
    two independent observations.

    Parameters
    ----------
    pi, pj : ndarray, shape (2,)
        Mean ground positions from each camera.
    Si, Sj : ndarray, shape (2, 2)
        Ground-plane covariance matrices.

    Returns
    -------
    pf : ndarray, shape (2,)
        Fused mean position.
    Sf : ndarray, shape (2, 2)
        Fused covariance (always smaller than Si and Sj).
    """
    Li = np.linalg.inv(Si + REG * np.eye(2))
    Lj = np.linalg.inv(Sj + REG * np.eye(2))

    Sf = np.linalg.inv(Li + Lj)
    pf = Sf @ (Li @ pi + Lj @ pj)

    return pf, Sf


# ---------------------------------------------------------------------------
# 6. Multi-view covariance-gated fusion
# ---------------------------------------------------------------------------

def fuse_views_covariance(
    per_view: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    chi2_gate: float = CHI2_95,
    merge_method: str = "precision",
    return_details: bool = False,
):
    """Fuse detections from multiple camera views using Mahalanobis gating.

    Implements a greedy sequential Hungarian matching strategy identical in
    structure to ``fuse_views_global`` in crowd3d_all.py, but replacing the
    fixed Euclidean radius gate with a chi-squared gate on the Mahalanobis
    distance computed from per-detection ground-plane covariance ellipses.
    After matching, positions are updated via precision-weighted merging.

    The best camera ordering is selected by: fewest clusters first (maximum
    cross-camera matching), then smallest total matched Mahalanobis distance.

    Parameters
    ----------
    per_view : dict mapping view_name -> (xy, Sigma, scores, valid)
        xy    : (N, 2)   ground positions in metres
        Sigma : (N,2,2)  ground-plane covariance matrices
        scores: (N,)     detection confidence scores
        valid : (N,)     bool mask from backprojection

    chi2_gate : float
        Maximum allowed squared Mahalanobis distance for a cross-camera match
        (default 5.991 = chi2(0.95, df=2)).

    merge_method : str
        ``"precision"`` (default) or ``"arithmetic"``.

    return_details : bool
        If True, also return a list of per-cluster metadata dicts containing
        ``views``, ``scores``, ``max_score``, ``mean_score``, ``sum_score``,
        ``nv``, and ``Sigma`` (used by fusion-first cluster acceptance).

    Returns
    -------
    fused_xy   : ndarray, shape (M, 2)   fused ground positions
    n_views    : ndarray, shape (M,)     number of cameras that contributed
    mean_score : ndarray, shape (M,)     mean detection confidence
    details    : list[dict]              only returned when return_details=True
    """
    # --- filter each view to valid detections only -------------------------
    views: Dict[str, dict] = {}
    for name, (xy, Sigma, scores, valid) in per_view.items():
        mask = np.asarray(valid, dtype=bool)
        if mask.sum() == 0:
            continue
        views[name] = {
            'xy':     xy[mask],
            'Sigma':  Sigma[mask],
            'scores': np.asarray(scores)[mask],
        }

    if len(views) == 0:
        empty = (
            np.zeros((0, 2), dtype=float),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=float),
        )
        return (*empty, []) if return_details else empty

    view_names = list(views.keys())

    # --- inner function: run one ordering ----------------------------------
    def _run_order(order):
        """Sequential greedy merge for a given camera order.

        Each camera beyond the first is matched to the growing cluster set.
        Clusters start as the detections of the first camera in the order.
        """
        first = order[0]
        clusters = [
            {
                'xy':     views[first]['xy'][i].copy(),
                'Sigma':  views[first]['Sigma'][i].copy(),
                'score':  float(views[first]['scores'][i]),
                'scores': [float(views[first]['scores'][i])],
                'views':  [first],
                'nv':     1,
            }
            for i in range(len(views[first]['xy']))
        ]

        total_matched_dist = 0.0

        for cam_name in order[1:]:
            if cam_name not in views:
                continue
            vdata = views[cam_name]
            Nc = len(clusters)
            Nd = len(vdata['xy'])

            if Nc == 0:
                # No existing clusters — seed from this camera
                for i in range(Nd):
                    s_i = float(vdata['scores'][i])
                    clusters.append({
                        'xy':     vdata['xy'][i].copy(),
                        'Sigma':  vdata['Sigma'][i].copy(),
                        'score':  s_i,
                        'scores': [s_i],
                        'views':  [cam_name],
                        'nv':     1,
                    })
                continue

            # Build cost matrix using pairwise Mahalanobis-squared distances
            c_xy    = np.array([c['xy']    for c in clusters])   # (Nc, 2)
            c_Sigma = np.array([c['Sigma'] for c in clusters])   # (Nc, 2, 2)

            D2 = mahalanobis_sq(c_xy, vdata['xy'], c_Sigma, vdata['Sigma'])
            # shape: (Nc, Nd)

            # Apply chi-squared gate: treat out-of-gate pairs as very costly
            cost = np.where(D2 <= chi2_gate, D2, 1e9)

            # Hungarian assignment
            row_ind, col_ind = linear_sum_assignment(cost)

            matched_rows = set()
            matched_cols = set()

            for r, c in zip(row_ind, col_ind):
                if cost[r, c] > chi2_gate:
                    continue   # gated out — treat as independent
                # Merge cluster r with detection c
                if merge_method == "arithmetic":
                    pf = 0.5 * (clusters[r]['xy'] + vdata['xy'][c])
                    Sf = 0.5 * (clusters[r]['Sigma'] + vdata['Sigma'][c])
                else:
                    pf, Sf = precision_merge(
                        clusters[r]['xy'], clusters[r]['Sigma'],
                        vdata['xy'][c],    vdata['Sigma'][c],
                    )
                s_c = float(vdata['scores'][c])
                clusters[r]['xy']    = pf
                clusters[r]['Sigma'] = Sf
                clusters[r]['scores'].append(s_c)
                clusters[r]['views'].append(cam_name)
                clusters[r]['score'] = float(np.mean(clusters[r]['scores']))
                clusters[r]['nv']   += 1
                total_matched_dist  += float(D2[r, c])
                matched_rows.add(r)
                matched_cols.add(c)

            # Unmatched detections from this camera become new clusters
            for i in range(Nd):
                if i not in matched_cols:
                    s_i = float(vdata['scores'][i])
                    clusters.append({
                        'xy':     vdata['xy'][i].copy(),
                        'Sigma':  vdata['Sigma'][i].copy(),
                        'score':  s_i,
                        'scores': [s_i],
                        'views':  [cam_name],
                        'nv':     1,
                    })

        return clusters, total_matched_dist

    # --- try all permutations, pick best -----------------------------------
    best_clusters = None
    best_key      = (np.inf, np.inf)   # (n_clusters, total_dist): minimize

    for perm in itertools.permutations(view_names):
        clusters, total_dist = _run_order(list(perm))
        key = (len(clusters), total_dist)
        if key < best_key:
            best_key      = key
            best_clusters = clusters

    # --- pack results -------------------------------------------------------
    if not best_clusters:
        empty = (
            np.zeros((0, 2), dtype=float),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=float),
        )
        return (*empty, []) if return_details else empty

    fused_xy   = np.array([c['xy']    for c in best_clusters])    # (M, 2)
    n_views    = np.array([c['nv']    for c in best_clusters], dtype=int)
    mean_score = np.array([c['score'] for c in best_clusters])

    if not return_details:
        return fused_xy, n_views, mean_score

    details = [
        {
            'views':      tuple(c['views']),
            'scores':     tuple(c['scores']),
            'max_score':  float(max(c['scores'])),
            'mean_score': float(c['score']),
            'sum_score':  float(sum(c['scores'])),
            'nv':         int(c['nv']),
            'Sigma':      c['Sigma'],
        }
        for c in best_clusters
    ]
    return fused_xy, n_views, mean_score, details


def filter_fused_clusters(
    fused_xy: np.ndarray,
    n_views: np.ndarray,
    mean_score: np.ndarray,
    details: List[dict],
    single_thr: Dict[str, Optional[float]],
    multi_thr: float = 0.0,
    multi_metric: str = "mean",
    three_view_thr: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Post-fusion cluster acceptance filter (fusion-first strategy).

    Instead of discarding low-confidence detections from secondary cameras
    before fusion, fuse all cameras at a low pre-fusion threshold and then
    accept clusters based on cross-camera agreement:
      - 3-view clusters: kept if metric >= three_view_thr
      - 2-view clusters: kept if metric >= multi_thr
      - 1-view clusters: kept if originating camera is enabled in single_thr
        and its confidence >= single_thr[cam]

    Parameters
    ----------
    fused_xy, n_views, mean_score, details : outputs from fuse_views_covariance(..., return_details=True)
    single_thr     : dict mapping view_name -> float threshold or None (drop singletons from that view)
    multi_thr      : threshold for 2-view clusters (on mean_score or max_score)
    multi_metric   : ``"mean"`` or ``"max"``
    three_view_thr : threshold for 3-view clusters (default 0.0 = keep all)

    Returns
    -------
    kept_xy, kept_nv, kept_score, keep_mask
    """
    M = len(fused_xy)
    if M == 0:
        return (
            np.zeros((0, 2), dtype=float),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=bool),
        )

    keep = np.zeros(M, dtype=bool)
    score_key = "max_score" if multi_metric == "max" else "mean_score"

    for i, d in enumerate(details):
        nv = d['nv']
        if nv >= 3:
            keep[i] = d[score_key] >= three_view_thr
        elif nv == 2:
            keep[i] = d[score_key] >= multi_thr
        else:
            cam = d['views'][0]
            thr = single_thr.get(cam, None)
            if thr is not None and d['max_score'] >= thr:
                keep[i] = True

    return fused_xy[keep], n_views[keep], mean_score[keep], keep
