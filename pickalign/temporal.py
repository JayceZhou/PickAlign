"""Causal 128-state inference. All observations are computed before the final detector pass."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .geometry import CAM_NAMES, lidar_to_world, lag_distances
from .spatial import transform, downsample_o3d, load_xyz_path

EPS = LO_LR = 1e-6
HI_LR = 1e6
TRANS = ((0, 0), (0, 1), (1, 0), (1, 1))
CONFIG = Path(__file__).resolve().parents[1] / "configs"
TAU_DUP = 0.31824846900881243


def density_coefficients(kde, limit):
    """Approximate the smooth density before flooring. Each segment spans at most four bandwidths."""
    count = int(np.ceil(limit / (4 * np.sqrt(kde.covariance[0, 0]))))
    width = limit / count
    return [
        np.polynomial.chebyshev.chebinterpolate(
            lambda u: kde((u + 1) * width / 2 + i * width), 28
        ).tolist()
        for i in range(count)
    ]


def density_function(table, limit):
    coefficients = np.asarray(table)

    def evaluate(x):
        u = np.clip(x / limit, 0, 1) * len(coefficients)
        i = min(int(u), len(coefficients) - 1)
        return float(np.polynomial.chebyshev.chebval(2 * (u - i) - 1, coefficients[i]))

    return evaluate


def load_calibration(arch, path=None):
    spec = json.loads(Path(path or CONFIG / "densities.json").read_text())
    return dict(
        tau_dup=spec["tau_dup"],
        selected_pair_key="pair_agn" if arch == "mv2d" else "pair",
        **{key: density_function(tab, 1.0) for key, tab in spec["lidar"].items()},
        **{key: density_function(tab, 250.0) for key, tab in spec[arch].items()}
    )


def kde_eval_floor(kde, x):
    return max(float(kde(float(x))), EPS)


def clipped_lr(num, den):
    return float(np.clip(max(float(num), EPS) / max(float(den), EPS), LO_LR, HI_LR))


def apply_missing_rule(triple):
    """Apply missing value rule:
    - all 3 NaN -> return None (skip edge)
    - partial NaN -> fill NaN with 250.0, clip to [0, 250]"""
    arr = np.asarray(triple, dtype=np.float64)
    if np.isnan(arr).all():
        return None
    out = np.where(np.isfinite(arr), np.clip(arr, 0.0, 250.0), 250.0)
    return out


def speed(seq, i):
    cur, prev = seq[i], seq[i - 1]
    return float(
        np.linalg.norm(
            np.asarray(cur["ego2global_translation"]) - np.asarray(prev["ego2global_translation"])
        )
        / ((cur["timestamp"] - prev["timestamp"]) * 1e-6)
    )


def lidar_matrix(row, kdes):
    L = np.ones((2, 2))
    if row is None or row["ego_speed"] < 1.0:
        return L
    for a, b in TRANS:
        e = row["scores"].get((a, b), float("nan"))
        if not np.isfinite(e):
            # Missing previous pose at scene boundary is distinct from uninformative point cloud.
            if a == 1 and row["frame_idx"] == 1:
                L[a, b] = EPS
            continue
        if (a, b) == (0, 1):
            L[a, b] = 1.0 if e < kdes["tau_dup"] else EPS
        else:
            L[a, b] = clipped_lr(
                kde_eval_floor(kdes["e_ok2" if (a, b) == (1, 0) else "e_ok1"], e),
                kde_eval_floor(kdes["e_bad"], e),
            )
    return L


def lidar_likelihood(row, kdes):
    L = lidar_matrix(row, kdes)
    if row is not None and row["ego_speed"] >= 1.0 and row["scores"].get((0, 1), np.nan) < 1e-6:
        L[:] = EPS
        L[0, 1] = 1.0
    return L


def camera_matrix(f, sp, n):
    L = np.ones((n, n))
    if sp < 1.0 or not np.isfinite(f):
        return L
    stalled = np.eye(n, k=1, dtype=bool)
    if f < 1e-6:
        L[:] = EPS
        L[stalled] = 1.0
    else:
        L[stalled] = EPS
    return L


def contract(p, matrices):
    """Equation (7). Apply the seven two-state transition factors one axis at a time.

    This preserves the joint distribution. Its entries can be dependent after
    applying the camera-to-LiDAR likelihoods at the previous time step.
    """
    for axis, A in enumerate(matrices):
        p = np.moveaxis(np.tensordot(p, A, axes=([axis], [0])), -1, axis)
        p /= p.sum()
    return p


def trunc_chamfer_mean(pts_src, tree_tgt, T, cap=1.0):
    if len(pts_src) == 0:
        return float("nan")
    pts_t = pts_src @ T[:3, :3].T + T[:3, 3]
    dists, _ = tree_tgt.query(pts_t, k=1, workers=1)
    return float(np.mean(np.minimum(dists, cap)))


def load_gray_thumb(path):
    import cv2

    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(path)
    return cv2.resize(a, (200, 113), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def observations(seq, mats, arch, preds, sides, nominal_only=False, fast=False):
    poses = [lidar_to_world(x) for x in seq]
    t1, fc, t2 = {}, {}, {}
    tree = prev = None
    key = "pair_agn" if arch == "mv2d" else "pair"
    for i, row in enumerate(seq):
        t = row["token"]
        x = transform(load_xyz_path(row["lidar_path"]), mats[t][0])
        points = np.asarray(downsample_o3d(x, np.eye(4), 0.4).points)
        images = [load_gray_thumb(row["cams"][cn]["data_path"]) for cn in CAM_NAMES]
        sp = speed(seq, i) if i else 0.0
        fc[t] = dict(
            ego_speed=sp,
            f_C=(
                [float(np.mean(np.abs(u - v))) for u, v in zip(images, prev)] if i else [np.nan] * 6
            ),
        )
        if i:
            scores = {}
            if fast and sp >= 1 and tree is not None and len(points):
                from .radius import RadiusHash

                index = RadiusHash(tree.data, 1.0)
            for a, b in TRANS:
                e = np.nan
                if tree is not None and sp >= 1.0 and i - 1 - a >= 0:
                    M = np.linalg.inv(poses[i - 1 - a]) @ poses[i - b]
                    e = (
                        float(index.query(transform(points, M)).mean())
                        if fast and len(points)
                        else trunc_chamfer_mean(points, tree, M)
                    )
                scores[a, b] = e
            t1[t] = dict(ego_speed=sp, frame_idx=i, scores=scores)
            d = lag_distances(
                seq[i - 1], row, arch, preds[t], sides[t], preds[seq[i - 1]["token"]], nominal_only
            )
            t2[t] = {key: d, "ego_speed": sp}
        tree = cKDTree(points) if len(points) else None
        prev = images
    return t1, fc, t2


def relative_lrs(row, kdes):
    result = np.ones((6, 3))
    for i, values in enumerate(row[kdes["selected_pair_key"]]):
        x = apply_missing_rule(values)
        if x is None:
            continue
        for j, d in enumerate(x):
            result[i, j] = clipped_lr(
                kde_eval_floor(kdes["d_ok"], d), kde_eval_floor(kdes["d_bad"], d)
            )
    return result


def run_filter(tokens, t1, fc, t2, kdes, method="full"):
    """Filter one chronological scene. State order is LiDAR, then six cameras.

    t1 stores the four possible LiDAR residuals. fc stores image differences
    and ego speed. t2 stores the 6 x 3 array of box distances for lags 0,+1,-1.
    The first frame receives the prior once. Never carry it across scenes.
    """
    if method not in ("full", "threshold", "no-cross", "no-repeat", "off"):
        raise ValueError(method)
    initial = np.array([0.9, 0.1])
    p = initial.copy()
    for _ in range(6):
        p = np.multiply.outer(p, initial)
    A = np.array([[0.8, 0.2], [0.2, 0.8]])
    states = np.indices((2,) * 7).reshape(7, -1).T
    rel = states[:, 0:1] - states[:, 1:]
    cols = np.where(rel < 0, 2, rel)
    out = {}
    for i, t in enumerate(tokens):
        sp = fc[t]["ego_speed"]
        if method == "off":
            stale = np.zeros(7)
        elif method == "threshold":
            r = t1.get(t)
            late = bool(r and sp >= 1 and r["scores"].get((0, 1), np.nan) < kdes["tau_dup"])
            stale = np.asarray([late, *[v < EPS for v in fc[t]["f_C"]]], float)
        else:
            if i:
                L = lidar_likelihood(t1.get(t), kdes)
                cams = (
                    [A * camera_matrix(v, sp, 2) for v in fc[t]["f_C"]]
                    if method != "no-repeat"
                    else [A] * 6
                )
                p = contract(p, [A * L, *cams])
                if sp >= 1.0 and t in t2 and method != "no-cross":
                    lr = relative_lrs(t2[t], kdes)
                    flat = p.reshape(-1)
                    for c in range(6):
                        flat *= lr[c, cols[:, c]]
                    p /= p.sum()
            if not np.isfinite(p).all() or abs(p.sum() - 1) > 1e-10:
                raise ArithmeticError("Invalid posterior")
            stale = 1 - np.array(
                [p.sum(axis=tuple(j for j in range(7) if j != a))[0] for a in range(7)]
            )
        action = (stale >= 0.9).astype(int)
        out[t] = dict(
            lidar_k_hat=int(action[0]),
            cam_k_hat=action[1:].tolist(),
            lidar_p1=float(stale[0]),
            cam_p1=stale[1:].tolist(),
        )
    return out
