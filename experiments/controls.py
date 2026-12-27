"""Direct box fitting, KISS-ICP, and synthetic amplitudes. No fitted quantities enter PickAlign."""

import hashlib
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pickalign.geometry import (
    CAM_NAMES,
    match,
    extrinsic,
    camera_corners,
    lidar_candidates,
    projection,
    roi_records,
    file_paths,
)
from pickalign.spatial import I


def optimize_pose(record, info):
    corners, labels, _ = lidar_candidates(record)
    x = np.zeros(6)
    previous = None
    matches = 0
    cams = []
    for ci, cn in enumerate(CAM_NAMES):
        cam = info["cams"][cn]
        K = np.asarray(cam["cam_intrinsic"])
        T = extrinsic(cam)
        box, cls = roi_records(record[-1][ci])
        cams.append((K, T, box, cls))

    def moved(x):
        return corners @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]

    for it in range(5):
        pairs = []
        p = moved(x)
        for ci, (K, T, box, cls) in enumerate(cams):
            ids, cols, d, _ = match(camera_corners(p, T), K, labels, box, cls, 250.0)
            pairs.extend((ci, int(i), int(j)) for i, j in zip(ids, cols))
        matches = len(pairs)
        if matches < 3:
            return None, matches, it
        if pairs == previous:
            break
        previous = pairs
        bycam = {
            ci: ([i for k, i, j in pairs if k == ci], [j for k, i, j in pairs if k == ci])
            for ci in range(6)
        }

        def error(x):
            p = moved(x)
            res = []
            for ci, (K, T, box, cls) in enumerate(cams):
                ids, cols = bycam[ci]
                if ids:
                    q, _, _ = projection(camera_corners(p[ids], T), K)
                    centers = (box[cols, :2] + box[cols, 2:]) / 2
                    res.append((q - centers).ravel())
            return np.concatenate(res)

        result = least_squares(error, x, loss="soft_l1", f_scale=20.0)
        x = result.x
    final = moved(x)
    matches = sum(
        len(match(camera_corners(final, T), K, labels, box, cls, 250.0)[0])
        for K, T, box, cls in cams
    )
    if matches < 3:
        return None, matches, it + 1
    M = I.copy()
    M[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    M[:3, 3] = x[3:]
    return M, matches, it + 1


def pose_error(M):
    return float(
        np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    ), float(np.linalg.norm(M[:3, 3]))


def estimate(points, S, raw=False):
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP

    CONFIG = KISSConfig()
    CONFIG.data.deskew = False
    CONFIG.data.max_range = 100.0
    CONFIG.data.min_range = 3.0
    CONFIG.mapping.voxel_size = 1.0
    start = time.perf_counter()
    k = KissICP(CONFIG)
    T = [None] * len(S)
    D = [None] * len(S)
    for i in reversed(range(len(S))):
        z = points[i] @ S[i][:3, :3].T + S[i][:3, 3]
        k.last_pose = I.copy()
        k.last_delta = I.copy()
        k.register_frame(z, np.array([]))
        T[i] = k.last_pose.copy() @ S[i]
        D[i] = T[i] @ np.linalg.inv(S[i])
    distances = np.zeros((len(S), len(S)))
    for i in range(len(S)):
        for j in range(i):
            # The written distance D_j^-1 D_i is symmetric in the norms.
            angle, shift = pose_error(np.linalg.inv(D[j]) @ D[i])
            distances[i, j] = distances[j, i] = angle / 0.6 + shift / 0.5
    med = int(np.argmin(distances.sum(axis=1)))
    C = {}
    for v, G in [("K-key", T[0]), ("K-med", D[med])]:
        inv = np.linalg.inv(G)
        m = []
        for s, t in zip(S, T):
            C_i = np.linalg.inv(s) @ inv @ t
            angle, shift = pose_error(s @ C_i @ np.linalg.inv(s))
            m.append(I.copy() if not raw and angle < 0.6 and shift < 0.5 else C_i)
        if v == "K-key":
            assert np.allclose(m[0], I)
        C[v] = m
    return C, med, D, (time.perf_counter() - start) * 1000


def make_pert_mat(theta_deg: float, shift_x: float) -> np.ndarray:
    """MultiCorrupt transform_points matrix: x' = x R^T + (d, 0, 0), R = Rx(-t) Ry(-t) Rz(-t)."""
    rad = -np.deg2rad(float(theta_deg))
    co, si = float(np.cos(rad)), float(np.sin(rad))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, co, -si], [0.0, si, co]], dtype=np.float64)
    Ry = np.array([[co, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, co]], dtype=np.float64)
    Rz = np.array([[co, -si, 0.0], [si, co, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = Rx @ Ry @ Rz
    M[:3, 3] = [float(shift_x), 0.0, 0.0]
    return M


B_SPECS = {"B050": (0.5, 0.5), "B100": (1.0, 1.0), "B200": (2.0, 2.0)}


def combined_rot_rad_from_a(theta_axis_deg: float) -> float:
    """Compute exact combined rotation angle (radians) directly from A-series rotation matrix."""
    R = make_pert_mat(theta_axis_deg, 0.0)[:3, :3]
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    x, y, z = u
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def file_directions(file_id: str):
    """Deterministically draw uniform unit-sphere rotation axis and horizontal xy translation direction."""
    seed = int.from_bytes(hashlib.sha256(file_id.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    while True:
        v = rng.standard_normal(3)
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            axis = v / n
            break
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    trans_dir = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.float64)
    return axis, trans_dir


def make_b_mat(file_id: str, cond: str) -> np.ndarray:
    theta_axis, shift_m = B_SPECS[cond]
    angle_rad = combined_rot_rad_from_a(theta_axis)
    axis, trans_dir = file_directions(file_id)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = rodrigues(axis, angle_rad)
    M[:3, 3] = float(shift_m) * trans_dir
    return M


def kabsch(clean, corrupt):
    x, y = clean[:, :3].astype(np.float64), corrupt[:, :3].astype(np.float64)
    xc, yc = x.mean(0), y.mean(0)
    U, _, V = np.linalg.svd((x - xc).T @ (y - yc))
    R = V.T @ np.diag([1, 1, np.linalg.det(V.T @ U.T)]) @ U.T
    t = yc - R @ xc
    errors = np.linalg.norm(x @ R.T + t - y, axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T, float(np.sqrt(np.mean(errors**2))), float(errors.max())


def relative(path):
    parts = Path(path).parts
    i = max(i for i, v in enumerate(parts) if v in ("samples", "sweeps"))
    return Path(*parts[i:])


def scan_transform(path, other):
    a = np.fromfile(path, np.float32).reshape(-1, 5)
    b = np.fromfile(other, np.float32).reshape(-1, 5)
    if np.array_equal(a, b):
        return I.copy()
    if a.shape != b.shape or not np.array_equal(a[:, 3:], b[:, 3:]):
        return None
    T, rmse, _ = kabsch(a, b)
    return T if rmse < 1e-4 else None


def synthetic(info, condition, root, *, with_missing=False):
    """Build the test input. Unrecoverable severity-2 files stay clean and are flagged for analysis."""
    result = []
    for path in file_paths(info):
        ref = scan_transform(path, root / "spatialmisalignment" / "2" / relative(path))
        if ref is None:
            result.append(None if with_missing else I.copy())
        elif np.linalg.norm(ref[:3, 3]) <= 1e-5 and np.linalg.norm(ref[:3, :3] - np.eye(3)) <= 1e-5:
            result.append(I.copy())
        elif condition in B_SPECS:
            result.append(make_b_mat(Path(path).name, condition))
        else:
            a = int(condition[1:]) / 100.0
            result.append(make_pert_mat(a, a))
    return result
