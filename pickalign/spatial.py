"""Spatial correction in each scan's native coordinates."""

import hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .geometry import nominal, file_paths

I = np.eye(4)
MAX_ANGLE_DEG, MAX_SHIFT_M = 0.6, 0.5
TAU_Q = 0.36651300695726863
TAU_G = 0.09258500040554499


def rotation_deg(matrix):
    return float(np.degrees(Rotation.from_matrix(matrix[:3, :3]).magnitude()))


def poses_agree(matrix):
    return (
        rotation_deg(matrix) < MAX_ANGLE_DEG and float(np.linalg.norm(matrix[:3, 3])) < MAX_SHIFT_M
    )


def estimated_groups(estimates):
    """Group zero contains the keyframe. Other groups are connected components.

    The input contains only sweep estimates. Group indices refer to the full
    sequence with the keyframe prepended, so scan i uses estimates[i - 1].
    """
    groups = []
    keyframe = [0]
    remaining = []
    for i, H in enumerate(estimates, 1):
        if poses_agree(H):
            keyframe.append(i)
        else:
            remaining.append(i)
    groups.append(keyframe)
    parent = {i: i for i in remaining}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for i in remaining:
        for j in remaining:
            if i >= j:
                continue
            relative = estimates[i - 1] @ np.linalg.inv(estimates[j - 1])
            if poses_agree(relative):
                union(i, j)
    components = {}
    for i in remaining:
        components.setdefault(find(i), []).append(i)
    groups.extend(sorted(v) for v in components.values())
    return groups


def chordal_mean_rotation(rotations):
    M = np.sum(rotations, axis=0)
    U, _, Vt = np.linalg.svd(M)
    d = np.linalg.det(U @ Vt)
    S = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    return U @ S @ Vt


def mean_se3(transforms):
    mats = [np.asarray(T, dtype=np.float64) for T in transforms]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = chordal_mean_rotation([m[:3, :3] for m in mats])
    out[:3, 3] = np.mean([m[:3, 3] for m in mats], axis=0)
    return out


def corrections_for_anchor(H_est_sweeps, S_list, groups, anchor_idx):
    """Equation (3). Map each point in its original scan coordinates.

    S_i maps scan i into the nominal keyframe. H_i registers the nominal
    sweep to the observed keyframe. Undo the reference pose in that frame
    before conjugating back to the file frame and averaging within groups.
    """
    n_files = 1 + len(H_est_sweeps)
    H_all = [np.eye(4, dtype=np.float64)] + [np.asarray(h, dtype=np.float64) for h in H_est_sweeps]
    S_all = [np.asarray(s, dtype=np.float64) for s in S_list]
    anchor = groups[anchor_idx]
    reference = np.eye(4) if 0 in anchor else mean_se3([H_all[i] for i in anchor])
    inverse = np.linalg.inv(reference)
    result = [np.eye(4) for _ in range(n_files)]
    for group_index, members in enumerate(groups):
        if group_index == anchor_idx:
            continue
        candidates = []
        for i in members:
            S = S_all[i]
            candidates.append(np.linalg.inv(S) @ inverse @ H_all[i] @ S)
        shared = mean_se3(candidates)
        for i in members:
            result[i] = shared
    return result


def select_with_rho(groups, costs, rho=1 / 3):
    """Equation (4) and the singleton rule. Break exact ties by group index."""
    valid = [
        (float(costs[i]), i) for i in range(len(groups)) if i in costs and np.isfinite(costs[i])
    ]
    if not valid:
        return None
    supported = [(cost, i) for cost, i in valid if len(groups[i]) >= 2]
    if not supported:
        return min(valid)[1]
    best_cost, best_group = min(supported)
    singletons = [(cost, i) for cost, i in valid if len(groups[i]) == 1 and cost < rho * best_cost]
    return min(singletons)[1] if singletons else best_group


def load_xyz_path(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)


def downsample_o3d(xyz, transform, voxel):
    import open3d as o3d

    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    horizontal = np.linalg.norm(points[:, :2], axis=1)
    points = points[(horizontal >= 3.0) & (horizontal <= 60.0)]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud = cloud.voxel_down_sample(voxel)
    return cloud


def run_icp(source, target, distances, max_iter):
    import open3d as o3d

    transform = np.eye(4)
    result = None
    for dist in distances:
        result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            dist,
            transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter),
        )
        transform = result.transformation
    return (
        np.array(result.transformation, dtype=np.float64, copy=True),
        float(result.fitness),
        float(result.inlier_rmse),
    )


def transform(points, mat):
    return points @ mat[:3, :3].T + mat[:3, 3]


def overlap(points, tree, H=I):
    if not len(points) or tree is None:
        return 0.0
    return float(np.mean(tree.query(transform(points, H), workers=1)[0] < 0.3))


def split_gain(xyz, S, sd_token, target, tree):
    """Fit ICP on half the points and measure overlap gain on the held-out half."""
    import open3d as o3d

    seed = int.from_bytes(hashlib.sha256(sd_token.encode()).digest()[:8], "big")
    order = np.random.default_rng(seed).permutation(len(xyz))
    A, B = np.array_split(order, 2)
    src = downsample_o3d(xyz[A], S, 0.4)
    held = np.asarray(downsample_o3d(xyz[B], S, 0.4).points)
    if not len(src.points) or not len(held) or tree is None:
        return I.copy(), None
    src.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
    H, _, _ = run_icp(src, target, (3.0, 0.5), 30)
    qi, qh = overlap(held, tree), overlap(held, tree, H)
    return H, qh - qi


def register(info, perturb=None, *, tau_q=TAU_Q, tau_g=TAU_G, executor=None, fast=False):
    """Pass perturb only to simulate an experiment on clean files."""
    import open3d as o3d

    S = nominal(info)
    if perturb is None:
        perturb = [I] * len(S)
    if len(perturb) != len(S):
        raise ValueError("Expected one transform per scan")
    paths = file_paths(info)

    def scan(i):
        return transform(load_xyz_path(paths[i]), perturb[i])

    key = downsample_o3d(scan(0), I, 0.4)
    tree = cKDTree(np.asarray(key.points)) if len(key.points) else None
    sweeps = [scan(i) for i in range(1, len(S))]
    full = [downsample_o3d(x, s, 0.4) for x, s in zip(sweeps, S[1:])]
    if fast:
        from .radius import queries

        ds = queries([np.asarray(p.points) for p in [key, *full]], 0.3)
        qs = [float(np.mean(d < 0.3)) if len(d) else 0.0 for d in ds]
    else:
        qs = [overlap(np.asarray(p.points), tree) for p in full]
    params = o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30)
    if tree is not None and any(q < tau_q for q in qs):
        key.estimate_normals(params)

    def solve(i):
        if qs[i] >= tau_q or not len(full[i].points) or tree is None:
            return I.copy(), None
        if tau_g is None:
            full[i].estimate_normals(params)
            return run_icp(full[i], key, (3.0, 0.5), 30)[0], None
        token = info["sweeps"][i]["sample_data_token"]
        H, gain = split_gain(sweeps[i], S[i + 1], token, key, tree)
        return (H if gain is not None and gain >= tau_g else I.copy()), gain

    rows = list((executor.map if executor else map)(solve, range(len(qs))))
    H = [x for x, _ in rows]
    return dict(H_est=H, groups_est=estimated_groups(H), S=S, q=qs, gain=[v for _, v in rows])


def corrections(reg, anchor):
    if anchor is None:
        return [I.copy() for _ in reg["S"]]
    return corrections_for_anchor(reg["H_est"], reg["S"], reg["groups_est"], anchor)


def select(reg, score, rho=1 / 3):
    """score(mats) evaluates only projected box distances. No pose labels enter this path."""
    groups = reg["groups_est"]
    costs = {k: score(corrections(reg, k)) for k in range(len(groups))} if len(groups) > 1 else {}
    anchor = select_with_rho(groups, costs, rho)
    return corrections(reg, anchor), anchor, costs
