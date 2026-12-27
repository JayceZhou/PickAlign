"""Box conventions, nominal poses and Hungarian association."""

import itertools
import numpy as np
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

CAM_NAMES = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)


FSD_CLASSES = (
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "barrier",
)
CLASS_MAP = np.array([CLASSES.index(c) for c in FSD_CLASSES])
H, W = 900.0, 1600.0
CROP = np.array([0.0, 260.0, 0.0, 260.0])
CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))


def pose(rotation, translation):
    m = np.eye(4)
    m[:3, :3] = Quaternion(rotation).rotation_matrix
    m[:3, 3] = translation
    return m


def rigid(rotation, translation):
    m = np.eye(4)
    m[:3, :3] = np.asarray(rotation, float)
    m[:3, 3] = translation
    return m


def nominal(info):
    values = [np.eye(4)]
    for sweep in info["sweeps"][:9]:
        values.append(rigid(sweep["sensor2lidar_rotation"], sweep["sensor2lidar_translation"]))
    return values


def file_paths(info):
    return [info["lidar_path"], *[s["data_path"] for s in info["sweeps"][:9]]]


def lidar_to_world(info):
    return pose(info["ego2global_rotation"], info["ego2global_translation"]) @ pose(
        info["lidar2ego_rotation"], info["lidar2ego_translation"]
    )


def camera_to_world(info, camera):
    return pose(info["ego2global_rotation"], info["ego2global_translation"]) @ pose(
        camera["sensor2ego_rotation"], camera["sensor2ego_translation"]
    )


def associate(centers, boxes, T_world_to_lidar):
    """Transfer velocity from the nearest previous detection within 2 m in the XY plane."""
    n = len(centers)
    v = np.zeros((n, 3))
    if not len(boxes):
        return v

    def get(b, key):
        return getattr(b, key) if hasattr(b, key) else b[key]

    xyz = np.asarray([get(b, "translation") for b in boxes], float)
    vel = np.asarray([[get(b, "velocity")[0], get(b, "velocity")[1], 0.0] for b in boxes], float)
    R, t = T_world_to_lidar[:3, :3], T_world_to_lidar[:3, 3]
    xyz = xyz @ R.T + t
    vel = vel @ R.T
    if not n:
        return v
    dist = cdist(centers[:, :2], xyz[:, :2])
    index = dist.argmin(1)
    good = dist[np.arange(n), index] <= 2.0
    v[good] = vel[index[good]]
    return v


def extrinsic(camera):
    R = np.asarray(camera["sensor2lidar_rotation"], float).T
    t = -R @ np.asarray(camera["sensor2lidar_translation"], float)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = R, t
    return result


def camera_corners(corners, T):
    return corners @ T[:3, :3].T + T[:3, 3]


def lidar_candidates(record):
    centers, pred, label, image, matrix, shape, roi = record
    keep = pred[:, -1] > 0.3
    pred = pred[keep]
    centers = centers[keep]
    lab = CLASS_MAP[np.asarray(label[keep], int)]
    # Inverse of MV2DFusion.convert_to_fsd_anno for FSD's legacy nuScenes boxes.
    dims = pred[:, [1, 0, 2]]
    yaw = -pred[:, 3].astype(float) - np.pi / 2
    pts = dims[:, None, :] * CORNERS
    x, y = pts[:, :, 0].copy(), pts[:, :, 1].copy()
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    pts[:, :, 0], pts[:, :, 1] = cos * x - sin * y, sin * x + cos * y
    return pts + centers[:, None, :], lab, centers


def roi_records(proposals):
    selected = np.asarray(proposals)[np.asarray(proposals)[:, 4] > 0.3]
    boxes = selected[:, :4].astype(float) + CROP
    return boxes, selected[:, 5].astype(int)


def projection(points, K):
    """Project all eight corners, retaining boxes with at least half their area visible."""
    projected = points @ K.T
    pixels = projected[:, :, :2] / projected[:, :, 2:].clip(1e-5)
    lo, hi = pixels.min(1), pixels.max(1)
    unclipped = ((hi - lo).clip(0)).prod(1)
    lo, hi = lo.clip(0, [W, H]), hi.clip(0, [W, H])
    area = ((hi - lo).clip(0)).prod(1)
    valid = (points[:, :, 2] > 0).all(1) & (unclipped > 0) & (area >= 0.5 * unclipped)
    return (lo + hi) * 0.5, valid, np.column_stack((lo, hi))


def match(points, K, labels, boxes, roi_labels, threshold):
    q, valid, rect = projection(points, K)
    ids = np.flatnonzero(valid)
    if not len(ids) or not len(boxes):
        return np.empty(0, int), np.empty(0, int), np.empty(0), rect
    image = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    dist = cdist(q[ids], image)
    allowed = (labels[ids, None] == roi_labels[None, :]) & (dist <= threshold)
    row, col = linear_sum_assignment(np.where(allowed, dist, 1e8))
    good = allowed[row, col]
    row, col = row[good], col[good]
    return ids[row], col, dist[row, col], rect


def bev_boxes_to_corners(arr):
    """BEVFusion box tensor [N,9] stores geometric center (x, y, z_center),
    dimensions (w, l, h), and clockwise yaw; reconstruct [N,8,3] corners in LiDAR frame
    without adding +h/2."""
    if not len(arr):
        return np.zeros((0, 8, 3), dtype=np.float64)
    centers = arr[:, :3].astype(np.float64)
    dims = arr[:, [4, 3, 5]].astype(np.float64)  # (l, w, h)
    yaw = -arr[:, 6].astype(np.float64) - np.pi / 2.0
    pts = dims[:, None, :] * CORNERS
    x, y = pts[:, :, 0].copy(), pts[:, :, 1].copy()
    co, si = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    pts[:, :, 0], pts[:, :, 1] = co * x - si * y, si * x + co * y
    return pts + centers[:, None, :]


def match_c2(points_cam, labels, K, boxes_2d, roi_cls, class_aware=True, thr=250.0):
    q, valid, _ = projection(points_cam, K)
    ids = np.flatnonzero(valid)
    if not len(ids) or not len(boxes_2d):
        return np.empty(0, dtype=np.float64)
    centers = (boxes_2d[:, :2] + boxes_2d[:, 2:]) * 0.5
    dist = cdist(q[ids], centers)
    if class_aware:
        allowed = (labels[ids, None] == roi_cls[None, :]) & (dist <= thr)
    else:
        allowed = dist <= thr
    if not allowed.any():
        return np.empty(0, dtype=np.float64)
    r, c = linear_sum_assignment(np.where(allowed, dist, 1e8))
    good = allowed[r, c]
    return dist[r[good], c[good]]


def objects(arch, pred, side):
    if arch == "mv2d":
        return lidar_candidates(side)
    boxes, scores, labels = pred
    keep = scores > 0.3
    return bev_boxes_to_corners(boxes[keep]), labels[keep], boxes[keep, :3].astype(float)


def image_boxes(arch, side, ci):
    if arch == "mv2d":
        return roi_records(side[-1][ci])
    return side[ci][:, :4], side[ci][:, 5].astype(int)


def camera_pose(info, arch, side, i, nominal_only=False):
    cam = info["cams"][CAM_NAMES[i]]
    K = np.asarray(cam["cam_intrinsic"], float)
    if arch == "mv2d" and not nominal_only:
        P = np.eye(4)
        P[:3, :3] = K
        P[1, 2] -= 260.0
        return K, np.linalg.solve(P, np.asarray(side[4][i], float))
    return K, extrinsic(cam)


def spatial_cost(info, arch, pred, side):
    """Pool all matched distances across cameras before taking a single median."""
    corners, labels, _ = objects(arch, pred, side)
    ds = []
    for i in range(6):
        K, T = camera_pose(info, arch, side, i)
        roi, cls = image_boxes(arch, side, i)
        ds.extend(match_c2(camera_corners(corners, T), labels, K, roi, cls))
    return float(np.median(ds)) if ds else np.nan


def world_boxes(info, pred, arch, for_association=False):
    """Return nuScenes boxes. The legacy BEV tensor uses a different yaw and size order."""
    boxes, scores, labels = pred
    T = lidar_to_world(info)
    xyz = boxes[:, :3].astype(float).copy()
    if arch == "mv2d" or not for_association:
        xyz[:, 2] += boxes[:, 5] / 2
    local = camera_corners(xyz, pose(info["lidar2ego_rotation"], info["lidar2ego_translation"]))
    xyz = camera_corners(xyz, T)
    vel = np.column_stack((boxes[:, 7:9], np.zeros(len(boxes)))) @ T[:3, :3].T
    q = Quaternion(info["ego2global_rotation"]) * Quaternion(info["lidar2ego_rotation"])
    result = []
    for i, lab in enumerate(labels):
        if (
            arch == "mv2d"
            and np.linalg.norm(local[i, :2]) > (50, 50, 50, 50, 50, 30, 40, 40, 40, 30)[lab]
        ):
            continue
        if for_association:
            result.append(dict(translation=xyz[i], velocity=vel[i, :2]))
            continue
        yaw = float(boxes[i, 6])
        if arch == "bf":
            yaw = -yaw - np.pi / 2
        dims = boxes[i, [4, 3, 5]] if arch == "mv2d" else boxes[i, 3:6]
        result.append(
            dict(
                sample_token=info["token"],
                translation=xyz[i].tolist(),
                size=dims.tolist(),
                rotation=(q * Quaternion(axis=[0, 0, 1], radians=yaw)).elements.tolist(),
                velocity=vel[i, :2].tolist(),
                detection_name=CLASSES[lab],
                detection_score=float(scores[i]),
            )
        )
    return result


def lag_distances(prev, cur, arch, pred, side, previous_pred, nominal_only=False):
    """Rows follow CAM_NAMES. Columns correspond to relative lags 0, +1 and -1."""
    corners, labels, centers = objects(arch, pred, side)
    T0 = lidar_to_world(cur)
    T1 = lidar_to_world(prev)
    dt = (cur["timestamp"] - prev["timestamp"]) * 1e-6
    old = world_boxes(prev, previous_pred, arch, True)
    v = associate(centers, old, np.linalg.inv(T0)) @ T0[:3, :3].T
    shift = (v * dt)[:, None, :]
    now = camera_corners(corners, T0)
    later = camera_corners(corners, T1) + shift
    mat = np.full((6, 3), np.nan)
    for ci, cn in enumerate(CAM_NAMES):
        cam = cur["cams"][cn]
        K = np.asarray(cam["cam_intrinsic"], float)
        C0 = np.linalg.inv(camera_to_world(cur, cam))
        C1 = np.linalg.inv(camera_to_world(prev, prev["cams"][cn]))
        if arch == "mv2d" and not nominal_only:
            used = camera_pose(cur, arch, side, ci)[1] @ np.linalg.inv(T0)
            C1 = used @ np.linalg.inv(C0) @ C1
            C0 = used
        roi, cls = image_boxes(arch, side, ci)
        for j, (points, T) in enumerate(((now, C0), (later, C0), (now - shift, C1))):
            ds = match_c2(camera_corners(points, T), labels, K, roi, cls, arch == "bf")
            if len(ds):
                mat[ci, j] = np.median(ds)
    return mat
