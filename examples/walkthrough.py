"""Two small examples for Sections 4.1 and 4.2. All observations here are synthetic."""

import numpy as np

from pickalign.spatial import corrections, estimated_groups, select_with_rho
from pickalign.temporal import load_calibration, run_filter


def translation(x):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix


def spatial_example():
    # Five scans observe one static scene. The first three, including the
    # keyframe, are shifted by +2 m. Set all nominal poses to I for clarity.
    # ICP maps each sweep to the observed keyframe, so the last two need +2 m.
    H = [translation(x) for x in (0, 0, 2, 2)]
    groups = estimated_groups(H)
    assert groups == [[0, 1, 2], [3, 4]]

    # Imagine the detector returned these median image distances in pixels.
    # Only the ranking enters the choice. The distances never become meters.
    costs = {0: 84.0, 1: 12.0}
    choice = select_with_rho(groups, costs, rho=1 / 3)
    registration = dict(S=[np.eye(4)] * 5, H_est=H, groups_est=groups)
    C = corrections(registration, choice)
    shifts = [float(c[0, 3]) for c in C]
    print("Reference scans", groups[choice], "and x corrections in meters", shifts)
    np.testing.assert_allclose(shifts, [-2, -2, -2, 0, 0])

    # A singleton needs a strict improvement over the best multi-scan group.
    groups = [[0, 1], [2]]
    assert select_with_rho(groups, {0: 30.0, 1: 10.0}, 1 / 3) == 0
    assert select_with_rho(groups, {0: 30.0, 1: 9.0}, 1 / 3) == 1


def temporal_example():
    # A moving vehicle receives the same point cloud twice. Camera 0 also
    # repeats its image. The other five cameras receive new images.
    lidar = {"b": dict(frame_idx=1, ego_speed=5.0, scores={(0, 1): 0.0})}
    images = {
        "a": dict(ego_speed=0.0, f_C=[np.nan] * 6),
        "b": dict(ego_speed=5.0, f_C=[0.0, 0.1, 0.1, 0.1, 0.1, 0.1]),
    }
    # No box matches are available, so within-sensor evidence drives this step.
    result = run_filter(["a", "b"], lidar, images, {}, load_calibration("mv2d"))
    late = result["b"]
    print("LiDAR lag", late["lidar_k_hat"], "and camera lags", late["cam_k_hat"])
    assert late["lidar_k_hat"] == 1
    assert late["cam_k_hat"] == [1, 0, 0, 0, 0, 0]


if __name__ == "__main__":
    spatial_example()
    temporal_example()
