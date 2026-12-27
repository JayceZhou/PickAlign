"""Install file corrections before removing close points. Ego compensation follows registration."""

import copy
import numpy as np
from .geometry import nominal, lidar_to_world


class PreFilterKeyAlign:
    def __init__(self, key_mats):
        self.key_mats = key_mats

    def __call__(self, results):
        tok = results.get("token", results.get("sample_idx"))
        mat = self.key_mats.get(tok)
        if mat is not None:
            pts = results["points"].tensor
            R = pts.new_tensor(mat[:3, :3].T)
            t = pts.new_tensor(mat[:3, 3])
            pts[:, :3] = pts[:, :3] @ R + t
        return results


def install_scan_corrections(ds, frame_file_mats):
    key_mats = {}
    sweep_mats_by_token = {}
    for tok, mats in frame_file_mats.items():
        if not mats:
            continue
        if mats[0] is not None and not np.allclose(mats[0], np.eye(4), atol=1e-12):
            key_mats[tok] = np.asarray(mats[0], dtype=np.float64)
        sw_list = []
        any_sw = False
        for m in mats[1:]:
            if m is not None and not np.allclose(m, np.eye(4), atol=1e-12):
                sw_list.append(np.asarray(m, dtype=np.float64))
                any_sw = True
            else:
                sw_list.append(None)
        if any_sw:
            sweep_mats_by_token[tok] = sw_list

    steps = ds.pipeline.transforms
    (idx_load,) = [i for i, tr in enumerate(steps) if type(tr).__name__ == "LoadPointsFromFile"]
    (idx_sweep,) = [i for i, tr in enumerate(steps) if hasattr(tr, "sweeps_num")]
    assert idx_sweep == idx_load + 1
    origin = steps[idx_sweep]

    class PreFilterMultiSweeps(type(origin)):
        def __call__(self, results):
            tok = results.get("token", results.get("sample_idx"))
            sw_list = self._pa_sweep_mats.get(tok)
            if sw_list is not None:
                path_map = {}
                for sw_info, mat in zip(results["sweeps"], sw_list):
                    if mat is not None:
                        path_map[sw_info["data_path"]] = mat
                self._pa_active = path_map
            else:
                self._pa_active = None
            try:
                return super().__call__(results)
            finally:
                self._pa_active = None

        def _load_points(self, pts_filename):
            pts = super()._load_points(pts_filename)
            active = getattr(self, "_pa_active", None)
            if active is not None:
                mat = active.get(pts_filename)
                if mat is not None:
                    pts = np.array(pts, copy=True)
                    orig_shape = pts.shape
                    p2d = pts.reshape(-1, self.load_dim)
                    p2d[:, :3] = p2d[:, :3] @ mat[:3, :3].T + mat[:3, 3]
                    pts = p2d.reshape(orig_shape)
            return pts

    wrapped = PreFilterMultiSweeps.__new__(PreFilterMultiSweeps)
    wrapped.__dict__.update(origin.__dict__)
    wrapped._pa_sweep_mats = sweep_mats_by_token
    wrapped._pa_active = None
    steps[idx_sweep] = wrapped
    steps.insert(idx_load + 1, PreFilterKeyAlign(key_mats))
    return idx_load + 1, idx_sweep + 1


def corrected_dataset(base, infos, mats, dec=None):
    ds = copy.copy(base)
    ds.pipeline = copy.copy(base.pipeline)
    ds.pipeline.transforms = list(base.pipeline.transforms)
    ds.data_infos = copy.deepcopy(infos)
    key_idx, _ = install_scan_corrections(ds, mats)
    align = {}
    for i, row in enumerate(ds.data_infos):
        token = row["token"]
        if not dec or not dec[token]["lidar_k_hat"]:
            continue
        if i == 0 or infos[i - 1]["scene_token"] != row["scene_token"]:
            raise ValueError("Missing previous pose")
        T = np.linalg.inv(lidar_to_world(row)) @ lidar_to_world(infos[i - 1])
        align[token] = T
        for sw, S in zip(row["sweeps"], nominal(row)[1:]):
            M = T @ S
            sw["sensor2lidar_rotation"] = M[:3, :3]
            sw["sensor2lidar_translation"] = M[:3, 3]
    if align:
        ds.pipeline.transforms.insert(key_idx + 1, PreFilterKeyAlign(align))
    return ds
