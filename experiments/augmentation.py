"""Train-only deterministic on-load misalignment, before nominal sweep fusion."""

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from mmdet.datasets import DATASETS, PIPELINES
from mmdet3d.datasets.pipelines import LoadPointsFromMultiSweeps
from projects.mmdet3d_plugin.datasets.nuscenes_dataset import CustomNuScenesDataset
from projects.mmdet3d_plugin.datasets.samplers.group_sampler import (
    InfiniteGroupEachSampleInBatchSampler,
)


def draw(token, epoch, nfiles, ncams=6):
    seed = int.from_bytes(hashlib.sha256((token + str(epoch)).encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    family = ("spatial", "temporal", "clean")[int(rng.integers(3))]
    severity = int(rng.integers(1, 4))
    p = 0.2 * severity
    files = (rng.random(nfiles) < p).tolist() if family == "spatial" else [False] * nfiles
    lidar = bool(rng.random() < p) if family == "temporal" else False
    cameras = (rng.random(ncams) < p).tolist() if family == "temporal" else [False] * ncams
    S = np.eye(4)
    S[:3, :3] = (
        Rotation.from_euler("x", -severity, degrees=True).as_matrix()
        @ Rotation.from_euler("y", -severity, degrees=True).as_matrix()
        @ Rotation.from_euler("z", -severity, degrees=True).as_matrix()
    )
    S[:3, 3] = [2.0, 0.0, 0.0]
    return dict(
        token=token,
        epoch=epoch,
        seed=seed,
        family=family,
        severity=severity,
        p=p,
        files=files,
        lidar=lidar,
        cameras=cameras,
        transform=S,
    )


@PIPELINES.register_module()
class MisalignedKeyTransform:
    def __call__(self, results):
        M = results.get("_pa_key")
        if M is not None:
            q = results["points"].tensor
            xyz = q[:, :3].cpu().numpy() @ M[:3, :3].T + M[:3, 3]
            q[:, :3] = q.new_tensor(xyz)
        return results


@PIPELINES.register_module()
class MisalignedSweeps(LoadPointsFromMultiSweeps):
    def __call__(self, results):
        self._active = results.get("_pa_sweep", {})
        try:
            return super().__call__(results)
        finally:
            self._active = {}

    def _load_points(self, filename):
        x = super()._load_points(filename)
        M = self._active.get(filename)
        if M is not None:
            x = np.array(x, copy=True).reshape(-1, self.load_dim)
            x[:, :3] = x[:, :3] @ M[:3, :3].T + M[:3, 3]
        return x


@DATASETS.register_module()
class MisalignedDataset(CustomNuScenesDataset):
    def __init__(self, misalignment=False, **kwargs):
        self.misalignment = misalignment
        self._active_epoch = 0
        self.last_augmentation = None
        super().__init__(**kwargs)
        self._by_token = {r["token"]: r for r in self.data_infos}

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, self._active_epoch = idx
        return super().__getitem__(idx)

    def get_data_info(self, index):
        data = super().get_data_info(index)
        if not self.misalignment:
            return data
        info = self.data_infos[index]
        d = draw(info["token"], self._active_epoch, 1 + len(info["sweeps"]), len(info["cams"]))
        source = dict(key=None, sweeps=[], cameras={})
        if d["family"] == "spatial":
            M = d["transform"]
            data["_pa_key"] = M if d["files"][0] else None
            data["_pa_sweep"] = {
                sw["data_path"]: M for sw, flag in zip(info["sweeps"], d["files"][1:]) if flag
            }
        elif d["family"] == "temporal" and info["prev"]:
            previous = self._by_token[info["prev"]]
            assert previous["scene_token"] == info["scene_token"]
            if d["lidar"]:
                data["pts_filename"] = previous["lidar_path"]
                source["key"] = previous["token"]
                if len(info["sweeps"]) == len(previous["sweeps"]):
                    data["sweeps"] = [
                        dict(now, data_path=before["data_path"])
                        for now, before in zip(info["sweeps"], previous["sweeps"])
                    ]
                    source["sweeps"] = [sw["sample_data_token"] for sw in previous["sweeps"]]
            data["img_filename"] = list(data["img_filename"])
            for i, (name, flag) in enumerate(zip(info["cams"], d["cameras"])):
                if flag:
                    data["img_filename"][i] = previous["cams"][name]["data_path"]
                    source["cameras"][name] = previous["cams"][name]["sample_data_token"]
        d["sources"] = source
        self.last_augmentation = d
        return data


class EpochSampler(InfiniteGroupEachSampleInBatchSampler):
    """Tag indices with the official iteration-defined epoch before worker prefetch."""

    iterations_per_epoch = 1
    resume_iter = 0

    def __iter__(self):
        for i, batch in enumerate(super().__iter__()):
            if i < self.resume_iter:
                continue
            epoch = i // self.iterations_per_epoch
            yield [(index, epoch) for index in batch]
