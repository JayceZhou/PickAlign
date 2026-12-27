"""Offline temporal diagnostics. These label-dependent outputs are excluded from the main method."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from pickalign.geometry import CAM_NAMES, lidar_to_world, world_boxes
from pickalign.spatial import I
from .controls import relative
from .diagnostics import distance, sequence


def lidar_signature(path):
    stat = path.stat()
    with path.open("rb") as stream:
        first = stream.read(2560)
        if stat.st_size >= 5120:
            stream.seek(-2560, 2)
            last = stream.read(2560)
        else:
            last = b""
    return stat.st_size, hashlib.blake2b(first + last, digest_size=16).digest()


def thumb(path):
    rgb = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
    if rgb is None:
        raise FileNotFoundError(path)
    return cv2.resize(rgb, (24, 14), interpolation=cv2.INTER_AREA)


def closest_image(rgb, options, view, photos):
    keys = [t for t in options if t in photos]
    if not keys:
        return None, None
    pair = np.stack([photos[t][view] for t in keys]).astype(np.float32)
    error = np.abs(pair - rgb.astype(np.float32)).mean((1, 2, 3))
    order = np.argsort(error)
    best = order[0]
    # Require the best decoded thumbnail to match within JPEG recompression noise,
    # with a margin to the second candidate.
    if error[best] > 3.0 or len(order) > 1 and error[order[1]] - error[best] < 0.25:
        return None, float(error[best])
    return keys[best], float(error[best])


def ground_truth(scenes, root, corrupt):
    info = {r["token"]: r for seq in scenes.values() for r in seq}
    candidates = {t: {t} for t in info}
    for order in [
        list(info),
        sorted(info, key=lambda t: info[t]["timestamp"]),
        *[[r["token"] for r in seq] for seq in scenes.values()],
    ]:
        for i, t in enumerate(order):
            candidates[t].update(order[max(0, i - 2) : i])
    photos = {}

    def load(t):
        if t not in photos:
            photos[t] = [thumb(root / relative(info[t]["cams"][c]["data_path"])) for c in CAM_NAMES]

    out = {}
    for seq in scenes.values():
        for i, r in enumerate(seq):
            t = r["token"]
            for x in candidates[t]:
                load(x)
            sig = lidar_signature(corrupt / relative(r["lidar_path"]))
            k = next(
                (a for a in (0, 1) if i >= a and lidar_signature(seq[i - a]["lidar_path"]) == sig),
                -1,
            )
            lag = [k]
            for j, cn in enumerate(CAM_NAMES):
                im = thumb(corrupt / relative(r["cams"][cn]["data_path"]))
                source, _ = closest_image(im, sorted(candidates[t]), j, photos)
                lag.append(
                    next((a for a in (0, 1) if i >= a and seq[i - a]["token"] == source), -1)
                )
            out[t] = lag
    return out


def replace(seq, plans, decisions, truth, variant):
    result = copy.deepcopy(decisions)
    for i, row in enumerate(seq):
        t = row["token"]
        k, *c = truth[t]
        d = result[t]
        if variant in ("gt-lidar", "gt-all") and i and k in (0, 1):
            T = np.linalg.inv(lidar_to_world(row)) @ lidar_to_world(seq[i - 1])
            M = T if k else I
            residual = np.asarray(plans[t]["correction"][0]) @ np.linalg.inv(M)
            d["lidar_k_hat"] = int(distance(T @ residual) < distance(residual))
        if variant in ("gt-camera", "gt-all"):
            d["cam_k_hat"] = [a if a in (0, 1) else b for a, b in zip(c, d["cam_k_hat"])]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "nuscenes",
        "infos",
        "corrupt",
        "truth",
        "repo",
        "config",
        "checkpoint",
        "run",
        "out",
    ):
        p.add_argument(
            "--" + arg,
            type=lambda x: Path(x).resolve(),
            required=arg in ("nuscenes", "infos", "corrupt", "truth"),
        )
    p.add_argument(
        "--condition", required=True, choices=["temporalmisalignment_" + str(i) for i in (1, 2, 3)]
    )
    p.add_argument(
        "--variant", choices=("labels", "gt-lidar", "gt-camera", "gt-all"), default="labels"
    )
    a = p.parse_args()
    a.sensor_root = a.corrupt.joinpath(*a.condition.rsplit("_", 1))
    if a.variant == "labels":
        labels = ground_truth(sequence(a.infos, a.nuscenes), a.nuscenes, a.sensor_root)
        a.truth.parent.mkdir(parents=True, exist_ok=True)
        a.truth.write_text(json.dumps(labels))
        return
    if not all([a.repo, a.config, a.checkpoint, a.run, a.out]):
        p.error("Missing detector or output arguments")
    if a.out == a.run:
        p.error("Keep offline controls separate from PickAlign results")
    import torch
    from pickalign.hosts import MV2D, infer, make_dataset

    a.arch = "mv2d"
    sys.path.insert(0, str(a.repo))
    os.chdir(a.repo)
    base, scenes, cfg = make_dataset(a)
    host = MV2D(cfg, a)
    labels = json.loads(a.truth.read_text())
    with torch.no_grad():
        for scene in sorted(set(scenes.values())):
            seq = sorted(
                (r for r in base.data_infos if r["scene_token"] == scene),
                key=lambda r: r["timestamp"],
            )
            data = json.loads((a.run / a.condition / (scene + ".json")).read_text())
            dec = replace(seq, data["plans"], data["decisions"], labels, a.variant)
            mats = {t: [np.asarray(m) for m in v["correction"]] for t, v in data["plans"].items()}
            pred, _ = infer(host, base, seq, mats, dec, False)
            results = {r["token"]: world_boxes(r, pred[r["token"]], a.arch) for r in seq}
            path = a.out / a.variant / a.condition / (scene + ".json")
            if path.resolve().parent.parent == a.run:
                raise ValueError("Use a different destination")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(dict(results=results, offline_control=a.variant), allow_nan=False)
            )


if __name__ == "__main__":
    main()
