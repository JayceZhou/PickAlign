"""Refit clean-only likelihoods and threshold quantiles from the designated splits."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from pickalign.geometry import lidar_to_world, rigid
from pickalign.spatial import downsample_o3d, register, load_xyz_path, I
from pickalign.temporal import (
    CONFIG,
    TRANS,
    apply_missing_rule,
    density_coefficients,
    speed,
    trunc_chamfer_mean,
)
from .controls import relative


def tables(values, limit):
    return {key: density_coefficients(gaussian_kde(x), limit) for key, x in values.items()}


def calibrate_camera(folder, scenes):
    ok, bad = [], []
    for scene in scenes:
        rows = json.loads((folder / "clean" / (scene + ".json")).read_text())["plans"]
        for row in rows.values():
            for v in row.get("pairs", []):
                vals = apply_missing_rule(v)
                if vals is not None:
                    ok.append(vals[0])
                    bad.extend(vals[1:])
    if not ok:
        raise ValueError("Use --calibration-pass on clean development scenes first")
    return tables(dict(d_ok=ok, d_bad=bad), 250.0)


def cloud(path):
    return np.asarray(downsample_o3d(load_xyz_path(path), I, 0.4).points)


def lidar(root, infos, scenes, executor):
    samples = json.loads((root / "v1.0-trainval/sample.json").read_text())
    lookup = {s["token"]: s["scene_token"] for s in samples if s["scene_token"] in scenes}
    groups = defaultdict(list)
    with infos.open("rb") as f:
        for r in pickle.load(f)["infos"]:
            if r["token"] not in lookup:
                continue
            r["lidar_path"] = root / relative(r["lidar_path"])
            for s in r["sweeps"]:
                s["data_path"] = root / relative(s["data_path"])
            groups[lookup[r["token"]]].append(r)
    if set(groups) != set(scenes):
        raise ValueError("Incomplete training infos")
    q, g, dup = [], [], []
    e = defaultdict(list)
    for scene in scenes:
        seq = sorted(groups[scene], key=lambda r: r["timestamp"])
        poses = [lidar_to_world(r) for r in seq]
        pts = [cloud(r["lidar_path"]) for r in seq]
        for i, r in enumerate(seq):
            d = register(r, tau_q=np.inf, executor=executor)
            q.extend(d["q"])
            g.extend(z for z in d["gain"] if z is not None)
            near = [s for s in r["sweeps"] if s["timestamp"] < r["timestamp"]]
            if near and len(pts[i]):
                sw = max(near, key=lambda s: s["timestamp"])
                S = rigid(sw["sensor2lidar_rotation"], sw["sensor2lidar_translation"])
                target = cloud(sw["data_path"])
                if len(target):
                    dup.append(trunc_chamfer_mean(pts[i], cKDTree(target), np.linalg.inv(S)))
            if not i or speed(seq, i) < 1.0 or not len(pts[i]):
                continue
            if len(pts[i - 1]):
                tree = cKDTree(pts[i - 1])
                for a, b in TRANS:
                    if i - 1 - a < 0:
                        continue
                    target = np.linalg.inv(poses[i - 1 - a]) @ poses[i - b]
                    e["e_ok1" if (a, b) == (0, 0) else "e_bad"].append(
                        trunc_chamfer_mean(pts[i], tree, target)
                    )
            if i >= 2 and len(pts[i - 2]):
                e["e_ok2"].append(
                    trunc_chamfer_mean(
                        pts[i], cKDTree(pts[i - 2]), np.linalg.inv(poses[i - 2]) @ poses[i]
                    )
                )
        print(scene, len(q), flush=True)
    return dict(
        tau_q=float(np.quantile(q, 0.01)),
        tau_g=float(np.quantile(g, 0.99)),
        tau_dup=float(np.quantile(dup, 0.99)),
        lidar=tables(e, 1.0),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("train-infos", "nuscenes", "mv2d", "bf", "base", "output"):
        p.add_argument("--" + arg, type=Path, required=arg == "output")
    args = p.parse_args()
    split = json.loads((CONFIG / "scenes.json").read_text())
    cfg = json.loads((args.base or CONFIG / "densities.json").read_text())
    if args.train_infos:
        if not args.nuscenes:
            p.error("Supply --nuscenes for LiDAR calibration")
        with ThreadPoolExecutor(max_workers=9) as executor:
            cfg.update(lidar(args.nuscenes, args.train_infos, split["train30"], executor))
    for key in ("mv2d", "bf"):
        if getattr(args, key):
            cfg[key] = calibrate_camera(getattr(args, key), split["dev30"])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(cfg, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
