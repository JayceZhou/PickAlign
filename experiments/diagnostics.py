"""Offline only. Recover physical transforms and score selection and keyframe pose error."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from pickalign.geometry import file_paths, lidar_to_world
from pickalign.spatial import I, mean_se3, rotation_deg, select_with_rho
from pickalign.temporal import CONFIG
from pickalign.run import SYNTH
from .controls import scan_transform, synthetic, relative


def distance(M):
    return float(np.hypot(rotation_deg(M) / 0.6, np.linalg.norm(M[:3, 3]) / 0.5))


def reference(groups, poses):
    scores = [distance(mean_se3([poses[i] for i in members])) for members in groups]
    return np.flatnonzero(np.abs(np.array(scores) - min(scores)) <= 1e-8).tolist()


def sequence(infos, root):
    with infos.open("rb") as f:
        rows = pickle.load(f)["infos"]
    samples = json.loads((root / "v1.0-trainval/sample.json").read_text())
    by_token = {s["token"]: s["scene_token"] for s in samples}
    scenes = {}
    for r in rows:
        scene = by_token[r["token"]]
        r["scene_token"] = scene
        r["lidar_path"] = root / relative(r["lidar_path"])
        for sw in r["sweeps"]:
            sw["data_path"] = root / relative(sw["data_path"])
        scenes.setdefault(scene, []).append(r)
    for seq in scenes.values():
        seq.sort(key=lambda x: x["timestamp"])
    return scenes


def stats(seq, data, poses, rho):
    result = []
    for i, r in enumerate(seq):
        t = r["token"]
        q = data["plans"][t]
        P = poses[t]
        groups = q["groups"]
        action = data["decisions"].get(t, {}).get("lidar_k_hat", 0)
        T = np.linalg.inv(lidar_to_world(r)) @ lidar_to_world(seq[i - 1]) if i and action else I
        stat = dict(token=t, groups=len(groups))
        if P[0] is not None:
            M = np.asarray(q["correction"][0]) @ P[0]
            stat.update(
                key_perturbed=distance(P[0]) > 1e-4,
                spatial=[rotation_deg(M), float(np.linalg.norm(M[:3, 3]))],
                final=[rotation_deg(T @ M), float(np.linalg.norm((T @ M)[:3, 3]))],
            )
        if len(groups) > 1 and all(m is not None for m in P):
            correct = reference(groups, P)
            costs = {int(k): v for k, v in q["costs"].items() if v is not None and np.isfinite(v)}
            pick = select_with_rho(groups, costs, rho)
            stat.update(hit=pick in correct, key_correct=0 in correct)
            good = [v for k, v in costs.items() if k in correct]
            bad = [v for k, v in costs.items() if k not in correct]
            if good and bad:
                stat["margin"] = min(bad) - min(good)
        result.append(stat)
    return result


def summarize(rows):
    valid = [x for x in rows if "hit" in x]
    result = dict(frames=len(rows), multi=sum(x["groups"] > 1 for x in rows), valid=len(valid))
    if valid:
        result["accuracy"] = float(np.mean([x["hit"] for x in valid]))
        for k in (True, False):
            a = [x["hit"] for x in valid if x["key_correct"] == k]
            if a:
                result["key_correct" if k else "key_wrong"] = float(np.mean(a))
    margins = [x["margin"] for x in rows if "margin" in x]
    if margins:
        result["median_margin_px"] = float(np.median(margins))
    for name in ("spatial", "final"):
        a = [x[name] for x in rows if name in x]
        if a:
            result["valid_poses"] = len(a)
            result[name + "_median_p90"] = np.percentile(a, [50, 90], axis=0).tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("infos", "nuscenes", "corrupt", "run", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--rho",
        type=float,
        default=1 / 3,
        help="Rescore selection only. Poses use saved corrections",
    )
    p.add_argument(
        "--condition",
        choices=["spatialmisalignment_" + str(i) for i in (1, 2, 3)] + list(SYNTH),
        required=True,
    )
    p.add_argument("--split", choices=["dev30", "val120", "val150"], default="val150")
    a = p.parse_args()
    split = json.loads((CONFIG / "scenes.json").read_text())
    scenes = (
        sorted(set(split["val150"]) - set(split["dev30"]))
        if a.split == "val120"
        else split[a.split]
    )
    infos = sequence(a.infos, a.nuscenes)
    all_rows = []
    for scene in scenes:
        seq = infos[scene]
        data = json.loads((a.run / a.condition / (scene + ".json")).read_text())
        poses = {}
        for r in seq:
            if a.condition in SYNTH:
                values = synthetic(r, a.condition, a.corrupt, with_missing=True)
            else:
                root = a.corrupt.joinpath(*a.condition.rsplit("_", 1))
                values = [scan_transform(f, root / relative(f)) for f in file_paths(r)]
            poses[r["token"]] = values
        all_rows.extend(stats(seq, data, poses, a.rho))
    report = summarize(all_rows)
    print(report)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(dict(summary=report, rows=all_rows), allow_nan=False))


if __name__ == "__main__":
    main()
