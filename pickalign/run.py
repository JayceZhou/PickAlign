"""Run a frozen detector with spatial correction and causal lag inference, one scene at a time."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import nominal, spatial_cost, world_boxes, file_paths
from .spatial import I, TAU_Q, TAU_G, register, corrections, select, transform, load_xyz_path
from .temporal import load_calibration, observations, run_filter

FAMILIES = (
    "spatialmisalignment",
    "temporalmisalignment",
    "fog",
    "snow",
    "beamsreducing",
    "pointsreducing",
    "missingcamera",
    "motionblur",
    "dark",
    "brightness",
)
CONDITIONS = ["clean"] + [f"{f}_{i}" for f in FAMILIES for i in range(1, 4)]
SYNTH = ("A025", "A050", "A100", "B050", "B100", "B200")


def plan_frame(args, host, base, info, executor):
    from .hosts import infer

    token = info["token"]
    S = nominal(info)
    P = [I] * len(S)
    if args.condition in SYNTH:
        from experiments.controls import synthetic

        P = synthetic(info, args.condition, args.corrupt)
    identity = [I] * len(S)

    def combine(mats):
        return [c @ p for c, p in zip(mats, P)]

    def probe(mats):
        pred, side = infer(host, base, [info], {token: combine(mats)})
        return pred[token], side[token]

    def cost(mats):
        return spatial_cost(info, args.arch, *probe(mats))

    if args.spatial == "off":
        return P, {}
    if args.spatial.startswith("kiss"):
        from experiments.controls import estimate

        pts = [transform(load_xyz_path(f), p) for f, p in zip(file_paths(info), P)]
        k, idx, _, _ = estimate(pts, S, args.raw_kiss)
        return combine(k["K-med" if args.spatial == "kiss-med" else "K-key"]), dict(medoid=idx)
    reg = register(
        info,
        P,
        tau_q=args.tau_q,
        tau_g=None if args.no_gate else args.tau_g,
        executor=executor,
        fast=args.fast,
    )
    groups = reg["groups_est"]
    anchor = None
    costs = {}
    C = identity
    if args.spatial in ("pickalign", "refine"):
        C, anchor, costs = select(reg, cost, args.rho)
    elif len(groups) > 1:
        if args.spatial in ("largest", "key"):
            anchor = int(np.argmax(list(map(len, groups)))) if args.spatial == "largest" else 0
            C = corrections(reg, anchor)
        else:
            H = [I, *reg["H_est"]]

            def align(Q):
                return [np.linalg.inv(s) @ Q @ h @ s for s, h in zip(S, H)]

            if args.spatial == "optimize":
                from experiments.controls import optimize_pose

                Q, _, _ = optimize_pose(probe(align(I))[1], info)
            else:
                Q = np.asarray(args.estimates[token], float)
            if Q is not None:
                C = align(Q)
    return combine(C), dict(
        groups=groups,
        selected=anchor,
        costs={str(i): v if np.isfinite(v) else None for i, v in costs.items()},
        correction=[m.tolist() for m in C],
        overlap=reg["q"],
        gain=reg["gain"],
    )


def run_scene(args, host, base, seq, cal, executor):
    from .hosts import infer

    start = time.perf_counter()
    mats, plans = {}, {}
    for info in seq:
        t = info["token"]
        mats[t], plans[t] = plan_frame(args, host, base, info, executor)
    prepared = time.perf_counter()
    need_side = args.temporal != "off" or args.calibration_pass or args.spatial == "refine"
    pred, side = infer(host, base, seq, mats, need_side=need_side)
    first = time.perf_counter()
    tokens = [r["token"] for r in seq]
    decisions = {}
    if need_side:
        nominal_only = args.calibration_pass or (
            args.condition.startswith(("clean", "temporalmisalignment"))
            and all(np.allclose(m, I, atol=1e-12) for ms in mats.values() for m in ms)
        )
        t1, fc, t2 = observations(seq, mats, args.arch, pred, side, nominal_only, fast=args.fast)
        if args.calibration_pass:
            for t, row in t2.items():
                if row["ego_speed"] >= 1:
                    plans[t]["pairs"] = [
                        [float(d) if np.isfinite(d) else None for d in x]
                        for x in row[cal["selected_pair_key"]]
                    ]
        decisions = run_filter(tokens, t1, fc, t2, cal, args.temporal)
    filtered = time.perf_counter()
    if any(d["lidar_k_hat"] or any(d["cam_k_hat"]) for d in decisions.values()):
        pred, side = infer(host, base, seq, mats, decisions, args.spatial == "refine")
    if args.spatial == "refine":
        from experiments.controls import optimize_pose

        refine = {}
        for r in seq:
            t = r["token"]
            Q, _, _ = optimize_pose(side[t], r)
            if Q is not None:
                refine[t] = Q
        pred, _ = infer(host, base, seq, mats, decisions, False, refine=refine)
    elapsed = time.perf_counter() - start
    results = {r["token"]: world_boxes(r, pred[r["token"]], args.arch) for r in seq}
    return dict(
        results=results,
        plans=plans,
        decisions=decisions,
        seconds=dict(
            spatial=prepared - start,
            first_pass=first - prepared,
            temporal=filtered - first,
            total=elapsed,
        ),
    )


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "repo",
        "config",
        "checkpoint",
        "nuscenes",
        "infos",
        "out",
        "coco",
        "corrupt",
        "calibration",
        "estimates",
    ):
        p.add_argument(
            "--" + key,
            type=lambda x: Path(x).resolve(),
            required=key in ("repo", "config", "checkpoint", "nuscenes", "infos"),
        )
    p.add_argument("--arch", choices=("mv2d", "bf"), required=True)
    p.add_argument("--condition", choices=CONDITIONS + list(SYNTH), default="clean")
    p.add_argument(
        "--spatial",
        choices=(
            "pickalign",
            "off",
            "key",
            "largest",
            "optimize",
            "refine",
            "kiss-key",
            "kiss-med",
            "bevcalib",
        ),
        default="pickalign",
    )
    p.add_argument(
        "--temporal", choices=("full", "off", "no-repeat", "no-cross", "threshold"), default="full"
    )
    p.add_argument("--fast", action="store_true", help="Use compiled GPU nearest-neighbor queries")
    p.add_argument("--raw-kiss", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--rho", type=float, default=1 / 3)
    p.add_argument("--calibration-pass", action="store_true")
    p.add_argument("--scenes", nargs="+")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--threads", type=int, default=9)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run three consecutive frames without writing predictions",
    )
    a = p.parse_args()
    if not a.smoke and not a.out:
        p.error("Set --out to a dedicated run directory")
    if not 0 <= a.rank < a.shards or a.threads < 1:
        p.error("Invalid rank, shards or threads")
    if a.condition != "clean" and not a.corrupt:
        p.error("Set --corrupt to the MultiCorrupt data directory")
    if a.calibration_pass:
        if a.condition != "clean":
            p.error("Calibration uses clean development scenes")
        a.spatial = a.temporal = "off"
    if a.spatial in ("refine", "optimize", "bevcalib") and a.arch != "mv2d":
        p.error("These comparisons use MV2DFusion")
    if a.spatial == "bevcalib":
        if not a.estimates:
            p.error("Supply --estimates from experiments.bevcalib")
        a.estimates = json.loads(a.estimates.read_text())
    a.sensor_root = (
        a.nuscenes
        if a.condition == "clean" or a.condition in SYNTH
        else a.corrupt.joinpath(*a.condition.rsplit("_", 1))
    )
    params = json.loads(a.calibration.read_text()) if a.calibration else {}
    a.tau_q = params.get("tau_q", TAU_Q)
    a.tau_g = params.get("tau_g", TAU_G)
    return a


def main():
    a = parse()
    import torch, cv2

    if not torch.cuda.is_available():
        raise RuntimeError("Detector inference requires CUDA")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(a.repo))
    os.chdir(a.repo)
    from .hosts import make_dataset, MV2D, BEV
    from .temporal import CONFIG

    base, scene_of, cfg = make_dataset(a)
    scenes = json.loads((CONFIG / "scenes.json").read_text())[
        "dev30" if a.calibration_pass else "val150"
    ]
    if a.scenes:
        if set(a.scenes) - set(scenes):
            raise ValueError("Scene outside the requested split")
        scenes = sorted(set(a.scenes))
    scenes = scenes[a.rank :: a.shards]
    if not scenes:
        raise ValueError("Empty shard")
    cal = load_calibration(a.arch, a.calibration)
    host = (MV2D if a.arch == "mv2d" else BEV)(cfg, a)
    with torch.no_grad(), ThreadPoolExecutor(max_workers=a.threads) as pool:
        for scene in scenes:
            seq = sorted(
                (x for x in base.data_infos if scene_of[x["token"]] == scene),
                key=lambda x: x["timestamp"],
            )
            if not seq:
                raise ValueError(scene)
            if a.smoke:
                seq = seq[:3]
            d = run_scene(a, host, base, seq, cal, pool)
            print(
                a.arch,
                a.condition,
                scene,
                len(seq),
                "frames",
                sum(map(len, d["results"].values())),
                "boxes",
                d["seconds"],
                flush=True,
            )
            if a.smoke:
                print(
                    "Late LiDAR and number of masked cameras",
                    [(x["lidar_k_hat"], sum(x["cam_k_hat"])) for x in d["decisions"].values()],
                )
                print("Candidate distances", [v.get("costs") for v in d["plans"].values()])
                print("Selected groups", [v.get("selected") for v in d["plans"].values()])
                return
            path = a.out / a.arch / a.condition / (scene + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(d, allow_nan=False))
            tmp.replace(path)


if __name__ == "__main__":
    main()
