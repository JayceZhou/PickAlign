"""Official nuScenes detection scores and paired 200-draw scene bootstrap."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt, add_center_dist, filter_eval_boxes
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import NuScenesEval
from pickalign.geometry import CLASSES
from pickalign.temporal import CONFIG
from pickalign.run import FAMILIES
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.utils import (
    center_distance,
    scale_iou,
    yaw_diff,
    velocity_l2,
    attr_acc,
    cummean,
)
from nuscenes.eval.detection.data_classes import DetectionMetricData, DetectionMetrics, TP_METRICS
from nuscenes.eval.detection.algo import calc_ap, calc_tp

CFG = config_factory("detection_cvpr_2019")
DEFAULT_ATTRIBUTE = {
    "car": "vehicle.parked",
    "pedestrian": "pedestrian.moving",
    "trailer": "vehicle.parked",
    "truck": "vehicle.parked",
    "bus": "vehicle.moving",
    "motorcycle": "cycle.without_rider",
    "construction_vehicle": "vehicle.parked",
    "bicycle": "cycle.without_rider",
    "barrier": "",
    "traffic_cone": "",
}

MOVING_VEHICLES = frozenset(("car", "construction_vehicle", "bus", "truck", "trailer"))
CYCLES = frozenset(("bicycle", "motorcycle"))


def default_attribute(name, vx, vy):
    """Exact mmdet3d NuScenesDataset._format_bbox attribute assignment rule."""
    if math.hypot(float(vx), float(vy)) > 0.2:
        if name in MOVING_VEHICLES:
            return "vehicle.moving"
        if name in CYCLES:
            return "cycle.with_rider"
        return DEFAULT_ATTRIBUTE[name]
    if name == "pedestrian":
        return "pedestrian.standing"
    if name == "bus":
        return "vehicle.stopped"
    return DEFAULT_ATTRIBUTE[name]


def evaluate_full(pred, truth):
    """Official NuScenesEval returning mAP, NDS, and all 5 TP errors including mAAE."""

    ev = NuScenesEval.__new__(NuScenesEval)
    ev.pred_boxes = pred
    ev.gt_boxes = truth
    ev.cfg = CFG
    ev.verbose = False
    ev.sample_tokens = truth.sample_tokens
    met = ev.evaluate()[0]
    classes = {k: [float(met.get_label_ap(k, d)) for d in CFG.dist_ths] for k in CLASSES}
    ap = np.mean(list(classes.values()), axis=0)
    assert np.isclose(ap.mean(), met.mean_ap)
    return dict(
        mAP=float(met.mean_ap),
        NDS=float(met.nd_score),
        mATE=float(met.tp_errors["trans_err"]),
        mASE=float(met.tp_errors["scale_err"]),
        mAOE=float(met.tp_errors["orient_err"]),
        mAVE=float(met.tp_errors["vel_err"]),
        mAAE=float(met.tp_errors["attr_err"]),
        ap=ap.tolist(),
        classes=classes,
        frames=len(truth.sample_tokens),
        gt=len(truth.all),
    )


def match_scene(pred, truth, cls, th, errors):
    rows = []
    n = 0
    for t in pred.sample_tokens:
        gt = [b for b in truth[t] if b.detection_name == cls]
        preds = [b for b in pred[t] if b.detection_name == cls]
        n += len(gt)
        if not preds:
            continue
        score = np.array([b.detection_score for b in preds])
        rows0 = np.zeros((len(preds), 7 if errors else 2))
        rows0[:, 0] = score
        if gt:
            d = np.linalg.norm(
                np.asarray([b.translation[:2] for b in preds])[:, None, :]
                - np.asarray([b.translation[:2] for b in gt])[None, :, :],
                axis=-1,
            )
            for i in np.argsort(score, kind="stable")[::-1]:
                j = np.argmin(d[i])
                distance = d[i, j]
                if distance >= th:
                    continue
                d[:, j] = np.inf
                rows0[i, 1] = 1
                if errors:
                    p, g = preds[i], gt[j]
                    rows0[i, 2:] = [
                        center_distance(g, p),
                        1 - scale_iou(g, p),
                        yaw_diff(g, p, period=np.pi if cls == "barrier" else 2 * np.pi),
                        velocity_l2(g, p),
                        1 - attr_acc(g, p),
                    ]
        rows.append(rows0)
    return np.concatenate(rows) if rows else np.empty((0, 7 if errors else 2)), n


def metric_data(arr, npos, errors, order=None):
    conf = arr[:, 0]
    tp = arr[:, 1]
    order = np.argsort(conf, kind="stable")[::-1] if order is None else order
    tp = tp[order]
    conf = conf[order]
    if not npos or not tp.any():
        return DetectionMetricData.no_predictions()
    ctp = np.cumsum(tp)
    rec = ctp / npos
    precision = ctp / np.arange(1, len(tp) + 1)
    rr = np.linspace(0, 1, 101)
    pr = np.interp(rr, rec, precision, right=0)
    cc = np.interp(rr, rec, conf, right=0)
    extra = []
    if errors:
        d = arr[order][tp > 0, 2:]
        conf_tp = conf[tp > 0]
        for j in range(5):
            extra.append(np.interp(cc[::-1], conf_tp[::-1], cummean(d[:, j])[::-1])[::-1])
    else:
        extra = [np.ones(101)] * 5
    return DetectionMetricData(
        recall=rr,
        precision=pr,
        confidence=cc,
        trans_err=extra[0],
        scale_err=extra[1],
        orient_err=extra[2],
        vel_err=extra[3],
        attr_err=extra[4],
    )


def score_prepared(prepared, draw):
    cfg = CFG
    met = DetectionMetrics(cfg)
    for cls in cfg.class_names:
        order = None
        for th in cfg.dist_ths:
            arr, n = prepared[cls, th]
            merged = np.concatenate([arr[i] for i in draw])
            if order is None:
                order = np.argsort(merged[:, 0], kind="stable")[::-1]
            md = metric_data(merged, int(n[draw].sum()), th == cfg.dist_th_tp, order)
            met.add_label_ap(cls, th, calc_ap(md, cfg.min_recall, cfg.min_precision))
            if th == cfg.dist_th_tp:
                for m in TP_METRICS:
                    value = (
                        np.nan
                        if (cls == "traffic_cone" and m in ("attr_err", "vel_err", "orient_err"))
                        or (cls == "barrier" and m in ("attr_err", "vel_err"))
                        else calc_tp(md, cfg.min_recall, m)
                    )
                    met.add_label_tp(cls, m, value)
    return np.array([met.mean_ap, met.nd_score])


def resistance(nds):
    if nds.get("clean", 0) <= 0:
        raise ValueError("Need positive clean NDS")
    ra = {}
    for name in FAMILIES:
        keys = [f"{name}_{i}" for i in (1, 2, 3)]
        if all(k in nds for k in keys):
            ra[name] = float(np.mean([nds[k] for k in keys]) / nds["clean"])
    if len(ra) == 10:
        ra["mRA"] = float(np.mean(list(ra.values())))
        ra["other8"] = float(np.mean([ra[k] for k in FAMILIES[2:]]))
    return ra


def subset(boxes, tokens):
    out = EvalBoxes()
    for token in tokens:
        out.add_boxes(token, boxes[token])
    return out


def predictions(root, scenes, nusc, expected):
    result = EvalBoxes()
    for scene in scenes:
        data = json.loads((root / (scene + ".json")).read_text())["results"]
        if set(data) != expected[scene]:
            raise ValueError("Missing or duplicated frames in " + scene)
        for t, items in data.items():
            for b in items:
                b["attribute_name"] = default_attribute(b["detection_name"], *b["velocity"])
            result.add_boxes(t, [DetectionBox(**b) for b in items])
    return filter_eval_boxes(nusc, add_center_dist(nusc, result), CFG.class_range)


def bootstrap(pred, truth, parts, draws):
    groups = [(subset(pred, t), subset(truth, t)) for t in parts]
    prep = {}
    for cls in CFG.class_names:
        for th in CFG.dist_ths:
            vals = [match_scene(p, g, cls, th, th == CFG.dist_th_tp) for p, g in groups]
            prep[cls, th] = ([r for r, n in vals], np.array([n for r, n in vals]))
    return np.array([score_prepared(prep, d) for d in draws])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuscenes", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="The detector folder in a run")
    p.add_argument("--reference", type=Path, help="Paired bootstrap against this detector folder")
    p.add_argument(
        "--clean-run",
        type=Path,
        help="Clean denominator for controls that run only on degraded data",
    )
    p.add_argument(
        "--key-split", type=Path, help="Spatial severity-2 diagnostics JSON for the Table 4 subsets"
    )
    p.add_argument("--split", choices=["val150", "val120", "dev30"], default="val150")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    splits = json.loads((CONFIG / "scenes.json").read_text())
    scenes = (
        sorted(set(splits["val150"]) - set(splits["dev30"]))
        if args.split == "val120"
        else splits[args.split]
    )
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.nuscenes), verbose=False)
    truth = load_gt(nusc, "val", DetectionBox, verbose=False)
    truth = filter_eval_boxes(nusc, add_center_dist(nusc, truth), CFG.class_range)
    tokens = {s: set() for s in scenes}
    for t in truth.sample_tokens:
        s = nusc.get("sample", t)["scene_token"]
        if s in tokens:
            tokens[s].add(t)
    draws = np.random.default_rng(0).integers(0, len(scenes), (200, len(scenes)))
    tokens_all = set.union(*tokens.values())
    metrics = {}
    bs = {}
    for c in dict.fromkeys(["clean", *args.conditions]):
        root = args.clean_run if c == "clean" and args.clean_run else args.run
        pred = predictions(root / c, scenes, nusc, tokens)
        gt = subset(truth, pred.sample_tokens)
        report = evaluate_full(pred, gt)
        if args.key_split and c == "spatialmisalignment_2":
            labels = json.loads(args.key_split.read_text())["rows"]
            for key, value in [("key_clean", False), ("key_perturbed", True)]:
                keep = [
                    row["token"]
                    for row in labels
                    if row.get("key_perturbed") == value and row["token"] in tokens_all
                ]
                if not keep:
                    raise ValueError("No matching keyframe labels")
                report[key] = evaluate_full(subset(pred, keep), subset(gt, keep))
        if args.reference:
            ref = predictions(args.reference / c, scenes, nusc, tokens)
            parts = [[t for t in pred.sample_tokens if t in tokens[s]] for s in scenes]
            estimates = []
            for boxes in (pred, ref):
                vals = bootstrap(boxes, gt, parts, np.vstack([np.arange(len(scenes)), draws]))
                estimates.append(vals)
            bs[c] = np.stack(estimates, axis=1)
            delta = estimates[0] - estimates[1]
            np.testing.assert_allclose(
                estimates[0][0], [report["mAP"], report["NDS"]], atol=1e-10, rtol=0
            )
            report["delta_mAP_NDS"] = delta[0].tolist()
            report["ci95"] = np.percentile(delta[1:], [2.5, 97.5], axis=0).tolist()
        metrics[c] = report
        print(c, report["mAP"], report["NDS"], flush=True)
    ra = resistance({k: v["NDS"] for k, v in metrics.items()})
    intervals = {}
    for f in FAMILIES:
        if args.reference and f in ra:
            ratio = (
                np.mean([bs[f"{f}_{j}"][:, :, 1] for j in (1, 2, 3)], axis=0) / bs["clean"][:, :, 1]
            )
            diff = ratio[:, 0] - ratio[:, 1]
            intervals[f] = [float(diff[0]), *np.percentile(diff[1:], [2.5, 97.5]).tolist()]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(
            dict(split=args.split, metrics=metrics, ra=ra, delta_ra_ci95=intervals), indent=2
        )
    )
    print(ra)


if __name__ == "__main__":
    main()
