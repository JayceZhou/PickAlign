"""Two-epoch MV2DFusion full-backbone augmentation comparison. Launch via torchrun."""

import argparse
import copy
import os
from pathlib import Path
import sys
import time
import importlib
import torch
import mmcv
from mmcv.runner import init_dist, get_dist_info, load_checkpoint

from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model


def official_cfg():
    importlib.import_module("projects.mmdet3d_plugin")
    importlib.import_module("projects.fsdv2")
    cfg = mmcv.Config.fromfile(str(CONFIG))
    cfg.model.pretrained = None
    cfg.model.pts_backbone["freeze"] = False
    cfg.data.train.ann_file = str(TRAIN_INFOS)
    cfg.data.train.data_root = str(DATA)
    return cfg


def augmented_cfg(cfg, enabled):
    importlib.import_module(".augmentation", __package__)
    data = copy.deepcopy(cfg.data.train)
    data.type = "MisalignedDataset"
    data.misalignment = enabled
    steps = data.pipeline
    idx = next(i for i, s in enumerate(steps) if s.type == "LoadPointsFromMultiSweeps")
    steps[idx].type = "MisalignedSweeps"
    steps.insert(idx, dict(type="MisalignedKeyTransform"))
    return data


def train(args):
    from .augmentation import EpochSampler
    from projects.mmdet3d_plugin.datasets import builder
    from projects.mmdet3d_plugin.core.apis.mmdet_train import custom_train_detector

    importlib.import_module(".training_compat", __package__)
    cfg = official_cfg()
    init_dist("pytorch", **cfg.dist_params)
    rank, n = get_dist_info()
    cfg.gpu_ids = range(n)
    cfg.seed = 3407
    set_random_seed(cfg.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = cfg.get("cudnn_benchmark", False)
    cfg.data.train = augmented_cfg(cfg, True)
    cfg.data.samples_per_gpu = args.batch
    iters = 28130 // (n * args.batch)
    cfg.num_gpus = n
    cfg.batch_size = args.batch
    cfg.num_iters_per_epoch = iters
    cfg.num_epochs = 2
    cfg.runner.max_iters = 2 * iters
    cfg.optimizer.lr = 4e-5
    cfg.checkpoint_config.interval = iters
    cfg.work_dir = str(args.out)
    cfg.load_from = None
    cfg.resume_from = None
    cfg.evaluation.interval = 2 * iters + 1
    cfg.custom_hooks = []
    EpochSampler.iterations_per_epoch = iters
    builder.InfiniteGroupEachSampleInBatchSampler = EpochSampler
    ds = build_dataset(cfg.data.train)
    assert len(ds) == 28130 and len({r["scene_token"] for r in ds.data_infos}) == 700
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(model, str(WEIGHT), map_location="cpu", strict=True)
    assert len(checkpoint["state_dict"]) == 1460
    del checkpoint
    # These are precisely the freezes executed by the official init_weights hooks.
    if model.pts_backbone.freeze:
        model.pts_backbone.requires_grad_(False)
    model.fusion_bbox_head.pseudo_reference_points.requires_grad_(False)
    model.CLASSES = tuple(cfg.class_names)
    config_text = cfg.pretty_text
    if rank == 0:
        Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_config.meta = dict(CLASSES=model.CLASSES, config=config_text)
    custom_train_detector(
        model,
        [ds],
        cfg,
        distributed=True,
        validate=False,
        timestamp=time.strftime("%Y%m%d_%H%M%S"),
        meta=dict(seed=cfg.seed, exp_name="misalignment_augmentation", config=config_text),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "config", "infos", "nuscenes", "checkpoint", "out"):
        p.add_argument("--" + k, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--local-rank", "--local_rank", type=int)
    p.add_argument("--batch", type=int, default=2)
    args = p.parse_args()
    CONFIG, DATA, TRAIN_INFOS, WEIGHT = args.config, args.nuscenes, args.infos, args.checkpoint
    sys.path.insert(0, str(args.repo))
    os.chdir(args.repo)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Supply an empty work directory")
    train(args)
