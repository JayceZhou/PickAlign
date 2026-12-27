"""Adapters for frozen detectors. Each host needs its own upstream checkout and environment."""

import json
from types import MethodType
from pathlib import Path
import cv2
import numpy as np
import torch
from .geometry import CAM_NAMES
from .loaders import corrected_dataset


def make_dataset(args):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    if args.arch == "mv2d":
        import importlib

        importlib.import_module("projects.mmdet3d_plugin")
        importlib.import_module("projects.fsdv2")
        cfg = Config.fromfile(str(args.config))
    else:
        from torchpack.utils.config import configs
        from mmdet3d.utils import recursive_eval

        configs.load(str(args.config), recursive=True)
        cfg = Config(recursive_eval(configs), filename=str(args.config))
        cfg.model.encoders.camera.backbone.init_cfg = None
        ds = cfg.data.test
        ds.pipeline = [
            s
            for s in ds.pipeline
            if s.type
            not in {
                "GTDepth",
                "LoadRadarPointsMultiSweeps",
                "ObjectPaste",
                "LoadBEVSegmentation",
                "LoadAnnotations3D",
            }
        ]
        for step in ds.pipeline:
            if step.type == "Collect3D":
                step["keys"] = [k for k in step["keys"] if k in {"img", "points"}]
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    ds = cfg.data.test
    ds.test_mode = True
    ds.filter_empty_gt = False
    # Many NuScenes infos contain ten history files. Select the exact nine used in registration.
    for step in ds.pipeline:
        if step.type == "LoadPointsFromMultiSweeps":
            step.test_mode = True
            step.sweeps_num = 9
    ds.ann_file = str(args.infos)
    ds.pop("samples_per_gpu", None)
    if args.arch == "mv2d":
        ds.data_root = str(args.nuscenes)
    else:
        ds.dataset_root = str(args.nuscenes)
    dataset = build_dataset(ds)
    if args.arch == "bf":
        dataset.get_ann_info = lambda _: {}
    samples = json.loads((args.nuscenes / "v1.0-trainval/sample.json").read_text())
    by_tok = {s["token"]: s for s in samples}
    scene_of = {}

    def remap(p):
        parts = Path(p).parts
        for k in ("samples", "sweeps"):
            if k in parts:
                return str(args.sensor_root.joinpath(*parts[parts.index(k) :]))
        raise ValueError(f"Unknown sensor path {p}")

    for info in dataset.data_infos:
        tok = info["token"]
        sample = by_tok[tok]
        sc = sample["scene_token"]
        scene_of[tok] = sc
        if tuple(info["cams"]) != CAM_NAMES:
            raise ValueError("Check the six-camera ordering in the infos")
        info["scene_token"] = sc
        info["prev"], info["next"] = sample["prev"], sample["next"]
        info["lidar_path"] = remap(info["lidar_path"])
        for row in [*info["cams"].values(), *info["sweeps"]]:
            row["data_path"] = remap(row["data_path"])
    for j, info in enumerate(
        sorted(dataset.data_infos, key=lambda i: (i["scene_token"], i["timestamp"]))
    ):
        if not info["prev"]:
            start = j
        info["frame_idx"] = j - start
    if len(scene_of) != 6019 or len(set(scene_of.values())) != 150:
        raise ValueError("Expected the full nuScenes validation infos")
    return dataset, scene_of, cfg


def build_model(checkpoint, cfg):
    from mmdet.apis import set_random_seed
    from mmdet3d.models import build_model as _build
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmcv.parallel import MMDataParallel

    set_random_seed(0)
    torch.cuda.set_device(0)
    model = _build(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    ckpt = load_checkpoint(model, str(checkpoint), map_location="cpu", strict=True)
    assert tuple(ckpt.get("meta", {}).get("CLASSES", cfg.class_names)) == tuple(cfg.class_names)
    model.CLASSES = tuple(cfg.class_names)
    print("checkpoint keys", len(ckpt["state_dict"]), flush=True)
    del ckpt
    model = model.eval().cuda()
    return MMDataParallel(model, device_ids=[0])


def install(det):
    # FSD sparse voxelization needs a nonempty input. Empty frames have no
    # pillars or point queries. Image and temporal streams still run normally.
    backbone = det.pts_backbone
    original = backbone.simple_test

    def backbone_test(points, *args, **kwargs):
        if len(points[0]):
            return original(points, *args, **kwargs)
        assert len(points) == 1
        return dict(
            voxel_feats=points[0].new_empty(0, 128),
            voxel_coors=None,
            voxel_xyz=None,
            query_feats=None,
            query_xyz=None,
            query_pred=None,
            query_cat=None,
        )

    backbone.simple_test = backbone_test
    generator = det.pts_query_generator
    generate = generator.forward

    def forward(feats, indices, *args, **kwargs):
        if indices is not None:
            return generate(feats, indices, *args, **kwargs)
        return tuple(feats.new_empty(1, 0, k) for k in (128, 2, 128, 3))

    generator.forward = forward
    # Attention with no keys contributes zero to the residual.
    n = 0
    for module in det.fusion_bbox_head.transformer.modules():
        if type(module).__name__ == "MixedCrossAttention":
            n += 1
            layer = module.attn

            def attend(query, key, value, *args, _fn=layer.forward, **kwargs):
                if key.size(1) == 0:
                    assert value.size(1) == 0
                    return query
                return _fn(query, key, value, *args, **kwargs)

            layer.forward = attend
    assert n > 0


class MV2D:
    def __init__(self, cfg, args):
        self.net = build_model(args.checkpoint, cfg)
        det = self.net.module
        install(det)
        det.pts_query_generator.register_forward_pre_hook(self.lidar)
        det.img_query_generator.register_forward_hook(self.image)
        det.fusion_bbox_head.register_forward_pre_hook(self.capture, with_kwargs=True)
        for layer in det.fusion_bbox_head.transformer.decoder.layers:
            for mod in layer.attentions:
                if hasattr(mod, "_get_weights_img") and hasattr(mod, "output_proj_img"):
                    mod._get_weights_img = MethodType(self.weight_hook(mod._get_weights_img), mod)
                    mod.output_proj_img.register_forward_hook(self.image_output)

    def reset(self):
        self.net.module.prev_scene_token = None

    def lidar(self, mod, args):
        if args[5] is None:
            self.pred = np.empty((0, 7))
            self.labels = np.empty(0, int)
        else:
            self.pred = args[5][0].float().cpu().numpy()
            self.labels = args[6][0].cpu().numpy()

    def image(self, mod, args, out):
        self.props = args[1]

    def capture(self, mod, args, data):
        centers = data["pts_query_center"][0].float().cpu().numpy()
        matrix = data["lidar2img"][0].float().cpu().numpy()
        roi = [p.float().cpu().numpy() for p in self.props]
        self.side = (centers, self.pred, self.labels, None, matrix, None, roi)
        if any(self.disabled):
            counts = [len(r) for r in roi]
            q = data["dyn_query"][0]
            remove = torch.as_tensor(
                self.disabled, device=q.device, dtype=torch.bool
            ).repeat_interleave(torch.as_tensor(counts, device=q.device), output_size=len(q))
            data["dyn_query"] = [q[~remove]]
            data["dyn_feats"] = {
                **data["dyn_feats"],
                "query_feats": (data["dyn_feats"]["query_feats"][0][~remove],),
            }
        return args, data

    def forward(self, row, blocked, info, need_side):
        from mmcv.parallel import collate

        self.disabled = tuple(blocked)
        batch = collate([row], samples_per_gpu=1)
        result = self.net(return_loss=False, rescale=True, **batch)[0]["pts_bbox"]
        return arrays(result), self.side if need_side else None

    def weight_hook(self, original):
        def weights(module, content, anchor, projection, *args, **kwargs):
            if not self.disabled or not any(self.disabled):
                return original(content, anchor, projection, *args, **kwargs)
            B, Q = content.shape[:2]
            V, G = module.num_cams, module.num_groups
            assert B == 1 and V == len(self.disabled)
            pose = module.cam_embed(projection[..., :3, :].flatten(-2))
            logits = module.weights_fc_img((content + anchor).unsqueeze(2) + pose.unsqueeze(1))
            logits = logits.reshape(B, Q, V, -1, G)
            blocked = torch.as_tensor(self.disabled, device=logits.device, dtype=torch.bool)
            if all(self.disabled):
                weights = torch.zeros_like(logits)
            else:
                weights = logits.masked_fill(blocked[None, None, :, None, None], float("-inf"))
                weights = weights.flatten(2, 3).softmax(dim=2).reshape_as(logits)
            return weights.permute(0, 2, 1, 4, 3).contiguous().flatten(0, 1)

        return weights

    def image_output(self, mod, args, out):
        # A learned projection bias otherwise survives zero image weights.
        return torch.zeros_like(out) if self.disabled and all(self.disabled) else out


def arrays(result):
    return (
        result["boxes_3d"].tensor.float().cpu().numpy(),
        result["scores_3d"].float().cpu().numpy(),
        result["labels_3d"].cpu().numpy(),
    )


class BEV:
    def __init__(self, cfg, args):
        from mmcv.runner import wrap_fp16_model
        from mmdet3d.models import build_model
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

        net = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        state = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)[
            "state_dict"
        ]
        net.load_state_dict(
            {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}, strict=True
        )
        wrap_fp16_model(net)
        self.net = net.requires_grad_(False).eval().cuda()
        self.net.encoders["camera"]["vtransform"].register_forward_pre_hook(self.mask)
        self.coco = None
        if args.coco:
            model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
            model.load_state_dict(torch.load(str(args.coco), map_location="cpu", weights_only=True))
            self.coco = model.eval().cuda()
        self.reset()

    def reset(self):
        self.cache = {}

    def mask(self, mod, args):
        if not any(self.blocked):
            return
        x = args[0]
        blocked = torch.as_tensor(self.blocked, device=x.device, dtype=torch.bool).view(
            1, 6, 1, 1, 1
        )
        return (x.masked_fill(blocked, 0.0), *args[1:])

    def image_boxes(self, info):
        t = info["token"]
        if t not in self.cache:
            if self.coco is None:
                raise ValueError("Supply --coco for BEVFusion selection and lag estimation")
            mapping = {1: 8, 2: 7, 3: 0, 4: 6, 6: 3, 8: 1}
            images = []
            for name in CAM_NAMES:
                bgr = cv2.imread(info["cams"][name]["data_path"])
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                images.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).cuda())
            rois = []
            for out in self.coco(images):
                scores = out["scores"].cpu().numpy()
                labs = out["labels"].cpu().numpy()
                boxes = out["boxes"].cpu().numpy()
                keep = (scores > 0.3) & np.isin(labs, list(mapping))
                rois.append(
                    np.column_stack(
                        (boxes[keep], scores[keep], [mapping[k] for k in labs[keep]])
                    ).astype(np.float32)
                )
            self.cache[t] = rois
        return self.cache[t]

    def forward(self, row, blocked, info, need_side):
        self.blocked = blocked
        fields = (
            "camera2ego",
            "lidar2ego",
            "lidar2camera",
            "lidar2image",
            "camera_intrinsics",
            "camera2lidar",
            "img_aug_matrix",
            "lidar_aug_matrix",
        )
        data = {k: row[k].data.unsqueeze(0).cuda() for k in fields}
        data.update(
            img=row["img"].data.unsqueeze(0).cuda().half(),
            metas=[row["metas"].data],
            points=[row["points"].data.cuda().half()],
        )
        result = self.net(**data, depths=None)[0]
        return arrays(result), self.image_boxes(info) if need_side else None


def infer(host, base, seq, mats, dec=None, need_side=True, reset=True, refine=None):
    if reset:
        host.reset()
    ds = corrected_dataset(base, seq, mats, dec)
    if refine:
        from .loaders import PreFilterKeyAlign

        steps = ds.pipeline.transforms
        pos = next(i for i, s in enumerate(steps) if hasattr(s, "sweeps_num"))
        steps.insert(pos + 1, PreFilterKeyAlign(refine))
    pred, side = {}, {}
    for i, r in enumerate(seq):
        t = r["token"]
        blocked = dec[t]["cam_k_hat"] if dec else (False,) * 6
        pred[t], side[t] = host.forward(ds[i], blocked, r, need_side)
    return pred, side
