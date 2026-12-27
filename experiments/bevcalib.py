"""Run in the upstream BEVCalib environment on clean images and the corrupted keyframes."""

import argparse, json, time, pickle
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from core.bev_calib import BEVCalib
from core.ckpt_utils import load_checkpoint
from nuscenes_dataset import NuscenesDataset
from inference_nuscenes import crop_and_resize

I = np.eye(4)


def model_init():
    model = BEVCalib(deformable=False, bev_encoder=True).cuda().eval()
    assert WEIGHT.exists()
    with safe_open(str(WEIGHT), framework="pt", device="cpu") as f:
        keys = set(f.keys())
    from transformers import SwinModel

    swin_prefix = [n for n, m in model.named_modules() if isinstance(m, SwinModel)]
    assert len(swin_prefix) == 1
    backbone = {k for k in model.state_dict() if k.startswith(swin_prefix[0] + ".")}
    missing = sorted(backbone - keys)
    assert backbone
    if missing:
        raise RuntimeError(f"BEVCalib checkpoint missing Swin keys: {missing}")
    load_checkpoint(model, str(WEIGHT), device="cuda")
    return model, dict(
        backbone_keys=len(backbone), missing_backbone=missing, checkpoint_keys=len(keys)
    )


def inputs(dataset, index, row):
    image, pc, Tc, K = dataset[index]
    xyz = np.fromfile(row["paths"][0], np.float32).reshape(-1, 5)[:, :3]
    P = row["P"][0]
    if not np.array_equal(P, I):
        xyz = xyz @ P[:3, :3].astype(np.float32).T + P[:3, 3].astype(np.float32)
    xyz = xyz[(np.abs(xyz[:, 0]) > 3) | (np.abs(xyz[:, 1]) > 3)]
    resized, K = crop_and_resize(image, (704, 256), K)
    img = torch.from_numpy(resized.copy()).permute(2, 0, 1)[None].float().cuda()
    xyz = torch.from_numpy(np.ascontiguousarray(xyz))[None].float().cuda()
    T = Tc[None].float().cuda()
    kin = torch.from_numpy(K)[None].float().cuda()
    post = torch.eye(4, device="cuda")[None]
    mask = [np.ones(xyz.shape[1])]
    return img, xyz, T, post, kin, mask, pc


def forward(model, values, gt=None):
    img, xyz, T, post, kin, mask, pc = values
    torch.cuda.synchronize()
    start = time.perf_counter()
    pred, _, _ = model(
        img, xyz, T if gt is None else gt, T, post, kin, masks=mask, out_init_loss=False
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    Q = np.linalg.inv(T[0].cpu().numpy().astype(float)) @ pred[0].cpu().numpy().astype(float)
    return pred, Q, ms


@torch.no_grad()
def run(a):
    dataset = NuscenesDataset(str(a.nuscenes))
    by_token = {
        dataset.nusc.get("sample_data", t)["sample_token"]: i
        for i, t in enumerate(dataset.sample_data_tokens)
    }
    model, _ = model_init()
    with a.infos.open("rb") as f:
        infos = pickle.load(f)["infos"]
    result = {}
    for r in infos:
        t = r["token"]
        parts = Path(r["lidar_path"]).parts
        path = a.sensor_root.joinpath(*parts[parts.index("samples") :])
        values = inputs(dataset, by_token[t], dict(paths=[path], P=[I]))
        _, Q, _ = forward(model, values)
        result[t] = Q.tolist()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("nuscenes", "infos", "sensor-root", "checkpoint", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    WEIGHT = args.checkpoint
    run(args)
