# PickAlign

*Select, Don’t Estimate: Cross-Modal Evidence for Correcting Misaligned LiDAR–Camera Fusion*

[arXiv:2612.46834](https://arxiv.org/abs/2612.46834) · [中文导读](GUIDE.zh-CN.md) · [Worked examples](examples/walkthrough.py) · [Tables 1–7](experiments/RESULTS.md) · [Citation](#citation)

**Five LiDAR scans agree on the shape of a street. Three put it two meters to the right of the other two. Which group should move?**

Registration tells us how far apart the groups are. Even perfect registration cannot tell us which group is in the right place. PickAlign tries each group as the reference, projects the resulting 3D detections into the images, and asks which choice best agrees with the 2D detections. The detector stays frozen.

## Start with five scans

In the [spatial example](examples/walkthrough.py#L15), scan 0 is the keyframe. For clarity, all nominal transforms are identities and the only motion is along the x-axis. The pixel distances below are illustrative.

| Scans held fixed | Correction for scans 0, 1, 2 | Correction for scans 3, 4 | Median image distance |
| --- | ---: | ---: | ---: |
| 0, 1, 2 | 0 m | +2 m | 84 px |
| **3, 4** | **−2 m** | **0 m** | **12 px** |

The smaller group wins. The **sign and magnitude** of the correction come from registration. The **choice** comes from the images. Changing 12 px to 20 px leaves the correction unchanged. If neither candidate has any matches, PickAlign leaves every scan in place.

The [temporal example](examples/walkthrough.py#L39) asks a different question. If LiDAR and one camera both repeat a frame, their detections can still agree with each other. A joint filter combines within-sensor changes with relative timing evidence to decide which streams are late.

## Read alongside the paper

| Paper | Question | Where to look |
| --- | --- | --- |
| §4.1, Eqs. (1–2) | When is registration trustworthy? | [Held-out overlap gain and ICP](pickalign/spatial.py#L171) and [grouping](pickalign/spatial.py#L25) |
| Eq. (3) | How does a reference group define a correction in each scan’s coordinates? | [`corrections_for_anchor`](pickalign/spatial.py#L81) |
| Eq. (4) | How do six images vote on one candidate? | [Matching](pickalign/geometry.py#L186), [pooled median](pickalign/geometry.py#L229) and [singleton rule](pickalign/spatial.py#L108) |
| §4.2, Eq. (5) | How do consecutive point clouds constrain delay? | [Four transition residuals](pickalign/temporal.py#L150) and [LiDAR likelihood](pickalign/temporal.py#L79) |
| Eq. (6) | What if both sensors are late? | [Three relative lags](pickalign/geometry.py#L279) and [likelihood ratios](pickalign/temporal.py#L193) |
| Eq. (7) | How are 128 joint states updated? | [Tensor contraction](pickalign/temporal.py#L121) and [causal filter](pickalign/temporal.py#L206) |
| §4.3 | How do corrections reach the detector? | [Scene processing](pickalign/run.py#L105), [point loading](pickalign/loaders.py#L87) and [camera masking](pickalign/hosts.py) |

### Reading the evidence

Start with [Table 4](experiments/RESULTS.md#4-choosing-a-reference). On MV2DFusion at spatial severity 3, choosing the largest group gives 46.4% mAP, compared with 71.4% for image-based selection. Then look at [Table 1](experiments/RESULTS.md#1-when-can-a-group-be-identified). At 0.25 m, only 493 of 6,019 frames qualify for the selection metric. Small shifts can fall below the grouping threshold, so selection accuracy and end-to-end mAP answer different questions.

For the temporal case, compare the single-frame rule with the joint filter in [Table 6](experiments/RESULTS.md#6-distinguishing-a-repeat-from-a-persistent-delay). A repeated image can reveal the **start** of a delay. Once the stream stays one frame behind, successive images may differ again.

## Scope

The [examples](examples/walkthrough.py) use synthetic observations and call the same selection and filtering functions as the detector adapters. They can be read directly or tried with `python -m examples.walkthrough` from this directory using NumPy, SciPy and pyquaternion. The [tests](tests/test_pickalign.py) show the expected behavior at decision boundaries.

[Table 2](experiments/RESULTS.md#2-detector-integration) compares how PickAlign integrates with [MV2DFusion](https://github.com/wangzt-halo/MV2DFusion) and [BEVFusion](https://github.com/mit-han-lab/bevfusion). Full experiments rely on those projects, their configurations and weights, [nuScenes](https://www.nuscenes.org/nuscenes) and [MultiCorrupt](https://github.com/ika-rwth-aachen/MultiCorrupt). These external assets are omitted. [Experiment notes](experiments/RESULTS.md) explain the comparisons, data splits and timing scope.

## Citation

```bibtex
@article{zhou2026pickalign,
  title={Select, Don't Estimate: Cross-Modal Evidence
         for Correcting Misaligned LiDAR-Camera Fusion},
  author={Zhou, Shencheng and Zou, Zhuoqun and Qian, Quan},
  journal={arXiv preprint arXiv:2612.46834},
  year={2026}
}
```
