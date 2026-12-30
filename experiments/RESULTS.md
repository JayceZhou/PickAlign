# Reading the experiments

The table numbers follow [PickAlign on arXiv](https://arxiv.org/abs/2612.46834). All scores below use the 150 nuScenes validation scenes (6,019 frames), including the 30 development scenes used for camera–LiDAR distance calibration and the singleton rule. The 120-scene split excludes those scenes.

## 1. When can a group be identified?

Selection accuracy uses multi-group frames with known perturbations for every scan. If all hypotheses lack matches, the frame counts as a miss. At 0.25 m, few frames cross the grouping threshold. The 493 eligible frames are a selected subset of the 6,019 frames.

| Condition | Eligible frames | MV2DFusion | BEVFusion |
| --- | ---: | ---: | ---: |
| Spatial 1 | 5,173 | 96.2% | 93.7% |
| Spatial 2 | 5,837 | 95.9% | 93.0% |
| Spatial 3 | 5,791 | 96.1% | 92.9% |
| 1 m | 5,837 | 94.6% | 91.1% |
| 0.5 m | 5,798 | 91.1% | 85.3% |
| 0.25 m | 493 | 52.3% | 49.1% |

## 2. Detector integration

| Integration step | [MV2DFusion](../pickalign/hosts.py#L166) | [BEVFusion](../pickalign/hosts.py#L253) |
| --- | --- | --- |
| 3D boxes for reference selection | LiDAR branch proposals | Final detections from the full network |
| 2D boxes | Built-in detector | COCO-pretrained Faster R-CNN with MobileNetV3-Large |
| Spatial matching | Same class | Same class |
| Temporal matching | Any class | Same class |
| Handling a late camera | Remove its image queries and mask attention to that view | Zero that view’s image features |

BEVFusion matches boxes across the six classes shared by COCO and nuScenes (pedestrian, bicycle, car, motorcycle, bus and truck).

## 3. Robustness across corruptions

For each corruption, divide NDS at each severity by clean NDS for that method, then average the three ratios. Other 8 averages the remaining eight corruption types. mRA averages all ten. The table includes experiments conducted by the authors.

| Detector | Clean NDS | Spatial | Temporal | Other 8 | mRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| MV2DFusion | 0.748 | 0.837 | 0.800 | 0.894 | 0.879 |
| MV2DFusion + PickAlign | 0.748 | 0.991 | 0.893 | 0.895 | 0.904 |
| BEVFusion | 0.713 | 0.718 | 0.775 | 0.856 | 0.834 |
| BEVFusion + PickAlign | 0.713 | 0.981 | 0.874 | 0.855 | 0.870 |
| MV2DFusion (augmented) | 0.745 | 0.901 | 0.828 | 0.893 | 0.888 |
| MV2DFusion (augmented) + PickAlign | 0.745 | 0.996 | 0.902 | 0.894 | 0.905 |

## 4. Choosing a reference

The largest group can contain the misplaced keyframe. Compare the largest-group and PickAlign rows as severity increases. The detector is MV2DFusion. mAP is reported in percent.

| Method | Clean | Severity 1 | Severity 2 | Severity 3 | RA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 73.0 | 64.9 | 56.1 | 48.7 | 0.837 |
| Augmented | 72.4 | 67.6 | 62.1 | 57.3 | 0.901 |
| KISS-ICP keyframe | 72.9 | 65.2 | 58.6 | 52.2 | 0.879 |
| KISS-ICP majority | 72.9 | 72.0 | 65.5 | 48.8 | 0.908 |
| Box optimization | 73.0 | 60.1 | 55.3 | 51.8 | 0.851 |
| ICP + BEVCalib | 73.0 | 65.3 | 57.6 | 51.2 | 0.875 |
| Largest group | 73.0 | 71.9 | 64.4 | 46.4 | 0.896 |
| PickAlign | 73.0 | 72.0 | 71.7 | 71.4 | 0.991 |

## 5. Changing the size of the perturbation

The first four columns use the same affected scans. The last two split the 2 m condition by whether the keyframe was perturbed, omitting six unknown frames. The detector is MV2DFusion. mAP is reported in percent.

| Method | 0.25 m | 0.5 m | 1 m | 2 m | Key correct | Key wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 70.9 | 66.1 | 58.7 | 56.1 | 62.1 | 48.7 |
| KISS-ICP keyframe | 71.0 | 66.3 | 59.8 | 58.6 | 70.9 | 43.9 |
| KISS-ICP majority | 70.9 | 68.7 | 65.3 | 65.5 | 67.4 | 63.1 |
| PickAlign | 71.0 | 71.3 | 71.3 | 71.7 | 71.8 | 71.7 |

## 6. Distinguishing a repeat from a persistent delay

An image can change even while the camera remains one frame late. Compare the single-frame rule with the joint filter, then remove each observation in turn. The detector is MV2DFusion. mAP is reported in percent.

| Method | Clean | Severity 1 | Severity 2 | Severity 3 | RA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 73.0 | 63.1 | 48.7 | 35.5 | 0.800 |
| Augmented | 72.4 | 65.3 | 52.2 | 37.1 | 0.828 |
| Single-frame | 72.9 | 65.0 | 53.8 | 39.2 | 0.834 |
| No cross-modal | 73.0 | 65.8 | 56.6 | 46.7 | 0.863 |
| No image repetition | 73.0 | 66.6 | 59.0 | 50.8 | 0.883 |
| PickAlign | 73.0 | 67.2 | 60.3 | 52.8 | 0.893 |

## 7. Runtime

The original measurements used an NVIDIA H20 and nine CPU threads, with three runs of 200 frames. The detector column gives the median. Added time includes the external 2D detector for BEVFusion and excludes image loading. The reference adapters in this directory prioritize readability and may perform extra detector passes.

| Detector | Condition | Detector (ms) | Added median (ms) | Added p90 (ms) |
| --- | ---: | ---: | ---: | ---: |
| MV2DFusion | Clean | 239 | 60 | 68 |
| MV2DFusion | Spatial 3 | 241 | 455 | 551 |
| MV2DFusion | Temporal 3 | 242 | 305 | 796 |
| BEVFusion | Clean | 154 | 80 | 86 |
| BEVFusion | Spatial 3 | 153 | 602 | 692 |
| BEVFusion | Temporal 3 | 156 | 240 | 835 |

## Where the numbers come from

[Back to the method](../README.md) · [中文导读](../GUIDE.zh-CN.md)

| Question | Implementation |
| --- | --- |
| How are the clean-data thresholds and likelihoods obtained? | [Calibration](calibrate.py), [scene identifiers](../configs/scenes.json) and [density coefficients](../configs/densities.json) |
| How is a correct selection identified for Table 1? | [Offline pose and grouping diagnostics](diagnostics.py) |
| How are the detector scores and robustness ratios calculated? | [nuScenes metrics, RA and paired bootstrap](evaluate.py) |
| How do the references and perturbations in Tables 4–5 change? | [KISS-ICP, direct box optimization and synthetic shifts](controls.py), [BEVCalib adapter](bevcalib.py) and [reference choice](../pickalign/run.py#L33) |
| Where does the augmented detector come from? | [Misalignment augmentation](augmentation.py) and [two-epoch fine-tuning](train.py) for the comparison model only |
| Which observations does Table 6 remove? | [Filter variants](../pickalign/temporal.py#L206) |

**Calibration.** The 30 training scenes determine the overlap, registration gain and repeat thresholds and the LiDAR residual distributions. The 30 development scenes supply per-detector box distance distributions and were used to choose the singleton rule. The compact density tables approximate Gaussian kernel density estimates with piecewise Chebyshev polynomials. The [offline temporal diagnostics](oracle.py) use labels for analysis only. The selection and filtering functions never receive the true perturbations as evidence.

**Verification scope.** Re-scoring saved spatial severity 3 predictions on 6,019 frames gave 71.4% mAP for MV2DFusion and 64.7% for BEVFusion. Short detector checks covered three frames each for spatial and temporal misalignment. In the temporal check, BEVFusion candidate distances differed from the original values by less than 0.31 px, with unchanged group choices and lag decisions. These checks cover a subset of the experiments. The tables report the original runs.
