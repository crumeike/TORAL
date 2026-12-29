<div align="center">

<h1><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/crumeike/toral-app/main/docs/assets/toral-wordmark-dark.png"><img src="https://raw.githubusercontent.com/crumeike/toral-app/main/docs/assets/toral-wordmark-light.png" height="52" alt="TORAL"></picture></h1>

### Transfer of ORdinal supervision Across reaL-time detectors for building damage assessment

[![arXiv](https://img.shields.io/badge/arXiv-2603.11557-b31b1b.svg)](https://arxiv.org/abs/2603.11557)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-TORAL-ffd21e.svg)](https://huggingface.co/datasets/crumeike/toral-datasets)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-checkpoints-ffd21e.svg)](https://huggingface.co/crumeike/tornadonet-checkpoints)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-green.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Ultralytics 8.3.240](https://img.shields.io/badge/ultralytics-8.3.240-0b7dbe.svg)](https://github.com/ultralytics/ultralytics)

[Highlights](#highlights) · [Results](#results) · [Quick start](#quick-start) · [Usage](#usage) · [Structure](#repository-structure) · [Citation](#citation) · [License](#license)

<img src="assets/pipeline.png" width="92%" alt="TORAL pipeline: a real-time detector finds buildings, a TORAL grader on frozen DINOv2 features grades each one, and the two distributions are fused">

</div>

Damage states are ordered: calling a destroyed house *extensively damaged* is a smaller error than
calling it *undamaged*. TORAL asks **where** this ordinal structure should enter a real-time
detection pipeline, using street-view imagery of 8,890 buildings from the December 2021 U.S.
Midwest tornado outbreak, labelled DS0 (undamaged) to DS4 (complete) on the IN-CORE scale.

- **Placement 1, inside the detector.** Truncated Gaussian ordinal targets, or an ordinal-distance
  penalty, in the classification loss of YOLOv8l and RT-DETR-L.
- **Placement 2, the TORAL grader.** A lightweight softmax head on frozen DINOv2 features, trained
  with the same ordinal target and fused with the detector's scores. The detector is not retrained.

## Highlights

- **Up to 17% lower ordinal error.** The TORAL grader cuts the mean absolute ordinal error (MAOE)
  of YOLOv8l from 0.70 to 0.58 and of RT-DETR-L from 0.60 to 0.56, without retraining the detector.
- **More buildings graded correctly.** Up to +4.9 points of buildings within one damage state and
  +5.1 points exactly right.
- **Better than published ordinal losses.** Significantly lower error than cross-entropy, label
  smoothing and four published ordinal losses with both detectors.
- **Generalizes to unseen towns.** Lower error than a cross-entropy grader in all seven held-out towns.
- **Real time and plug-in.** The full pipeline runs at 18–27 frames per second, and the grader trains in
  minutes on top of any detector.

## Results

Adding the TORAL grader to a trained detector:

<p align="center"><img src="assets/results.png" width="95%" alt="Gain from adding the TORAL grader: MAOE 7% lower for RT-DETR-L and 17% lower for YOLOv8l, Ordinal Top-1 +1.9 and +4.9 points, exact accuracy +1.7 and +5.1 points"></p>

On towns never seen in training, TORAL beats a cross-entropy grader in every town:

<p align="center"><img src="assets/towns.png" width="95%" alt="MAOE reduction and Ordinal Top-1 gain of the TORAL grader over a cross-entropy grader on each of seven held-out towns"></p>

<sub>Test split, argmax decoding; detector results are means over 3 detector × 5 grader seeds. Full tables,
ablations and paired bootstrap tests are in the paper.</sub>

## Quick start

```bash
git clone https://github.com/crumeike/TORAL.git && cd TORAL
conda create -n toral python=3.11 -y && conda activate toral
pip install -e ".[grader]"
```

`ultralytics` is pinned to 8.3.240: the ordinal losses override its internals, and the detection-head
output changed in 8.4.x. Train on a single GPU; the losses are installed through an Ultralytics
callback, which multi-GPU (DDP) workers do not inherit.

### Dataset

3,333 street-view images with 8,890 building boxes (train 6,184 · validation 1,342 · test 1,364), in
YOLO format. Access is granted on request on
[Hugging Face](https://huggingface.co/datasets/crumeike/toral-datasets). Once approved:

```bash
huggingface-cli login
huggingface-cli download crumeike/toral-datasets --repo-type dataset --local-dir data/TORAL
```

The expected layout, class order and licence (CC BY-NC-SA 4.0) are in [data/README.md](data/README.md).

### Model weights

Checkpoints are on [Hugging Face](https://huggingface.co/crumeike/tornadonet-checkpoints). The `toral/`
folder holds the detectors of the two-stage experiments and the TORAL grader heads:

```bash
huggingface-cli download crumeike/tornadonet-checkpoints --include "toral/*" --local-dir weights
```

`tools/export_weights.py` rebuilds this folder from your own runs; its docstring shows how to load a
grader head.

## Usage

All commands run from the repository root.

```mermaid
flowchart LR
    D[("Street-view images<br/>DS0–DS4 boxes")] --> T["<b>1 · Train detector</b><br/>tools/train.py<br/>optional ordinal targets"]
    D --> G["<b>2 · Train TORAL grader</b><br/>tools/crop_ordinal.py<br/>frozen DINOv2 + ordinal target"]
    T --> P["<b>3 · Two-stage pipeline</b><br/>tools/two_stage.py<br/>detect · grade · fuse"]
    G --> P
    P --> M[["mAP@0.5 · F1 · MAOE<br/>Ordinal Top-1 · bootstrap"]]
```

```bash
# 1. Detector: baseline, truncated Gaussian targets (psi, K) or ordinal-distance penalty (lambda)
python tools/train.py --model rtdetr-l.pt
python tools/train.py --model rtdetr-l.pt --sigma 0.5 --k_neighbors 1
python tools/train.py --model yolov8l.pt  --alpha 0.05
python tools/evaluate.py --run_dir runs/rtdetr-l/<timestamp>_ordinal_k

# 2. TORAL grader and nine comparison losses on frozen DINOv2 / CLIP features (5 seeds)
python tools/crop_ordinal.py download
python tools/crop_ordinal.py all

# 3. Two-stage pipeline: choose the TORAL setting on validation images, then test
python tools/two_stage.py --select
```

Defaults follow the paper: 896 px input, batch 16, up to 250 epochs with patience 10, and testing at
confidence 0.25, NMS IoU 0.1 with test-time augmentation.

**Further experiments**

```bash
bash scripts/run_paper_experiments.sh                          # every detector configuration, 3 seeds
python tools/crop_ordinal.py towns                             # leave-one-town-out generalization
python tools/two_stage.py --fusion_weights 0 0.25 0.5 0.75 1   # detector-grader fusion weight
python tools/train.py --model rtdetr-l.pt --aux toral --beta 1 # auxiliary softmax loss inside the detector
python tools/vlm_grade.py run                                  # Qwen2.5-VL grading without task training
python tools/speed_test.py                                     # latency of detection and grading
python tools/aggregate_results.py --results runs               # mean ± std across seeds
```

<details>
<summary>Qwen2.5-VL-72B setup</summary>

The 72B model needs its own environment (Python 3.12, a `+cu126` torch build and bitsandbytes;
exact versions in `envs/requirements-vlm.txt`). Its weights (about 147 GB) are quantized to 4-bit
NF4 on loading, so the model fits on one 80 GB A100.

```bash
pip install -r envs/requirements-vlm.txt
HF_HOME=<cache> python tools/vlm_grade.py download --model Qwen/Qwen2.5-VL-72B-Instruct
HF_HOME=<cache> python tools/vlm_grade.py run --model Qwen/Qwen2.5-VL-72B-Instruct --quant 4bit
```
</details>

## Repository structure

```
TORAL/
├── toral/                     # library: class order and the ordinal losses
│   ├── classes.py             #   label index -> damage rank
│   ├── ordinal_yolo_loss.py   #   ordinal targets and penalty inside the YOLO loss
│   ├── ordinal_rtdetr_loss.py #   ordinal targets and penalty inside the RT-DETR loss
│   └── ordinal_aux.py         #   TORAL loss and the published ordinal losses
├── tools/                     # command-line entry points
│   ├── train.py, evaluate.py, aggregate_results.py      # detectors
│   ├── crop_ordinal.py, two_stage.py                    # TORAL grader and two-stage pipeline
│   ├── vlm_grade.py, speed_test.py, confidence_test.py, dedup_check.py
│   └── export_weights.py                                # package weights for Hugging Face
├── scripts/                   # experiment sweeps
├── data/                      # dataset config and access instructions
├── envs/                      # environment for the 72B vision-language model
└── assets/                    # figures for this page
```

## Citation

```bibtex
@article{umeike2026toral,
  title   = {{TORAL}: Transfer of {OR}dinal supervision Across rea{L}-time detectors for building damage assessment},
  author  = {Umeike, Robinson and Pham, Cuong and Hausen, Ryan and Dao, Thang and Crawford, Shane and
             Brown-Giammanco, Tanya and Lemson, Gerard and van de Lindt, John and Johnston, Blythe and
             Mitschang, Arik and Do, Trung},
  journal = {arXiv preprint arXiv:2603.11557},
  year    = {2026}
}
```

## License

The code is released under the [AGPL-3.0 License](LICENSE), as it builds on
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). The dataset is licensed under
CC BY-NC-SA 4.0.

## Earlier version

The code of the first preprint version (*TornadoNet: Real-Time Building Damage Detection with Ordinal
Supervision*, arXiv:2603.11557v1) is kept at the
[`tornadonet-v1`](https://github.com/crumeike/TORAL/tree/tornadonet-v1) tag, and its checkpoints are in the
[`tornadonet-v1/`](https://huggingface.co/crumeike/tornadonet-checkpoints/tree/main/tornadonet-v1) folder on Hugging Face.

## Acknowledgements

This work was conducted under Cooperative Research and Development Agreement CN-24-0590. Street-view
imagery was provided by the Center for Risk-Based Community Resilience Planning, a NIST-funded Center
of Excellence, and computation was run on [SciServer](https://www.sciserver.org).
