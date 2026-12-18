"""Does damage-state ambiguity cost the detector boxes? (confidence-splitting test, no training)

YOLO and RT-DETR score each damage state with its own sigmoid, and a box's detection
confidence is its highest class score. A building the model sees as "DS1 or DS2" gets two
middling scores instead of one high "building" score, so it can fall below the confidence
threshold or rank low for mAP. YOLO's validator also keeps every class above the threshold
(multi_label), so the same building can appear as both a DS1 and a DS2 box.

This re-scores trained checkpoints at the paper's test settings under three confidence rules:

    max      Ultralytics default: per-class sigmoid scores (YOLO: several labels per box allowed).
    single   One label per box (argmax), confidence = its score. Removes duplicate labels only.
    factor   One label per box (argmax), confidence = 1 - prod_k (1 - p_k), a "building" probability
             that does not drop when the damage state is ambiguous (factorized confidence).

Each rule is scored per damage state (mAP@0.5 as in the paper) and as a single "building"
class (single_cls), so the effect on finding buildings and on grading them is separated.

    python tools/confidence_test.py                                   # default checkpoints, see RUNS
    python tools/confidence_test.py --runs 'runs/rtdetr-l/*_baseline_K0_lam0_seed*'
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import RTDETR, YOLO
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.yolo.detect.val import DetectionValidator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'toral.yaml'
RUNS = [
    'runs/rtdetr-l/*_baseline_K0_lam0_seed*',          # RT-DETR-L focal-loss baseline
    'runs/rtdetr-l/*_baseline_K0_lam0_vfl_seed*',      # RT-DETR-L varifocal baseline
    'runs/yolov8l/*_ordinal_k_psi0.1_K1_lam0_seed*',   # YOLOv8l, psi=0.1 (closest to baseline on SciServer)
]
RULES = ('max', 'single', 'factor')


def rescore(scores, rule):
    """scores [..., nc] sigmoid class scores -> rescored [..., nc]."""
    if rule == 'max':
        return scores
    conf = scores.max(-1, keepdim=True).values if rule == 'single' else 1 - (1 - scores).prod(-1, keepdim=True)
    onehot = torch.zeros_like(scores).scatter_(-1, scores.argmax(-1, keepdim=True), 1.0)
    return onehot * conf


def validator_for(base, rule):
    class Rescored(base):
        def postprocess(self, preds):
            p = preds[0] if isinstance(preds, (list, tuple)) else preds
            p = p.clone()
            if base is RTDETRValidator:      # [bs, queries, 4 + nc]
                p[..., 4:] = rescore(p[..., 4:], rule)
            else:                             # YOLO [bs, 4 + nc, anchors]
                p[:, 4:] = rescore(p[:, 4:].transpose(1, 2), rule).transpose(1, 2)
            return super().postprocess([p, None] if base is RTDETRValidator else p)

        def _prepare_batch(self, si, batch):
            # Ultralytics' RTDETRValidator does not pass single_cls to its dataset, so ground-truth
            # labels keep their 5 classes while predictions are set to class 0. Collapse them here.
            pbatch = super()._prepare_batch(si, batch)
            if self.args.single_cls:
                pbatch['cls'] = pbatch['cls'] * 0
            return pbatch
    return Rescored


def evaluate(weights, rule, single_cls, args):
    is_detr = 'rtdetr' in str(weights)
    model = RTDETR(str(weights)) if is_detr else YOLO(str(weights))
    m = model.val(data=str(args.data), split=args.split, conf=args.conf, iou=args.iou, batch=16,
                  augment=args.augment, single_cls=single_cls, plots=False, verbose=False,
                  validator=validator_for(RTDETRValidator if is_detr else DetectionValidator, rule),
                  project=str(ROOT / 'confidence_test' / 'val'), name='tmp', exist_ok=True)
    return {'map50': m.box.map50 * 100, 'precision': m.box.mp * 100, 'recall': m.box.mr * 100}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=RUNS, help='run-folder globs, relative to the repo')
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--split', default='test')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.1)
    ap.add_argument('--no_augment', dest='augment', action='store_false')
    ap.add_argument('--levels', nargs='+', default=['per-DS', 'building'], choices=['per-DS', 'building'])
    args = ap.parse_args()

    out, rows = ROOT / 'confidence_test', []
    out.mkdir(exist_ok=True)
    for pattern in args.runs:
        runs = sorted(glob.glob(str(ROOT / pattern)))
        if not runs:
            print(f'no runs match {pattern}')
            continue
        for run in runs:
            weights = next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)
            if weights is None:
                print(f'no best.pt in {run}')
                continue
            for single_cls in [lvl == 'building' for lvl in args.levels]:
                for rule in RULES:
                    r = evaluate(weights, rule, single_cls, args)
                    rows.append({'group': pattern, 'run': Path(run).name, 'rule': rule, 'single_cls': single_cls, **r})
                    print(f"{Path(run).name:60s} {'building' if single_cls else 'per-DS':8s} {rule:6s} "
                          f"mAP50 {r['map50']:6.2f}  P {r['precision']:6.2f}  R {r['recall']:6.2f}", flush=True)
    (out / f"results_{'_'.join(args.levels)}.json").write_text(json.dumps(rows, indent=2))

    print('\n=== mean ± std over seeds (test split, conf 0.25, NMS IoU 0.1, TTA as in the paper)')
    print(f"{'checkpoints':48s} {'level':8s} {'rule':6s} {'mAP@0.5':>15s} {'precision':>15s} {'recall':>15s}")
    for pattern in args.runs:
        for single_cls in (False, True):
            for rule in RULES:
                sel = [r for r in rows if r['group'] == pattern and r['rule'] == rule and r['single_cls'] == single_cls]
                if not sel:
                    continue
                cells = [f"{np.mean([r[k] for r in sel]):6.2f} ± {np.std([r[k] for r in sel]):4.2f}"
                         for k in ('map50', 'precision', 'recall')]
                print(f"{'/'.join(pattern.split('/')[-2:])[:48]:48s} {'building' if single_cls else 'per-DS':8s} {rule:6s} "
                      + ' '.join(f'{c:>15s}' for c in cells) + f'  (n={len(sel)})')


if __name__ == '__main__':
    main()
