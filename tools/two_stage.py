"""Two-stage detect-then-grade evaluation, scored exactly like the paper's tables.

Stage 1 (find buildings): a trained detector at the paper's test settings (conf 0.25, NMS IoU
0.1, TTA), one box per building, kept by the factorized "building" probability
1 - prod_k (1 - p_k) (see confidence_test.py). For each kept box the detector's 5 damage-state
scores p_k are stored.
Stage 2 (grade damage): every detected box is cropped as in crop_ordinal.py, embedded with frozen
DINOv2, and graded by a head trained on ground-truth crops (train split; epoch by validation MAOE).

The detector and the embedding run once per checkpoint; each configuration is then scored by
replaying the stored detections through Ultralytics' own metrics (mAP@0.5, F1, per-class AP@0.5)
and confusion matrix (MAOE, Ordinal Top-1 on matched detections), the code behind Tables 4-6.

Configurations (damage-state distribution q over DS0..DS4, decision rule, confidence):
    detector max     q = detector scores, argmax, conf = max_k p_k, boxes with conf < 0.25 dropped.
                     The paper's rule (exact for RT-DETR; YOLO's paper rule also allows several labels per box)
    detector factor  q = detector scores, argmax, conf = P(building)
    <grader> <source> <rule> [<conf>]
        source   grader: q = grader distribution
                 geo:    q proportional to sqrt(q_det * q_grader)   (q_det = p / sum_k p_k)
                 arith:  q = (q_det + q_grader) / 2
        rule     argmax or median of q
        conf     product: P(building) * q[chosen]
                 det:     detector score of the chosen damage state, p[chosen]

Paired bootstrap: test images are resampled (the same resample for every configuration, detector
seed and grader seed), and MAOE, Ordinal Top-1 and exact accuracy are recomputed from per-image
confusion matrices. Each comparison gives the mean difference (averaged over seeds) with a 95%
confidence interval; an interval that excludes 0 is significant at the 5% level.

Choosing the TORAL setting (--select): the crop-level choice (crop_ordinal.py) scores the grader alone
on ground-truth validation crops, but the method is used fused with the detector. --select first runs
the whole pipeline on the validation images ('val' split) for every TORAL setting in crop_ordinal.py
and cross-entropy, fused by the geometric mean ([product] confidence), and picks, for each decision
rule, the setting with the lowest validation MAOE averaged over both detectors (one setting for both).
The test evaluation then uses that setting as 'toral'. Test images play no part in the choice.

    python tools/two_stage.py --select            # choose on validation images, then evaluate on test
    python tools/two_stage.py
    python tools/two_stage.py --no_baselines      # TORAL and CE only
    python tools/two_stage.py --runs 'runs/rtdetr-l/*_baseline_K0_lam0_seed*'
    python tools/two_stage.py --fusion_weights 0 0.25 0.5 0.75 1 --out two_stage_weights   # one w for all states
    python tools/two_stage.py --per_state --out two_stage_per_state   # one w per damage state, fitted on val
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import copy
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

import crop_ordinal as co
from confidence_test import rescore
from toral.classes import RANK_TO_MODEL

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    'runs/rtdetr-l/*_baseline_K0_lam0_seed*',          # RT-DETR-L focal-loss baseline
    'runs/yolov8l/*_ordinal_k_psi0.1_K1_lam0_seed*',   # YOLOv8l, psi=0.1 (closest to baseline on SciServer)
]
# (label, crop_ordinal method name, decision rule the head is selected for).
# 'toral' is the TORAL setting with the lowest validation MAOE for that rule on DINOv2 features
# (crop_ordinal.py train, select_on_validation); 'toral-paper' is the paper's psi = 0.5, K = 1.
GRADERS = [
    ('ce', 'ce', 'argmax'),
    ('ce', 'ce', 'median'),
    ('toral', 'toral_psi1_K4_mu0.5', 'argmax'),
    ('toral', 'toral_psi0.5_K4_mu1', 'median'),
    ('toral-paper', 'toral_psi0.5_K1_mu0', 'argmax'),
]
# Published ordinal methods, as graders (see crop_ordinal.py), scored as "grader" and "geo" with
# [product] confidence and compared with TORAL (argmax). Each uses its own decision rule: argmax,
# except CORAL, whose rule (count of P(rank > k) > 0.5) is the median of its distribution. Regression
# is left out: it gives no distribution to fuse.
BASELINES = [
    ('ls', 'ls', 'argmax'),            # label smoothing (non-ordinal soft targets)
    ('sord', 'sord', 'argmax'),        # Diaz & Marathe, CVPR 2019
    ('mv', 'mv', 'argmax'),            # mean-variance, Pan et al., CVPR 2018
    ('cum', 'cum', 'argmax'),          # cumulative binary on softmax
    ('emd', 'emd', 'argmax'),          # squared EMD, Hou et al., 2016
    ('coral', 'coral', 'median'),      # CORAL, Cao et al., 2020, with its own rule
    ('olr', 'olr', 'argmax'),          # ordered logit (cumulative link)
    ('latent', 'latent', 'argmax'),    # ordered logit with learned per-sample uncertainty
]
SOURCES = ('grader', 'geo', 'arith')
CONF_MODES = ('product', 'det')
GRADER_SEEDS = (0, 1, 2, 3, 4)
TO_MODEL = torch.tensor(RANK_TO_MODEL)


# ---------------------------------------------------------------- stage 1: detect once, store

def recording_validator(base, backbone, device):
    """Validator that keeps boxes by factorized confidence and stores, per image, the detections,
    their 5 detector scores, the ground truth and the DINOv2 embedding of every detected box."""
    is_detr = base is RTDETRValidator

    class Recorder(base):
        records = []

        def init_metrics(self, model):
            super().init_metrics(model)
            self.metric_model = model

        def postprocess(self, preds):
            p = (preds[0] if isinstance(preds, (list, tuple)) else preds).clone()
            # raw candidates per image (xyxy in the prediction frame, 5 scores), to recover the
            # scores of the boxes NMS / thresholding keeps
            if is_detr:
                self.raw = [(ops.xywh2xyxy(x[:, :4] * self.args.imgsz), x[:, 4:].clone()) for x in p]
                p[..., 4:] = rescore(p[..., 4:], 'factor')
            else:
                self.raw = [(ops.xywh2xyxy(x[:4].T), x[4:].T.clone()) for x in p]
                p[:, 4:] = rescore(p[:, 4:].transpose(1, 2), 'factor').transpose(1, 2)
            return super().postprocess([p, None] if is_detr else p)

        def update_metrics(self, preds, batch):
            model, proc = backbone
            for si, pred in enumerate(preds):
                pbatch = self._prepare_batch(si, batch)
                predn = self._prepare_pred(pred)
                emb, scores = torch.zeros(0), torch.zeros(0, 5)
                if len(predn['cls']):
                    raw_boxes, raw_scores = self.raw[si]
                    iou = box_iou(predn['bboxes'], raw_boxes)
                    scores = raw_scores[iou.argmax(1)].cpu()  # kept boxes are raw candidates (IoU 1)
                    if is_detr:  # RT-DETR boxes are in the stretched imgsz x imgsz frame
                        b = predn['bboxes'].clone()
                        b[:, [0, 2]] *= pbatch['ori_shape'][1] / self.args.imgsz
                        b[:, [1, 3]] *= pbatch['ori_shape'][0] / self.args.imgsz
                    else:
                        b = self.scale_preds(predn, pbatch)['bboxes']
                    image = Image.open(pbatch['im_file']).convert('RGB')
                    crops = [co.crop(image, xyxy) for xyxy in b.tolist()]
                    emb = torch.cat([co.embed(model, proc, 'dinov2', crops[i:i + 64], device).cpu()
                                     for i in range(0, len(crops), 64)])
                Recorder.records.append({
                    'im_file': Path(pbatch['im_file']).name,
                    'pred': {k: v.detach().cpu() for k, v in predn.items()},
                    'scores': scores,
                    'gt': {'cls': pbatch['cls'].cpu(), 'bboxes': pbatch['bboxes'].cpu()},
                    'emb': emb,
                })
            super().update_metrics(preds, batch)

    Recorder.records = []
    return Recorder


def detect(weights, backbone, args, device):
    is_detr = 'rtdetr' in str(weights)
    model = RTDETR(str(weights)) if is_detr else YOLO(str(weights))
    cls = recording_validator(RTDETRValidator if is_detr else DetectionValidator, backbone, device)
    holder = {}

    class Keep(cls):  # keep the validator instance so its metric objects can be reused
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder['v'] = self

    model.val(data=str(args.data), split=args.split, conf=args.conf, iou=args.iou, batch=16,
              augment=args.augment, plots=True, verbose=False, validator=Keep,
              project=str(ROOT / 'two_stage' / 'val'), name='tmp', exist_ok=True)
    return holder['v'], cls.records


# ---------------------------------------------------------------- stage 2: grade and score

def decide(q, rule):
    """Rank (DS0..DS4) from a distribution over ranks [N, 5]."""
    return q.argmax(1) if rule == 'argmax' else (q.cumsum(1) < 0.5).sum(1).clamp(max=4)


def score(v, records, assign, min_conf=None, stats_out=None):
    """Replay stored detections through the validator's metrics.

    assign(record) -> (model class [N], confidence [N]) for the record's boxes.
    min_conf: drop boxes whose new confidence is below it (the paper rule's threshold).
    stats_out: if a list, the per-image Ultralytics stats (tp, conf, pred_cls, target_cls) are appended
    to it, so mAP@0.5 and F1 can be recomputed on bootstrap resamples (see det_metrics).
    """
    v.init_metrics(v.metric_model)
    per_image = []
    for r in records:
        pred = {k: t.clone() for k, t in r['pred'].items()}
        if len(pred['cls']):
            cls, conf = assign(r)
            pred['cls'], pred['conf'] = cls.float(), conf.float()
            if min_conf is not None:
                keep = pred['conf'] >= min_conf
                pred = {k: t[keep] for k, t in pred.items()}
        pred = {k: t.to(v.device) for k, t in pred.items()}
        gt = {k: t.to(v.device) for k, t in r['gt'].items()}
        n = len(pred['cls'])
        stat = {
            **v._process_batch(pred, gt),
            'target_cls': gt['cls'].cpu().numpy(),
            'target_img': np.unique(gt['cls'].cpu().numpy()),
            'conf': pred['conf'].cpu().numpy() if n else np.zeros(0),
            'pred_cls': pred['cls'].cpu().numpy() if n else np.zeros(0),
        }
        v.metrics.update_stats(stat)
        if stats_out is not None:
            stats_out.append({k: np.asarray(stat[k]) for k in ('tp', 'conf', 'pred_cls', 'target_cls')})
        # conf 0: every replayed box counts (all passed the 0.25 threshold in stage 1)
        before = v.confusion_matrix.matrix.copy()
        v.confusion_matrix.process_batch(pred, gt, conf=0.0)
        per_image.append(to_rank(v.confusion_matrix.matrix - before))
    v.metrics.process(save_dir=v.save_dir, plot=False)
    v.metrics.clear_stats()
    box = v.metrics.box
    cm = to_rank(v.confusion_matrix.matrix)
    ap = dict(zip([int(c) for c in box.ap_class_index], box.ap50))
    return {
        'mAP50': box.map50 * 100, 'F1': float(np.mean(box.f1)) * 100,
        **ordinal_metrics(cm), 'matched': int(cm.sum()),
        **{f'AP_DS{rk}': ap.get(RANK_TO_MODEL[rk], np.nan) * 100 for rk in range(5)},
    }, np.stack(per_image)


def to_rank(matrix):
    """Ultralytics confusion matrix -> matched-box matrix [5, 5], rows = predicted, DS0..DS4."""
    return matrix[:5, :5][RANK_TO_MODEL, :][:, RANK_TO_MODEL]


ERR = np.abs(np.subtract.outer(np.arange(5), np.arange(5)))


def ordinal_metrics(cm):
    """cm [..., 5, 5] -> MAOE, Ordinal Top-1, exact accuracy (each [...])."""
    n = cm.sum((-2, -1))
    return {'top1': (cm * (ERR <= 1)).sum((-2, -1)) / n * 100, 'MAOE': (cm * ERR).sum((-2, -1)) / n,
            'exact': np.trace(cm, axis1=-2, axis2=-1) / n * 100}


BOOT_KEYS = ('MAOE', 'top1', 'exact')


def bootstrap(pairs, weights):
    """pairs: [(per-image cm A, per-image cm B)] over seeds; weights [B, n_images] resample counts.
    Returns {metric: (mean difference A - B over seeds, CI low, CI high)}."""
    out = {}
    for k in BOOT_KEYS:
        point = np.mean([ordinal_metrics(a.sum(0))[k] - ordinal_metrics(b.sum(0))[k] for a, b in pairs])
        boot = np.mean([ordinal_metrics(np.einsum('bi,ijk->bjk', weights, a))[k]
                        - ordinal_metrics(np.einsum('bi,ijk->bjk', weights, b))[k] for a, b in pairs], 0)
        out[k] = (float(point), *map(float, np.percentile(boot, [2.5, 97.5])))
    return out


# (A, B): configuration A minus configuration B
COMPARISONS = [
    ('toral arith argmax [product]', 'detector max (paper rule)'),
    ('toral geo argmax [product]', 'detector max (paper rule)'),
    ('toral arith median [product]', 'detector max (paper rule)'),
    ('toral grader argmax [product]', 'detector max (paper rule)'),
    ('toral arith argmax [product]', 'ce arith argmax [product]'),
    ('toral geo argmax [product]', 'ce geo argmax [product]'),
    ('toral grader argmax [product]', 'ce grader argmax [product]'),
    ('toral-paper geo argmax [product]', 'ce geo argmax [product]'),
    ('toral-paper geo argmax [product]', 'toral geo argmax [product]'),
    # Is the gain more than an ordinal decision rule? TORAL (argmax) vs CE decoded by its median
    ('toral geo argmax [product]', 'ce geo median [product]'),
    ('toral-paper geo argmax [product]', 'ce geo median [product]'),
    ('toral grader argmax [product]', 'ce grader median [product]'),
    ('toral geo median [product]', 'ce geo median [product]'),
]
# Configurations also scored on test images whose building is not in train (leakage check)
UNSEEN_CONFIGS = ['detector max (paper rule)', 'ce geo argmax [product]', 'ce geo median [product]', 'toral geo argmax [product]',
                  'toral-paper geo argmax [product]', 'sord geo argmax [product]', 'coral geo median [product]']


def make_grader(method, rule, seed, data, device):
    """emb [N, d] -> grader distribution over ranks [N, 5]."""
    _, loss, opts = next(m for m in co.METHODS if m[0] == method)
    head, mean, std = co.train_grader(loss, opts, data, seed, rule, device=device)

    @torch.no_grad()
    def grade(emb):
        return co.probabilities(loss, head((emb.to(device) - mean) / std)).cpu()

    return grade


def select_setting(args, data, backbone, device):
    """Run the fused pipeline on the validation images for every TORAL setting; return {rule: method}
    with the lowest validation MAOE, averaged over the detectors (each detector's mean over its seeds)."""
    vargs = copy.copy(args)
    vargs.split = 'val'
    methods = ['ce'] + [m[0] for m in co.METHODS if m[0].startswith('toral_')]
    graders = {(m, rule, s): make_grader(m, rule, s, data, device)
               for m in methods for rule in co.RULES for s in args.grader_seeds}
    rows = []
    for pattern in args.runs:
        for run in sorted(glob.glob(str(ROOT / pattern))):
            weights = next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)
            if weights is None:
                continue
            v, records = detect(weights, backbone, vargs, device)
            for (m, rule, s), grade in graders.items():
                r, _ = score(v, records, fused_assign(grade, 'geo', rule, 'product'))
                rows.append({'group': pattern, 'run': Path(run).name, 'method': m, 'rule': rule, 'seed': s, **r})
            print(f'SELECT {Path(run).name}: {len(records)} validation images scored', flush=True)
    chosen = {}
    print('\n=== TORAL setting chosen on validation images (geo fusion, [product]); mean over detector x grader seeds')
    for rule in co.RULES:
        print(f"\n{rule}: {'method':24s}" + ''.join(f'{"/".join(p.split("/")[-2:])[:28]:>32s}' for p in args.runs)
              + f"{'mean MAOE':>12s}")
        mean_maoe = {}
        for m in methods:
            per_det = []
            cells = ''
            for p in args.runs:
                rs = [r for r in rows if r['group'] == p and r['method'] == m and r['rule'] == rule]
                per_det.append(np.mean([r['MAOE'] for r in rs]))
                cells += (f"MAOE {per_det[-1]:.3f} top1 {np.mean([r['top1'] for r in rs]):5.2f} "
                          f"ex {np.mean([r['exact'] for r in rs]):5.2f}").rjust(32)
            mean_maoe[m] = float(np.mean(per_det))
            print(f'{"":{len(rule) + 2}s}{m:24s}{cells}{mean_maoe[m]:12.4f}')
        chosen[rule] = min((m for m in methods if m != 'ce'), key=mean_maoe.get)
        print(f'{"":{len(rule) + 2}s}chosen: {chosen[rule]}')
    out = ROOT / 'two_stage'
    out.mkdir(exist_ok=True)
    (out / 'selection.json').write_text(json.dumps({'chosen': chosen, 'rows': rows}, indent=2, default=float))
    return chosen


def detector_assign(rule_conf):
    def assign(r):
        p = r['scores']                                   # [N, 5] sigmoid scores, model order
        conf, cls = p.max(1)
        if rule_conf == 'factor':
            conf = r['pred']['conf']
        return cls, conf
    return assign


def fused_assign(grade, source, rule, conf_mode):
    def assign(r):
        p = r['scores'][:, RANK_TO_MODEL]                 # detector scores, rank order
        q_det = p / p.sum(1, keepdim=True).clamp_min(1e-9)
        q_gr = grade(r['emb'])
        q = {'grader': q_gr,
             'geo': (q_det * q_gr).clamp_min(1e-12).sqrt(),
             'arith': (q_det + q_gr) / 2}[source]
        q = q / q.sum(1, keepdim=True)
        rank = decide(q, rule)
        if conf_mode == 'product':
            conf = r['pred']['conf'] * q.gather(1, rank[:, None]).squeeze(1)
        else:
            conf = p.gather(1, rank[:, None]).squeeze(1)
        return TO_MODEL[rank], conf
    return assign


def weighted_assign(grade, w, rule):
    """Weighted geometric fusion q ∝ q_det^w * q_grader^(1-w), [product] confidence. w = 0.5 is 'geo',
    w = 0 the grader alone, w = 1 the detector's own (normalized) scores. w is a number (one weight for
    every damage state) or 5 numbers, one per damage state DS0..DS4 (per-state fusion)."""
    def assign(r):
        p = r['scores'][:, RANK_TO_MODEL]
        q_det = p / p.sum(1, keepdim=True).clamp_min(1e-9)
        q_gr = grade(r['emb'])
        wt = torch.as_tensor(w, dtype=q_det.dtype)
        q = q_det.clamp_min(1e-12) ** wt * q_gr.clamp_min(1e-12) ** (1 - wt)
        q = q / q.sum(1, keepdim=True)
        rank = decide(q, rule)
        conf = r['pred']['conf'] * q.gather(1, rank[:, None]).squeeze(1)
        return TO_MODEL[rank], conf
    return assign


# Graders in the fusion-weight sweep: (label, crop_ordinal method, rule)
WEIGHT_GRADERS = [
    ('ce', 'ce', 'argmax'),
    ('ce', 'ce', 'median'),
    ('toral', 'toral_psi0.5_K1_mu0', 'argmax'),
    ('toral', 'toral_psi0.5_K4_mu1', 'median'),
    ('sord', 'sord', 'argmax'),
]


def weight_sweep(args, data, backbone, device):
    """Trade-off between per-state detection (mAP@0.5, F1) and grading (MAOE) as the fusion moves from
    the grader (w = 0) to the detector (w = 1), on the validation and test images. Writes
    <out>/results_<split>.json and <out>/confusion_<split>.npz (per-image confusion matrices, for a
    paired bootstrap at a validation-chosen w)."""
    graders = {(label, rule, s): make_grader(m, rule, s, data, device)
               for label, m, rule in WEIGHT_GRADERS for s in args.grader_seeds}
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    for split in ('val', 'test'):
        sargs = copy.copy(args)
        sargs.split = split
        rows, cms = [], {}
        for pattern in args.runs:
            for run in sorted(glob.glob(str(ROOT / pattern))):
                weights = next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)
                if weights is None:
                    continue
                v, records = detect(weights, backbone, sargs, device)
                records.sort(key=lambda r: r['im_file'])
                base = {'group': pattern, 'run': Path(run).name, 'split': split}
                r, cms[(pattern, Path(run).name, 'detector max (paper rule)', None)] = score(
                    v, records, detector_assign('max'), args.conf)
                rows.append({**base, 'grader': 'detector', 'rule': 'max', 'w': None, 'grader_seed': None, **r})
                for (label, rule, s), grade in graders.items():
                    for w in args.fusion_weights:
                        r, cms[(pattern, Path(run).name, f'{label} w{w:g} {rule}', s)] = score(
                            v, records, weighted_assign(grade, w, rule))
                        rows.append({**base, 'grader': label, 'rule': rule, 'w': w, 'grader_seed': s, **r})
                print(f'WEIGHTS {split} {Path(run).name}: done', flush=True)
        (out / f'results_{split}.json').write_text(json.dumps(rows, indent=2, default=float))
        np.savez_compressed(out / f'confusion_{split}.npz', **{' | '.join(map(str, k)): v for k, v in cms.items()})
        by = defaultdict(list)
        for r in rows:
            by[(r['group'], r['grader'], r['rule'], r['w'])].append(r)
        print(f'\n=== fusion-weight sweep, {split} (mean over detector x grader seeds)')
        print(f"{'detector':34s} {'grader':8s} {'rule':7s} {'w':>5s}" + ''.join(f'{k:>9s}' for k in KEYS))
        for (g, label, rule, w), rs in by.items():
            print(f"{'/'.join(g.split('/')[-2:])[:34]:34s} {label:8s} {rule:7s} {'' if w is None else f'{w:g}':>5s}"
                  + ''.join(f'{np.mean([r[k] for r in rs]):9.3f}' for k in KEYS), flush=True)



# ---------------------------------------------------------------- per-state fusion (fitted on validation)

# Graders fitted in the per-state fusion: (label, crop_ordinal method, rule). Every grader gets the same
# fitting, so the comparison between them stays fair.
STATE_GRADERS = WEIGHT_GRADERS + [('latent', 'latent', 'argmax')]


def cached(grade):
    """Grade each stored record once (the fitting replays the same records many times). The cache keeps
    a reference to each embedding and checks identity, so a freed tensor's reused id can never return a
    stale entry; g.clear() empties it between detectors."""
    memo = {}

    def g(emb):
        hit = memo.get(id(emb))
        if hit is None or hit[0] is not emb:
            hit = memo[id(emb)] = (emb, grade(emb))
        return hit[1]
    g.clear = memo.clear
    return g


def stack_stats(stats):
    """Per-image stats -> concatenated arrays plus the image index of every prediction and target."""
    cat = {k: np.concatenate([s[k] for s in stats], 0) for k in ('tp', 'conf', 'pred_cls', 'target_cls')}
    cat['pred_img'] = np.repeat(np.arange(len(stats)), [len(s['conf']) for s in stats])
    cat['target_img'] = np.repeat(np.arange(len(stats)), [len(s['target_cls']) for s in stats])
    return cat


def det_metrics(cat, counts=None):
    """mAP@0.5 and F1 (%) from stacked stats with Ultralytics' own ap_per_class, the code behind
    box.map50 and box.f1. counts [n_images]: bootstrap multiplicity of each image (None = all once)."""
    from ultralytics.utils.metrics import ap_per_class
    if counts is None:
        tp, conf, pc, tc = cat['tp'], cat['conf'], cat['pred_cls'], cat['target_cls']
    else:
        ip, it = np.repeat(np.arange(len(cat['conf'])), counts[cat['pred_img']]), \
            np.repeat(np.arange(len(cat['target_cls'])), counts[cat['target_img']])
        tp, conf, pc, tc = cat['tp'][ip], cat['conf'][ip], cat['pred_cls'][ip], cat['target_cls'][it]
    res = ap_per_class(tp, conf, pc, tc)
    return {'mAP50': float(res[5][:, 0].mean()) * 100, 'F1': float(res[4].mean()) * 100}


def fit_state_weights(val_runs, grade_by_run, rule, grid, passes, tol):
    """Coordinate ascent over one fusion weight per damage state, on validation images only.
    Objective: mean validation mAP@0.5 over the fitting runs, subject to mean validation MAOE no higher
    than that of the uniform w = 0.5 fusion (the paper's) plus tol, so the ordinal gain is kept.
    Starts from w = 0.5 for every state. Returns (weights, log)."""
    memo = {}

    def evaluate(w):
        key = tuple(round(x, 6) for x in w)
        if key not in memo:
            rs = [score(v, recs, weighted_assign(grade_by_run[run], list(w), rule))[0]
                  for run, (v, recs) in val_runs.items()]
            memo[key] = (float(np.mean([r['mAP50'] for r in rs])), float(np.mean([r['MAOE'] for r in rs])))
        return memo[key]

    w = [0.5] * 5
    ref_map, ref_maoe = evaluate(w)
    best = (ref_map, ref_maoe)
    log = [{'w': list(w), 'mAP50': ref_map, 'MAOE': ref_maoe, 'step': 'start (uniform 0.5)'}]
    for it in range(passes):
        changed = False
        for k in range(5):
            for x in grid:
                cand = list(w)
                cand[k] = float(x)
                m, e = evaluate(cand)
                if e <= ref_maoe + tol and m > best[0] + 1e-9:
                    w, best, changed = cand, (m, e), True
            log.append({'w': list(w), 'mAP50': best[0], 'MAOE': best[1], 'step': f'pass {it + 1} DS{k}'})
        if not changed:
            break
    return w, log


def per_state_fusion(args, data, backbone, device):
    """One fusion weight per damage state, fitted on the validation images, then scored on test.

    For each detector and each grader in STATE_GRADERS, five weights w_k (q_k ∝ q_det,k^w_k * q_gr,k^(1-w_k))
    are fitted on validation images by fit_state_weights (grader seeds --fit_seeds, all detector seeds).
    Test images play no part in the fit. On test, every detector seed x grader seed is scored for the
    detector alone, uniform w = 0.5 (the paper's fusion), uniform w = 0.75 (best validation mAP in the
    fusion-weight sweep) and the fitted per-state weights; a paired bootstrap over test images gives 95%
    intervals for mAP@0.5 and F1 (recomputed with Ultralytics' ap_per_class) and for MAOE, Ordinal Top-1
    and exact accuracy. Writes <out>/weights.json, results_test.json, bootstrap.json."""
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    grid = [round(x, 4) for x in np.linspace(0, 1, args.state_grid)]
    graders = {(label, rule, s): cached(make_grader(m, rule, s, data, device))
               for label, m, rule in STATE_GRADERS for s in args.grader_seeds}
    fitted, rows, boot_rows = {}, [], []
    rng = np.random.default_rng(0)
    for pattern in args.runs:
        runs = [run for run in sorted(glob.glob(str(ROOT / pattern)))
                if next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)]
        det = {}
        for split in ('val', 'test'):
            sargs = copy.copy(args)
            sargs.split = split
            for run in runs:
                weights = next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)
                v, records = detect(weights, backbone, sargs, device)
                records.sort(key=lambda r: r['im_file'])
                det[(split, Path(run).name)] = (v, records)
                print(f'STATE detect {split} {Path(run).name}: {len(records)} images', flush=True)
        names = [Path(r).name for r in runs]
        for g in graders.values():
            g.clear()

        # fit on validation images
        for label, _, rule in STATE_GRADERS:
            val_runs = {(n, fs): det[('val', n)] for n in names for fs in args.fit_seeds}
            grade_by_run = {(n, fs): graders[(label, rule, fs)] for n in names for fs in args.fit_seeds}
            w, log = fit_state_weights(val_runs, grade_by_run, rule, grid, args.state_passes, args.maoe_tol)
            fitted[(pattern, label, rule)] = {'w': w, 'log': log}
            print(f"STATE fit {'/'.join(pattern.split('/')[-2:])} {label} {rule}: w = {w}  "
                  f"val mAP50 {log[0]['mAP50']:.2f} -> {log[-1]['mAP50']:.2f}, "
                  f"MAOE {log[0]['MAOE']:.3f} -> {log[-1]['MAOE']:.3f}", flush=True)

        # score on test images
        cms, cats = {}, {}
        for n in names:
            v, records = det[('test', n)]
            base = {'group': pattern, 'run': n, 'split': 'test'}
            st = []
            r, cms[(n, 'detector', None)] = score(v, records, detector_assign('max'), args.conf, stats_out=st)
            cats[(n, 'detector', None)] = stack_stats(st)
            rows.append({**base, 'config': 'detector max (paper rule)', 'grader': 'detector', 'rule': 'max',
                         'w': None, 'grader_seed': None, **r})
            check = det_metrics(cats[(n, 'detector', None)])
            print(f"CHECK {n}: mAP50 {r['mAP50']:.3f} vs recomputed {check['mAP50']:.3f}; "
                  f"F1 {r['F1']:.3f} vs {check['F1']:.3f} (should match)", flush=True)
            for label, _, rule in STATE_GRADERS:
                for s in args.grader_seeds:
                    for tag, w in (('w0.5', 0.5), ('w0.75', 0.75), ('state', fitted[(pattern, label, rule)]['w'])):
                        cfg = f'{label} {rule} {tag}'
                        st = []
                        r, cms[(n, cfg, s)] = score(v, records, weighted_assign(graders[(label, rule, s)], w, rule),
                                                     stats_out=st)
                        cats[(n, cfg, s)] = stack_stats(st)
                        rows.append({**base, 'config': cfg, 'grader': label, 'rule': rule,
                                     'w': w if isinstance(w, float) else list(w), 'grader_seed': s, **r})
            print(f'STATE test {n}: scored', flush=True)

        # paired bootstrap over test images
        n_img = len(det[('test', names[0])][1])
        counts = rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=args.boot_map)
        comparisons = [('toral argmax state', 'detector'), ('toral argmax w0.5', 'detector'),
                       ('toral argmax state', 'toral argmax w0.5'), ('toral argmax state', 'ce argmax state'),
                       ('toral argmax state', 'sord argmax state'), ('toral argmax state', 'latent argmax state'),
                       ('toral median state', 'detector'), ('toral median state', 'ce median state'),
                       ('ce argmax state', 'detector'), ('sord argmax state', 'detector'),
                       ('latent argmax state', 'detector')]
        boot_memo = {}

        def boot_det(key):  # (point, [resamples]) mAP@0.5 and F1, each configuration resampled once
            if key not in boot_memo:
                full = det_metrics(cats[key])
                rs = [det_metrics(cats[key], c) for c in counts]
                boot_memo[key] = {k: (full[k], np.array([r[k] for r in rs])) for k in ('mAP50', 'F1')}
            return boot_memo[key]

        for a_cfg, b_cfg in comparisons:
            pairs = [((n, a_cfg, s), (n, b_cfg, None if b_cfg == 'detector' else s))
                     for n in names for s in args.grader_seeds]
            res = {}
            for k in ('mAP50', 'F1'):
                point = np.mean([boot_det(a)[k][0] - boot_det(b)[k][0] for a, b in pairs])
                boot = np.mean([boot_det(a)[k][1] - boot_det(b)[k][1] for a, b in pairs], 0)
                res[k] = (float(point), *map(float, np.percentile(boot, [2.5, 97.5])))
            res.update(bootstrap([(cms[a], cms[b]) for a, b in pairs], counts))
            boot_rows.append({'group': pattern, 'A': a_cfg, 'B': b_cfg, 'n_pairs': len(pairs), **res})
            cells = ' '.join(f"{k} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}"
                             for k, (m, lo, hi) in res.items())
            print(f"BOOT {'/'.join(pattern.split('/')[-2:])[:34]:34s} {a_cfg:22s} vs {b_cfg:22s} {cells}", flush=True)
        save_state_results(out, fitted, rows, boot_rows)  # after each detector, so a later failure loses nothing
        del det, cms, cats, boot_memo

    save_state_results(out, fitted, rows, boot_rows)
    print_state_summary(fitted, rows)


def save_state_results(out, fitted, rows, boot_rows):
    (out / 'weights.json').write_text(json.dumps(
        [{'group': g, 'grader': l, 'rule': ru, **f} for (g, l, ru), f in fitted.items()], indent=2, default=float))
    (out / 'results_test.json').write_text(json.dumps(rows, indent=2, default=float))
    (out / 'bootstrap.json').write_text(json.dumps(boot_rows, indent=2))


def print_state_summary(fitted, rows):
    by = defaultdict(list)
    for r in rows:
        by[(r['group'], r['config'])].append(r)
    print('\n=== per-state fusion, test split (mean ± std over detector x grader seeds)')
    print(f"{'detector':34s} {'configuration':24s}" + ''.join(f'{k:>15s}' for k in KEYS[:-1] + AP_KEYS))
    for (g, cfg), rs in by.items():
        print(f"{'/'.join(g.split('/')[-2:])[:34]:34s} {cfg:24s}"
              + ''.join(f"{np.mean([r[k] for r in rs]):8.3f}±{np.std([r[k] for r in rs]):5.3f}" for k in KEYS[:-1] + AP_KEYS))
    print('\n=== fitted per-state weights (DS0..DS4; 1 = detector, 0 = grader)')
    for (g, l, ru), f in fitted.items():
        print(f"{'/'.join(g.split('/')[-2:])[:34]:34s} {l:8s} {ru:7s} {f['w']}")


KEYS = ['mAP50', 'F1', 'top1', 'MAOE', 'exact', 'matched']
AP_KEYS = [f'AP_DS{rk}' for rk in range(5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=RUNS)
    ap.add_argument('--data', default=ROOT / 'data' / 'toral.yaml')
    ap.add_argument('--split', default='test')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.1)
    ap.add_argument('--no_augment', dest='augment', action='store_false')
    ap.add_argument('--grader_seeds', nargs='+', type=int, default=list(GRADER_SEEDS))
    ap.add_argument('--boot', type=int, default=2000, help='bootstrap resamples')
    ap.add_argument('--no_baselines', action='store_true', help='skip the published ordinal methods')
    ap.add_argument('--select', action='store_true',
                    help="choose the TORAL setting on the validation images first (see the docstring)")
    ap.add_argument('--use_selection', action='store_true',
                    help='use the TORAL setting stored by an earlier --select run (two_stage/selection.json)')
    ap.add_argument('--out', default='two_stage', help='output folder (under the repository)')
    ap.add_argument('--fusion_weights', nargs='+', type=float, default=None,
                    help='run only the fusion-weight sweep over these w (0 = grader, 1 = detector)')
    ap.add_argument('--per_state', action='store_true',
                    help='run only the per-state fusion: one weight per damage state fitted on validation images')
    ap.add_argument('--fit_seeds', nargs='+', type=int, default=[0],
                    help='grader seeds used to fit the per-state weights (all detector seeds are used)')
    ap.add_argument('--state_grid', type=int, default=9, help='grid points in [0, 1] for each per-state weight')
    ap.add_argument('--state_passes', type=int, default=3, help='coordinate-ascent passes over the 5 states')
    ap.add_argument('--maoe_tol', type=float, default=0.0,
                    help='allowed rise in validation MAOE over the uniform w = 0.5 fusion while fitting')
    ap.add_argument('--boot_map', type=int, default=1000, help='bootstrap resamples for the per-state fusion')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = [torch.load(co.OUT / f'feats_dinov2_{s}.pt') for s in co.SPLITS]
    backbone = co.load_backbone('dinov2', device)
    if args.fusion_weights:
        weight_sweep(args, data, backbone, device)
        return
    if args.per_state:
        per_state_fusion(args, data, backbone, device)
        return
    grader_specs = GRADERS
    if args.select:
        chosen = select_setting(args, data, backbone, device)
        grader_specs = [(label, chosen[rule] if label == 'toral' else m, rule) for label, m, rule in GRADERS]
        print(f'\nTest evaluation uses toral = {chosen} (chosen on validation images)', flush=True)
    elif args.use_selection:
        chosen = json.loads((ROOT / 'two_stage' / 'selection.json').read_text())['chosen']
        grader_specs = [(label, chosen[rule] if label == 'toral' else m, rule) for label, m, rule in GRADERS]
        print(f'\nTest evaluation uses toral = {chosen} (from two_stage/selection.json)', flush=True)
    graders = {(label, rule, s): make_grader(m, rule, s, data, device)
               for label, m, rule in grader_specs for s in args.grader_seeds}
    baselines = {} if args.no_baselines else {
        (label, rule, s): make_grader(m, rule, s, data, device)
        for label, m, rule in BASELINES for s in args.grader_seeds}

    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    rows, cms = [], {}  # cms[(group, run, config, grader seed)] = per-image confusion matrices
    rows_unseen, image_names, seen = [], None, None
    for pattern in args.runs:
        for run in sorted(glob.glob(str(ROOT / pattern))):
            weights = next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None)
            if weights is None:
                print(f'no best.pt in {run}')
                continue
            v, records = detect(weights, backbone, args, device)
            # Validators order images differently (YOLO groups them by aspect ratio); a fixed order lets
            # the paired bootstrap and the unseen-building subset line up across runs. Scores do not
            # depend on the order.
            records.sort(key=lambda r: r['im_file'])
            # Self-check: each kept box's stored scores must give back its factorized confidence
            errs = [(r['pred']['conf'] - (1 - (1 - r['scores']).prod(1))).abs().max().item()
                    for r in records if len(r['pred']['cls'])]
            print(f"CHECK {Path(run).name}: {sum(len(r['pred']['cls']) for r in records)} boxes, "
                  f"score-recovery max error {max(errs, default=0):.2e} (should be ~0)", flush=True)
            base = {'group': pattern, 'run': Path(run).name}
            configs = [('detector max (paper rule)', None, detector_assign('max'), args.conf),
                       ('detector factor', None, detector_assign('factor'), None)]
            for (label, rule, s), grade in graders.items():
                for source in SOURCES:
                    for conf_mode in CONF_MODES:
                        configs.append((f'{label} {source} {rule} [{conf_mode}]', s,
                                        fused_assign(grade, source, rule, conf_mode), None))
            for (label, rule, s), grade in baselines.items():
                for source in ('grader', 'geo'):
                    configs.append((f'{label} {source} {rule} [product]', s,
                                    fused_assign(grade, source, rule, 'product'), None))
            names = [r['im_file'] for r in records]
            if image_names is None:
                image_names = names
                train_names = [p.name for p in (co.DATA / 'train' / 'images').iterdir()]
                seen = co.seen_mask(names, train_names)
                print(f'LEAKAGE {seen.sum()} of {len(seen)} test images share a building or camera point '
                      f'with a training image', flush=True)
            assert names == image_names, 'test images are not in the same order across runs'
            unseen_records = [r for r, sn in zip(records, seen) if not sn]
            for cfg, s, assign, min_conf in configs:
                r, cms[(pattern, Path(run).name, cfg, s)] = score(v, records, assign, min_conf)
                rows.append({**base, 'config': cfg, 'grader_seed': s, **r})
                print(f"{Path(run).name:55s} {cfg:38s} seed {s} " + fmt(r), flush=True)
                if cfg in UNSEEN_CONFIGS:
                    ru, _ = score(v, unseen_records, assign, min_conf)
                    rows_unseen.append({**base, 'config': cfg, 'grader_seed': s, **ru})
    (out / 'results.json').write_text(json.dumps(rows, indent=2, default=float))
    # Summed matched-box confusion matrices [5, 5] (rows = predicted, DS0..DS4) per run, configuration and
    # grader seed, for the figures (error-distance histograms, normalized confusion matrices)
    np.savez_compressed(out / 'confusion.npz', **{' | '.join(map(str, k)): v.sum(0) for k, v in cms.items()})
    if seen is not None:
        (out / 'unseen_images.txt').write_text('\n'.join(n for n, sn in zip(image_names, seen) if not sn))

    by = defaultdict(list)
    for r in rows:
        by[(r['group'], r['config'])].append(r)

    def table(title, keys, width, by=by):
        print(f'\n=== {title}')
        print(f"{'detector':40s} {'configuration':38s}" + ''.join(f'{k:>{width}s}' for k in keys))
        for (group, cfg), rs in by.items():
            cells = [f"{np.nanmean([r[k] for r in rs]):7.2f} ± {np.nanstd([r[k] for r in rs]):4.2f}" for k in keys]
            print(f"{'/'.join(group.split('/')[-2:])[:40]:40s} {cfg:38s}" + ''.join(f'{c:>{width}s}' for c in cells)
                  + f'  (n={len(rs)})')

    print('\nChecks: "detector max (paper rule)" should match aggregate_results.py for RT-DETR-L '
          '(43.26 mAP, 90.17 Top-1, 0.60 MAOE; YOLO differs because its paper rule allows several labels '
          'per box); "detector factor" should match confidence_test.py (RT-DETR 38.18, YOLO 41.90).')
    table('two-stage, test split (mean ± std over detector seeds x grader seeds)', KEYS, 16)
    table('per-damage-state AP@0.5 (%)', AP_KEYS, 15)
    by_unseen = defaultdict(list)
    for r in rows_unseen:
        by_unseen[(r['group'], r['config'])].append(r)
    table(f'unseen buildings only: {int((~seen).sum())} test images whose building and camera point are not '
          'in train', KEYS, 16, by=by_unseen)
    (out / 'results_unseen.json').write_text(json.dumps(rows_unseen, indent=2, default=float))

    # Paired bootstrap over test images. All runs share the test split in the same order.
    n_images = {len(c) for c in cms.values()}
    assert len(n_images) == 1, f'runs disagree on the number of test images: {n_images}'
    n = n_images.pop()
    rng = np.random.default_rng(0)
    m = int((~seen).sum())
    subsets = {'all': (np.arange(n), rng.multinomial(n, np.full(n, 1 / n), size=args.boot)),
               'unseen': (np.flatnonzero(~seen), rng.multinomial(m, np.full(m, 1 / m), size=args.boot))}
    print(f'\n=== paired bootstrap over test images ({args.boot} resamples): difference A - B, '
          'mean over seeds [95% CI]; * = CI excludes 0. Lower MAOE is better; higher Top-1 and exact are better.')
    print('Rows marked "unseen" use only test images whose building and camera point are not in train.')
    print(f"{'detector':40s} {'A':42s} {'B':30s}" + ''.join(f'{k:>24s}' for k in BOOT_KEYS))
    boot_rows = []
    comparisons = COMPARISONS + [(f'toral {src} argmax [product]', f'{label} {src} {rule} [product]')
                                 for src in ('geo', 'grader') for label, _, rule in BASELINES]
    for pattern, (subset, (keep, weights)) in [(p, sub) for p in args.runs for sub in subsets.items()]:
        for a_cfg, b_cfg in comparisons:
            pairs = []
            for (g, run, cfg, s), a in cms.items():
                if g != pattern or cfg != a_cfg:
                    continue
                b = cms.get((g, run, b_cfg, None if b_cfg.startswith('detector') else s))
                if b is not None:
                    pairs.append((a[keep], b[keep]))
            if not pairs:
                continue
            res = bootstrap(pairs, weights)
            boot_rows.append({'group': pattern, 'subset': subset, 'A': a_cfg, 'B': b_cfg, 'n_pairs': len(pairs), **res})
            cells = [f"{m:+7.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}"
                     if k == 'MAOE' else f"{m:+6.2f} [{lo:+.2f}, {hi:+.2f}]{'*' if lo > 0 or hi < 0 else ' '}"
                     for k, (m, lo, hi) in res.items()]
            a_label = a_cfg if subset == 'all' else f'{a_cfg} | unseen'
            print(f"{'/'.join(pattern.split('/')[-2:])[:40]:40s} {a_label:42s} {b_cfg:30s}"
                  + ''.join(f'{c:>24s}' for c in cells) + f'  (n={len(pairs)})')
    (out / 'bootstrap.json').write_text(json.dumps(boot_rows, indent=2))


def fmt(r):
    return (f"mAP50 {r['mAP50']:6.2f}  F1 {r['F1']:6.2f}  Top-1 {r['top1']:6.2f}  MAOE {r['MAOE']:.3f}  "
            f"exact {r['exact']:6.2f}  matched {r['matched']}  AP DS0-4 "
            + ' '.join(f"{r[k]:5.1f}" for k in AP_KEYS))


if __name__ == '__main__':
    main()
