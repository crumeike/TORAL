"""Crop-level ordinal damage grading with frozen foundation-model features.

Separates damage grading from detection: every ground-truth building box is cropped and
embedded with a frozen backbone (DINOv2 ViT-L/14 or CLIP ViT-L/14), and a small head is
trained on the embeddings with each loss in toral/ordinal_aux.py, plus regression and CORAL.
Because the head is a softmax classifier, the ordinal losses act on competing class
probabilities, unlike the sigmoid heads inside YOLO and RT-DETR.

    python tools/crop_ordinal.py download             # fetch both backbones into $HF_HOME (needs internet)
    python tools/crop_ordinal.py extract              # crops -> crops/feats_<backbone>_<split>.pt
    python tools/crop_ordinal.py zeroshot             # CLIP zero-shot grading (no training)
    python tools/crop_ordinal.py train                # all methods x backbones x seeds -> crops/results.csv
    python tools/crop_ordinal.py all                  # extract, zeroshot, train
    python tools/crop_ordinal.py leakage              # building-overlap test (see leakage())
    python tools/crop_ordinal.py penalty              # Gaussian targets vs ordinal penalties (see penalty())
    python tools/crop_ordinal.py towns                # leave-one-town-out generalization (see towns())

Metrics on the test crops (damage rank DS0..DS4):
    exact accuracy, Ordinal Top-1 (|pred - true| <= 1), MAOE (mean |pred - true|),
    macro MAOE (MAOE averaged over true classes, so DS0 does not dominate),
    quadratic weighted kappa (QWK), macro F1.
Each method is decoded two ways: argmax (best for exact accuracy) and the median of the predicted
distribution (minimizes the expected |error|, so suits MAOE). For each, the epoch is chosen by
validation MAOE. Mean ± std over seeds, and a paired bootstrap of the test MAOE difference of each
method and rule against cross-entropy with argmax.

    python tools/crop_ordinal.py train                # reuses crops/feats_*.pt; no re-extraction
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toral.classes import CLASS_NAMES_ORDINAL, MODEL_TO_RANK, RANK_TO_MODEL
from toral.ordinal_aux import ordinal_aux_loss, truncated_gaussian_targets

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'TORAL'
OUT = ROOT / 'crops'
SPLITS = ('train', 'valid', 'test')
BACKBONES = {'dinov2': 'facebook/dinov2-large', 'clip': 'openai/clip-vit-large-patch14'}
CONTEXT = 1.1  # square crop side = CONTEXT * max(box w, box h)

# (name, loss, options). 'toral' etc. are toral/ordinal_aux.py losses on the 5 logits.
METHODS = [
    ('ce', 'ce', {}),
    ('ls', 'ls', {'eps': 0.1}),
    ('reg', 'reg', {}),
    ('coral', 'coral', {}),
    ('sord', 'sord', {}),
    ('mv', 'mv', {}),
    ('cum', 'cum', {}),
    ('emd', 'emd', {}),
    ('toral_psi0.5_K1_mu0', 'toral', {'sigma': 0.5, 'k_neighbors': 1, 'mu': 0.0}),
    ('toral_psi0.5_K1_mu0.5', 'toral', {'sigma': 0.5, 'k_neighbors': 1, 'mu': 0.5}),
    ('toral_psi1_K1_mu0.5', 'toral', {'sigma': 1.0, 'k_neighbors': 1, 'mu': 0.5}),
    ('toral_psi1_K4_mu0.5', 'toral', {'sigma': 1.0, 'k_neighbors': 4, 'mu': 0.5}),
    ('toral_psi0.5_K4_mu1', 'toral', {'sigma': 0.5, 'k_neighbors': 4, 'mu': 1.0}),
    # Latent severity with ordered cut-points (cumulative link): fixed sigma, learned sigma, and
    # learned sigma trained with TORAL's truncated Gaussian targets instead of the one-hot likelihood
    ('olr', 'olr', {}),
    ('latent', 'latent', {}),
    ('latent_toral_psi0.5_K1', 'latent_toral', {'sigma': 0.5, 'k_neighbors': 1}),
    ('latent_toral_psi1_K4', 'latent_toral', {'sigma': 1.0, 'k_neighbors': 4}),
]
SEEDS = (0, 1, 2, 3, 4)
ZS_PROMPTS = [
    'a photo of an undamaged house',
    'a photo of a house with slight damage, such as a few missing shingles',
    'a photo of a house with moderate damage to the roof',
    'a photo of a house with extensive damage, with large parts of the roof or walls destroyed',
    'a photo of a completely destroyed house',
]


# ---------------------------------------------------------------- crops and features

def square_box(x1, y1, x2, y2):
    """Square crop window centred on a box: side = CONTEXT * longer side, at least 16 px."""
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(CONTEXT * max(x2 - x1, y2 - y1), 16) / 2
    return cx - half, cy - half, cx + half, cy + half


def crop(image, xyxy):
    """224 x 224 crop of a PIL image around a box (pixel xyxy); outside the image is black."""
    from PIL import Image
    return image.crop(tuple(round(v) for v in square_box(*xyxy))).resize((224, 224), Image.BICUBIC)


def boxes(split):
    """(image path, damage rank, x1, y1, x2, y2 in pixels) for every labelled box."""
    from PIL import Image
    out = []
    for lab in sorted((DATA / split / 'labels').glob('*.txt')):
        img = next((DATA / split / 'images').glob(lab.stem + '.*'))
        W, H = Image.open(img).size
        for line in lab.read_text().split('\n'):
            if not line.strip():
                continue
            c, x, y, w, h = line.split()[:5]
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            out.append((img, MODEL_TO_RANK[int(c)], x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return out


def load_backbone(name, device):
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    if name == 'clip':
        model, proc = CLIPModel.from_pretrained(BACKBONES[name]), CLIPProcessor.from_pretrained(BACKBONES[name])
    else:
        model, proc = AutoModel.from_pretrained(BACKBONES[name]), AutoImageProcessor.from_pretrained(BACKBONES[name])
    return model.to(device).eval().half() if device == 'cuda' else model.eval(), proc


@torch.no_grad()
def embed(model, proc, name, images, device):
    pix = proc(images=images, return_tensors='pt')['pixel_values'].to(device, next(model.parameters()).dtype)
    if name == 'clip':
        # Written out: get_image_features' return type differs across transformers versions
        return F.normalize(model.visual_projection(model.vision_model(pixel_values=pix).pooler_output).float(), dim=1)
    h = model(pixel_values=pix).last_hidden_state.float()
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)  # CLS + mean patch token (DINOv2 linear-probe recipe)


def extract(args):
    from PIL import Image
    OUT.mkdir(exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for name in args.backbones:
        model, proc = load_backbone(name, device)
        for split in SPLITS:
            items, feats, cache = boxes(split), [], {}
            for i in range(0, len(items), args.batch):
                crops = []
                for img, _, *xyxy in items[i:i + args.batch]:
                    if img not in cache:
                        cache.clear()
                        cache[img] = Image.open(img).convert('RGB')
                    crops.append(crop(cache[img], xyxy))
                feats.append(embed(model, proc, name, crops, device).cpu())
            y = torch.tensor([r for _, r, *_ in items])
            torch.save({'x': torch.cat(feats), 'y': y, 'images': [str(p.name) for p, *_ in items]},
                       OUT / f'feats_{name}_{split}.pt')
            print(f'{name} {split}: {len(y)} crops, dim {feats[0].shape[1]}, per class {torch.bincount(y, minlength=5).tolist()}')
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- metrics

def metrics(pred, true, n=5):
    pred, true = np.asarray(pred), np.asarray(true)
    err = np.abs(pred - true)
    cm = np.zeros((n, n))
    np.add.at(cm, (true, pred), 1)
    w = (np.arange(n)[:, None] - np.arange(n)[None]) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    tp, fp, fn = np.diag(cm), cm.sum(0) - np.diag(cm), cm.sum(1) - np.diag(cm)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0)
    return {
        'exact': (err == 0).mean() * 100,
        'top1': (err <= 1).mean() * 100,
        'maoe': err.mean(),
        'macro_maoe': np.mean([err[true == k].mean() for k in range(n) if (true == k).any()]),
        'qwk': 1 - (w * cm).sum() / (w * expected).sum(),
        'macro_f1': f1.mean() * 100,
    }


# ---------------------------------------------------------------- heads and losses

class Head(nn.Module):
    def __init__(self, d, out, hidden=512, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


class CoralHead(nn.Module):
    """CORAL (Cao et al., 2020): one shared score, K-1 thresholds -> logits of P(rank > k)."""

    def __init__(self, d, n=5):
        super().__init__()
        self.body = Head(d, 1)
        # Cut-points start 1 apart (1.5, 0.5, -0.5, -1.5). With the reference code's near-equal
        # init they barely move while the shared score grows, so the 4 thresholds act as one.
        self.bias = nn.Parameter(torch.arange(n - 1, 0, -1).float() - n / 2)

    def forward(self, x):
        return self.body(x) + self.bias


class LatentHead(nn.Module):
    """Latent severity s with its own uncertainty sigma and ordered cut-points theta_0 < ... < theta_3:

        P(rank <= k | x) = sigmoid((theta_k - s(x)) / sigma(x))      (cumulative-link / ordered logit)

    The class distribution is ordered and unimodal by construction. sigma(x) is learned per
    building (wide for ambiguous buildings, narrow for clear ones); learn_sigma=False fixes it at 1
    (the ordered logit model).
    """

    def __init__(self, d, n=5, learn_sigma=True):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.body = Head(d, 2 if learn_sigma else 1)
        self.theta0 = nn.Parameter(torch.tensor(-(n - 2) / 2))
        self.gaps = nn.Parameter(torch.full((n - 2,), 0.5413))  # softplus(0.5413) = 1: cut-points 1 apart

    def forward(self, x):
        out = self.body(x)
        s = out[:, :1]
        sigma = F.softplus(out[:, 1:2]) + 0.05 if self.learn_sigma else torch.ones_like(s)
        theta = torch.cat([self.theta0.view(1), self.theta0 + torch.cumsum(F.softplus(self.gaps), 0)])
        cdf = torch.sigmoid((theta - s) / sigma)                           # [N, n-1]: P(rank <= k)
        cdf = torch.cat([torch.zeros_like(s), cdf, torch.ones_like(s)], 1)
        return (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)                 # [N, n] probabilities


def to_model_logits(rank_logits):
    """Rank-ordered logits [N, 5] -> model class order, as toral/ordinal_aux.py expects."""
    return rank_logits[:, torch.argsort(torch.tensor(RANK_TO_MODEL))]


def make_head(loss, d):
    if loss == 'coral':
        return CoralHead(d)
    if loss in ('latent', 'latent_toral', 'olr'):
        return LatentHead(d, learn_sigma=loss != 'olr')
    return Head(d, 1 if loss == 'reg' else 5)


def loss_fn(loss, out, y, opts):
    if loss == 'reg':
        return F.smooth_l1_loss(out.squeeze(1), y.float())
    if loss == 'coral':
        return F.binary_cross_entropy_with_logits(out, (y[:, None] > torch.arange(4, device=y.device)).float())
    if loss in ('latent', 'olr'):
        return F.nll_loss(out.log(), y)
    if loss == 'latent_toral':
        q = truncated_gaussian_targets(y, opts.get('sigma', 0.5), opts.get('k_neighbors', 1))
        return -(q * out.log()).sum(1).mean()
    true_model = torch.tensor(RANK_TO_MODEL, device=y.device)[y]
    return ordinal_aux_loss(to_model_logits(out), true_model, loss, **opts).mean()


def probabilities(loss, out):
    """Class distribution over ranks [N, 5]; None for regression."""
    if loss == 'reg':
        return None
    if loss == 'coral':
        gt = torch.sigmoid(out)                                            # P(rank > k), k = 0..3
        ones, zeros = torch.ones_like(gt[:, :1]), torch.zeros_like(gt[:, :1])
        return (torch.cat([ones, gt], 1) - torch.cat([gt, zeros], 1)).clamp_min(0)
    if loss in ('latent', 'latent_toral', 'olr'):
        return out
    return out.softmax(1)


RULES = ('argmax', 'median')


def decide(loss, out):
    """{rule: predicted rank}. argmax maximizes exact accuracy; the median minimizes expected |error|."""
    if loss == 'reg':
        r = out.squeeze(1).round().clamp(0, 4).long()
        return {rule: r for rule in RULES}
    if loss == 'coral':  # CORAL's own rule: count of P(rank > k) > 0.5
        r = (torch.sigmoid(out) > 0.5).sum(1)
        return {rule: r for rule in RULES}
    p = probabilities(loss, out)
    return {'argmax': p.argmax(1), 'median': (p.cumsum(1) < 0.5).sum(1).clamp(max=4)}


def param_groups(head, wd):
    """No weight decay on biases, LayerNorm and cut-points (decay pulls thresholds together)."""
    decay = [p for p in head.parameters() if p.ndim >= 2]
    no_decay = [p for p in head.parameters() if p.ndim < 2]
    return [{'params': decay, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}]


def fit(loss, opts, data, seed, epochs, lr, wd, device):
    """Train one head. Returns {rule: test predictions} at the epoch with the best validation MAOE
    for that rule, the test probabilities at the best argmax epoch, and {rule: best validation MAOE}."""
    torch.manual_seed(seed)
    (xtr, ytr), (xva, yva), (xte, yte) = [(d['x'].to(device), d['y'].to(device)) for d in data]
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva, xte = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
    head = make_head(loss, xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(param_groups(head, wd), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator(device='cpu').manual_seed(seed)
    best = {rule: (float('inf'), None) for rule in RULES}
    probs = None
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(ytr), generator=g).split(256):
            opt.zero_grad()
            loss_fn(loss, head(xtr[idx]), ytr[idx], opts).backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            va, out_te = decide(loss, head(xva)), head(xte)
            te = decide(loss, out_te)
            for rule in RULES:
                v = (va[rule] - yva).abs().float().mean().item()
                if v < best[rule][0]:
                    best[rule] = (v, te[rule].cpu().numpy())
                    if rule == 'argmax':
                        p = probabilities(loss, out_te)
                        probs = None if p is None else p.cpu().numpy()
    return {rule: best[rule][1] for rule in RULES}, probs, {rule: best[rule][0] for rule in RULES}


def train_grader(loss, opts, data, seed, rule, epochs=60, lr=1e-3, wd=0.05, device='cpu'):
    """Train one head on (train, valid) features; return (head at the best validation-MAOE epoch
    for `rule`, feature mean, feature std)."""
    import copy
    torch.manual_seed(seed)
    (xtr, ytr), (xva, yva) = [(d['x'].to(device), d['y'].to(device)) for d in data[:2]]
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mean) / std, (xva - mean) / std
    head = make_head(loss, xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(param_groups(head, wd), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator(device='cpu').manual_seed(seed)
    best, best_state = float('inf'), None
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(ytr), generator=g).split(256):
            opt.zero_grad()
            loss_fn(loss, head(xtr[idx]), ytr[idx], opts).backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            v = (decide(loss, head(xva))[rule] - yva).abs().float().mean().item()
        if v < best:
            best, best_state = v, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head.eval(), mean, std


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows, preds, probs = [], {}, {}
    for bb in args.backbones:
        data = [torch.load(OUT / f'feats_{bb}_{s}.pt') for s in SPLITS]
        yte = data[2]['y'].numpy()
        np.save(OUT / f'test_labels_{bb}.npy', yte)
        for name, loss, opts in METHODS:
            if args.methods and name not in args.methods:
                continue
            for seed in args.seeds:
                by_rule, p, val = fit(loss, opts, data, seed, args.epochs, args.lr, args.wd, device)
                if p is not None:
                    probs[f'{bb}|{name}|{seed}'] = p
                for rule, pred in by_rule.items():
                    preds[(bb, name, rule, seed)] = pred
                    rows.append({'backbone': bb, 'method': name, 'rule': rule, 'seed': seed,
                                 'val_maoe': val[rule], **metrics(pred, yte)})
            print_table([r for r in rows if r['backbone'] == bb and r['method'] == name], header=False)
    with open(OUT / 'results.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez(OUT / 'test_predictions.npz', **{'|'.join(map(str, k)): v for k, v in preds.items()})
    np.savez(OUT / 'test_probabilities.npz', **probs)
    for bb in args.backbones:
        y = np.load(OUT / f'test_labels_{bb}.npy')
        for rule in RULES:
            print(f'\n=== {bb}, {rule} rule (test, mean ± std over seeds {list(args.seeds)})')
            print_table([r for r in rows if r['backbone'] == bb and r['rule'] == rule])
        bootstrap_vs_ce(bb, preds, y, args.seeds)
        select_on_validation(rows, bb)


def select_on_validation(rows, bb):
    """Which TORAL setting validation MAOE picks (test results play no part in the choice)."""
    for rule in RULES:
        sel = defaultdict(list)
        for r in rows:
            if r['backbone'] == bb and r['rule'] == rule and r['method'].startswith('toral_'):
                sel[r['method']].append(r)
        if not sel:
            continue
        ranked = sorted(sel, key=lambda m: np.mean([r['val_maoe'] for r in sel[m]]))
        print(f'\n{bb}, {rule}: TORAL settings ranked by validation MAOE (chosen = first)')
        for m in ranked:
            rs = sel[m]
            print(f"  {m:28s} val MAOE {np.mean([r['val_maoe'] for r in rs]):.4f}   "
                  f"test MAOE {np.mean([r['maoe'] for r in rs]):.4f}")


KEYS = [('exact', '{:.2f}'), ('top1', '{:.2f}'), ('maoe', '{:.3f}'), ('macro_maoe', '{:.3f}'), ('qwk', '{:.3f}'), ('macro_f1', '{:.2f}')]


def print_table(rows, header=True):
    if header:
        print(f"{'method':32s}" + ''.join(f'{k:>17s}' for k, _ in KEYS))
    by = defaultdict(list)
    for r in rows:
        by[(r['backbone'], r['method'], r['rule'])].append(r)
    for (bb, m, rule), rs in by.items():
        cells = [f"{fmt.format(np.mean([r[k] for r in rs]))} ± {fmt.format(np.std([r[k] for r in rs]))}" for k, fmt in KEYS]
        label = m if header else f'{bb} {m} [{rule}]'
        print(f'{label:32s}' + ''.join(f'{c:>17s}' for c in cells), flush=True)


def bootstrap_vs_ce(bb, preds, y, seeds, n_boot=10000):
    """Paired bootstrap over test crops of MAOE(method, rule) - MAOE(ce, argmax), errors averaged over seeds."""
    if (bb, 'ce', 'argmax', seeds[0]) not in preds:
        return
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    err = lambda m, rule: np.mean([np.abs(preds[(bb, m, rule, s)] - y) for s in seeds], 0)
    for ce_rule in RULES:
        base = err('ce', ce_rule)
        print(f'\n{bb}: MAOE difference vs ce [{ce_rule}] (negative = better), 95% bootstrap CI over {len(y)} test crops')
        for m, rule in sorted({(m, r) for b, m, r, _ in preds if b == bb} - {('ce', ce_rule)}):
            d = err(m, rule) - base
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            flag = '  *' if hi < 0 or lo > 0 else ''
            print(f'  {m + " [" + rule + "]":34s} {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]{flag}')


# ---------------------------------------------------------------- penalty ablation

# Kept out of METHODS so that the ablation cannot change which TORAL setting validation picks.
# K = 0 means one-hot targets, i.e. cross-entropy plus the penalty.
PENALTY_METHODS = [
    ('ce', 'ce', {}),
    ('gauss_psi1_K4', 'toral', {'sigma': 1.0, 'k_neighbors': 4, 'mu': 0.0}),
    ('mu0.5', 'toral', {'k_neighbors': 0, 'mu': 0.5}),
    ('gauss_psi1_K4+mu0.5', 'toral', {'sigma': 1.0, 'k_neighbors': 4, 'mu': 0.5}),  # = toral_psi1_K4_mu0.5
    ('lam0.05', 'toral', {'k_neighbors': 0, 'lam': 0.05}),
    ('lam0.1', 'toral', {'k_neighbors': 0, 'lam': 0.1}),
    ('lam0.2', 'toral', {'k_neighbors': 0, 'lam': 0.2}),
]
PENALTY_MAIN = 'gauss_psi1_K4+mu0.5'


def penalty(args):
    """What do the Gaussian targets and the ordinal penalties each contribute to the grader?

    Cross-entropy, Gaussian targets alone, the additive penalty mu * SmoothL1(c_hat - c) alone, both
    (the main TORAL setting), and the original multiplicative penalty 1 + lam * |c_hat - c| alone at
    the paper's lambdas. Writes crops/penalty_<backbone>.csv; results.csv is left as it is.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for bb in args.backbones:
        data = [torch.load(OUT / f'feats_{bb}_{s}.pt') for s in SPLITS]
        y = data[2]['y'].numpy()
        rows, preds = [], {}
        for name, loss, opts in PENALTY_METHODS:
            for seed in args.seeds:
                by_rule, _, val = fit(loss, opts, data, seed, args.epochs, args.lr, args.wd, device)
                for rule, pred in by_rule.items():
                    preds[(bb, name, rule, seed)] = pred
                    rows.append({'backbone': bb, 'method': name, 'rule': rule, 'seed': seed,
                                 'val_maoe': val[rule], **metrics(pred, y)})
        for rule in RULES:
            print(f'\n=== penalty ablation: {bb}, {rule} rule (test, mean ± std over seeds {list(args.seeds)})')
            print_table([r for r in rows if r['backbone'] == bb and r['rule'] == rule])
        bootstrap_vs_ce(bb, preds, y, args.seeds)
        idx = np.random.default_rng(0).integers(0, len(y), (10000, len(y)))
        err = lambda m, rule: np.mean([np.abs(preds[(bb, m, rule, s)] - y) for s in args.seeds], 0)
        print(f'\n{bb}: MAOE difference, {PENALTY_MAIN} - each part alone, same rule (negative = combination better), 95% bootstrap CI')
        for rule in RULES:
            for m in [m for m, *_ in PENALTY_METHODS if m not in ('ce', PENALTY_MAIN)]:
                d = err(PENALTY_MAIN, rule) - err(m, rule)
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                print(f"  vs {m + ' [' + rule + ']':31s} {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]{'  *' if hi < 0 or lo > 0 else ''}")
        with open(OUT / f'penalty_{bb}.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


# ---------------------------------------------------------------- target-width sweep

# The detector grid (psi at K = 1, then K at psi = 0.5), with the expected-rank term off so that only
# the Gaussian targets vary. Kept out of METHODS so that it cannot change which setting validation picks.
SWEEP_METHODS = [('ce', 'ce', {})] + \
    [(f'psi{p}_K1', 'toral', {'sigma': p, 'k_neighbors': 1, 'mu': 0.0}) for p in (0.1, 0.3, 0.5, 1.0, 2.0)] + \
    [(f'psi0.5_K{k}', 'toral', {'sigma': 0.5, 'k_neighbors': k, 'mu': 0.0}) for k in (2, 4)]


def sweep(args):
    """Sensitivity of the grader to the target width psi and truncation radius K, on the grid used inside
    the detectors. Writes crops/sweep_<backbone>.csv."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for bb in args.backbones:
        data = [torch.load(OUT / f'feats_{bb}_{s}.pt') for s in SPLITS]
        y = data[2]['y'].numpy()
        rows = []
        for name, loss, opts in SWEEP_METHODS:
            for seed in args.seeds:
                by_rule, _, val = fit(loss, opts, data, seed, args.epochs, args.lr, args.wd, device)
                for rule, pred in by_rule.items():
                    rows.append({'backbone': bb, 'method': name, 'rule': rule, 'seed': seed,
                                 'val_maoe': val[rule], **metrics(pred, y)})
        for rule in RULES:
            print(f'\n=== target-width sweep: {bb}, {rule} rule (test, mean ± std over seeds {list(args.seeds)})')
            print_table([r for r in rows if r['backbone'] == bb and r['rule'] == rule])
        with open(OUT / f'sweep_{bb}.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


# ---------------------------------------------------------------- leakage

def building_keys(name):
    """Image file name -> (building key, camera-point key). Names look like
    Mayfield5_74799_81769_vPoint_135741_centroid_74799_png.rf.<hash>.jpg: the centroid id is the
    building, vPoint the camera position; the town is the prefix without its trailing digits."""
    m = re.match(r'(.+?)_(\d+)_(\d+)_vPoint_(\d+)_centroid_(\d+)', Path(name).name)
    if m is None:
        return None, None
    town = re.sub(r'\d+$', '', m.group(1))
    return (town, m.group(5)), (town, m.group(4))


def seen_mask(names, reference_names):
    """True where an image shares its building or camera point with any reference image."""
    ref = {k for n in reference_names for k in building_keys(n) if k is not None}
    return np.array([any(k in ref for k in building_keys(n) if k is not None) for n in names])


LEAK_METHODS = ['ce', 'sord', 'coral', 'latent', 'toral_psi0.5_K1_mu0', 'toral_psi1_K4_mu0.5', 'toral_psi0.5_K4_mu1']


def leakage(args):
    """Do the graders profit from buildings that appear in both train and test?

    The splits are by image, and the same building is often photographed from several camera points,
    so some test buildings also appear in training images. Two checks, with each method:
      A  as split: train as usual; score test crops from images whose building / camera point is
         also in train ("seen") separately from the rest ("unseen").
      B  grouped:  drop every train and valid crop whose image shares a building or camera point with
         a test image, retrain, score the whole test set. No test building is seen in training.
    If TORAL's advantage over the other methods holds on the unseen subset (A) and after the grouped
    re-split (B), building overlap does not explain it.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    methods = [m for m in METHODS if m[0] in (args.methods or LEAK_METHODS)]
    for bb in args.backbones:
        data = [torch.load(OUT / f'feats_{bb}_{s}.pt') for s in SPLITS]
        names = [d['images'] for d in data]
        y = data[2]['y'].numpy()
        seen = seen_mask(names[2], names[0])
        print(f'\n=== {bb}: {seen.sum()} of {len(y)} test crops ({seen.mean() * 100:.1f}%) are in images whose '
              f'building or camera point also appears in train')
        test_names = names[2]
        keep = [~seen_mask(names[i], test_names) for i in (0, 1)]
        grouped = [{k: (v[torch.from_numpy(keep[i])] if torch.is_tensor(v) else v) for k, v in data[i].items()}
                   for i in (0, 1)] + [data[2]]
        print(f'grouped re-split: train {keep[0].sum()} / {len(keep[0])} crops kept, '
              f'valid {keep[1].sum()} / {len(keep[1])} kept')
        rows, preds = [], {}
        for name, loss, opts in methods:
            for seed in args.seeds:
                for split_name, d in (('as split', data), ('grouped', grouped)):
                    by_rule, _, _ = fit(loss, opts, d, seed, args.epochs, args.lr, args.wd, device)
                    for rule, pred in by_rule.items():
                        preds[(split_name, name, rule, seed)] = pred
                        subsets = {'all': slice(None)} if split_name == 'grouped' else \
                            {'all': slice(None), 'seen': seen, 'unseen': ~seen}
                        for sub, idx in subsets.items():
                            rows.append({'backbone': f'{split_name}/{sub}', 'method': name, 'rule': rule,
                                         'seed': seed, **metrics(pred[idx], y[idx])})
        for rule in RULES:
            for tag in ('as split/all', 'as split/seen', 'as split/unseen', 'grouped/all'):
                print(f'\n--- {bb}, {rule}, {tag} (test, mean ± std over seeds)')
                print_table([r for r in rows if r['backbone'] == tag and r['rule'] == rule])
        print(f'\n--- {bb}: MAOE difference, method - ce [same rule] (negative = better), 95% bootstrap CI')
        rng = np.random.default_rng(0)
        for tag, split_name, mask in (('as split, unseen', 'as split', ~seen), ('grouped, all', 'grouped', np.ones_like(seen))):
            yy = y[mask]
            idx = rng.integers(0, len(yy), (10000, len(yy)))
            err = lambda m, rule: np.mean([np.abs(preds[(split_name, m, rule, s)][mask] - yy) for s in args.seeds], 0)
            for rule, ce_rule in (('argmax', 'argmax'), ('median', 'median'), ('argmax', 'median')):
                for m, *_ in methods:
                    if m == 'ce':
                        continue
                    d = err(m, rule) - err('ce', ce_rule)
                    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                    print(f"  {tag:18s} {m + ' [' + rule + ']':34s} vs ce [{ce_rule}] {d.mean():+.4f}  "
                          f"[{lo:+.4f}, {hi:+.4f}]{'  *' if hi < 0 or lo > 0 else ''}")
        with open(OUT / f'leakage_{bb}.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


# ---------------------------------------------------------------- leave one town out

MIN_TOWN_CROPS = 100  # smaller towns (Centertown: 9 crops) are never held out; they stay in training


def town_of(name):
    key = building_keys(name)[0]
    return key[0] if key else 'unknown'


def towns(args):
    """Does the grader work on a town it has never seen?

    All crops of the three splits are pooled. Each town with at least MIN_TOWN_CROPS crops is held out
    in turn: its crops are the test set, and the grader is trained on the other towns (their train and
    test crops; their valid crops choose the epoch). Every crop of a held-out town is thus predicted by
    a grader that saw no image of that town. Reported per town and pooled over all held-out crops,
    with a paired bootstrap against cross-entropy on the pooled crops. Writes crops/towns_<backbone>.csv.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    methods = [m for m in METHODS if m[0] in (args.methods or LEAK_METHODS)]
    for bb in args.backbones:
        data = [torch.load(OUT / f'feats_{bb}_{s}.pt') for s in SPLITS]
        x = torch.cat([d['x'] for d in data])
        y = torch.cat([d['y'] for d in data])
        split = np.concatenate([np.full(len(d['y']), i) for i, d in enumerate(data)])
        town = np.array([town_of(n) for d in data for n in d['images']])
        held = [t for t, c in sorted(zip(*np.unique(town, return_counts=True)), key=lambda tc: -tc[1])
                if c >= MIN_TOWN_CROPS and t != 'unknown']
        print(f'\n=== {bb}: leave one town out over {len(y)} crops; held out in turn: '
              + ', '.join(f'{t} ({(town == t).sum()})' for t in held)
              + f"; always in training: {sorted(set(town) - set(held))}")
        for t in held:
            print(f"  {t:15s} true per DS {torch.bincount(y[torch.from_numpy(town == t)], minlength=5).tolist()}")
        rows, preds = [], {}
        order = np.concatenate([np.flatnonzero(town == t) for t in held])  # pooled crops, town by town
        for t in held:
            te = torch.from_numpy(town == t)
            tr = torch.from_numpy((town != t) & (split != 1))
            va = torch.from_numpy((town != t) & (split == 1))
            d = [{'x': x[m], 'y': y[m]} for m in (tr, va, te)]
            for name, loss, opts in methods:
                for seed in args.seeds:
                    by_rule, _, _ = fit(loss, opts, d, seed, args.epochs, args.lr, args.wd, device)
                    for rule, pred in by_rule.items():
                        preds[(t, name, rule, seed)] = pred
                        rows.append({'backbone': f'{bb}/{t}', 'method': name, 'rule': rule, 'seed': seed,
                                     **metrics(pred, y[te].numpy())})
            print(f'  {t}: done', flush=True)
        yp = y.numpy()[order]
        for name, *_ in methods:
            for rule in RULES:
                for seed in args.seeds:
                    pooled = np.concatenate([preds[(t, name, rule, seed)] for t in held])
                    rows.append({'backbone': f'{bb}/pooled', 'method': name, 'rule': rule, 'seed': seed,
                                 **metrics(pooled, yp)})
        for rule in RULES:
            print(f'\n--- {bb}, {rule}: pooled over all held-out towns ({len(yp)} crops), mean ± std over seeds')
            print_table([r for r in rows if r['backbone'] == f'{bb}/pooled' and r['rule'] == rule])
            print(f'\n--- {bb}, {rule}: MAOE per held-out town (mean over seeds)')
            print(f"{'method':32s}" + ''.join(f'{t[:12]:>13s}' for t in held))
            for name, *_ in methods:
                cells = [np.mean([r['maoe'] for r in rows if r['backbone'] == f'{bb}/{t}'
                                  and r['method'] == name and r['rule'] == rule]) for t in held]
                print(f'{name:32s}' + ''.join(f'{c:13.3f}' for c in cells))
        print(f'\n--- {bb}: pooled MAOE difference vs ce (negative = better), 95% bootstrap CI over held-out crops')
        idx = np.random.default_rng(0).integers(0, len(yp), (10000, len(yp)))
        err = lambda m, rule: np.mean([np.abs(np.concatenate([preds[(t, m, rule, s)] for t in held]) - yp)
                                       for s in args.seeds], 0)
        for rule, ce_rule in (('argmax', 'argmax'), ('median', 'median'), ('argmax', 'median')):
            for name, *_ in methods:
                if name == 'ce':
                    continue
                d = err(name, rule) - err('ce', ce_rule)
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                print(f"  {name + ' [' + rule + ']':34s} vs ce [{ce_rule}] {d.mean():+.4f}  "
                      f"[{lo:+.4f}, {hi:+.4f}]{'  *' if hi < 0 or lo > 0 else ''}")
        with open(OUT / f"towns_{bb}{'_' + args.tag if args.tag else ''}.csv", 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


# ---------------------------------------------------------------- CLIP zero-shot

@torch.no_grad()
def zeroshot(args):
    from transformers import CLIPModel, CLIPProcessor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(BACKBONES['clip']).to(device).eval()
    proc = CLIPProcessor.from_pretrained(BACKBONES['clip'])
    t = proc(text=ZS_PROMPTS, return_tensors='pt', padding=True).to(device)
    text = F.normalize(model.text_projection(model.text_model(**t).pooler_output).float(), dim=1)
    d = torch.load(OUT / 'feats_clip_test.pt')
    logits = 100 * d['x'].to(device) @ text.T
    y = d['y'].numpy()
    argmax = logits.argmax(1).cpu().numpy()
    expected = (logits.softmax(1) * torch.arange(5, device=device)).sum(1).round().long().cpu().numpy()
    res = {'argmax': metrics(argmax, y), 'expected_rank': metrics(expected, y),
           'majority_class': metrics(np.full_like(y, np.bincount(y).argmax()), y)}
    print('\n=== CLIP zero-shot on test crops (prompts in ZS_PROMPTS)')
    print(f"{'rule':24s}" + ''.join(f'{k:>17s}' for k, _ in KEYS))
    for rule, m in res.items():
        print(f'{rule:24s}' + ''.join(f'{fmt.format(m[k]):>17s}' for k, fmt in KEYS))
    (OUT / 'zeroshot.json').write_text(json.dumps({k: {a: float(b) for a, b in v.items()} for k, v in res.items()}, indent=2))


def download(args):
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    CLIPModel.from_pretrained(BACKBONES['clip']), CLIPProcessor.from_pretrained(BACKBONES['clip'])
    AutoModel.from_pretrained(BACKBONES['dinov2']), AutoImageProcessor.from_pretrained(BACKBONES['dinov2'])
    print('downloaded', list(BACKBONES.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['download', 'extract', 'zeroshot', 'train', 'all', 'leakage', 'penalty', 'towns', 'sweep'])
    ap.add_argument('--backbones', nargs='+', default=list(BACKBONES), choices=list(BACKBONES))
    ap.add_argument('--methods', nargs='*', default=None, help='subset of method names (default: all)')
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=64, help='crops per forward pass in extract')
    ap.add_argument('--tag', default='', help='suffix for the towns output file (keeps earlier results)')
    args = ap.parse_args()
    steps = {'download': [download], 'extract': [extract], 'zeroshot': [zeroshot], 'train': [train],
             'all': [extract, zeroshot, train], 'leakage': [leakage], 'penalty': [penalty], 'towns': [towns], 'sweep': [sweep]}[args.step]
    for step in steps:
        step(args)


if __name__ == '__main__':
    main()
