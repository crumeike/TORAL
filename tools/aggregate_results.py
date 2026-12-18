"""Aggregate per-seed metrics into the mean ± std tables reported in the paper (Tables 2-3).

Example:
    python tools/aggregate_results.py --results runs

Each run folder must contain config.yaml (or run_info.yaml) and validation/val_*/ordinal_metrics.json.
When a run has several val_* folders the earliest is used. Runs are grouped by
(model, K, psi, lambda, RT-DETR default loss); psi is ignored when K=0. Std is the population std (numpy default),
as in the paper; pass --ddof 1 for the sample std.
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

COLUMNS = [('mAP@0.5', 100, 2), ('f1_score', 100, 2), ('ordinal_top1_accuracy', 100, 2), ('MAOE', 1, 2),
           ('exact_accuracy', 100, 2)]
HEADERS = ['mAP@0.5 (%)', 'F1 (%)', 'Ordinal Top-1 (%)', 'MAOE', 'Exact acc (%)']


def add_derived(metrics):
    """Exact damage-state accuracy over matched detections (trace of the confusion matrix).

    Ordinal Top-1 counts |pred - true| <= 1, so 100 - Top-1 is already the severe-error rate.
    """
    cm = np.array(metrics.get('confusion_matrix_ordered') or [[np.nan]], dtype=float)
    total = cm.sum()
    metrics['exact_accuracy'] = np.trace(cm) / total if total else np.nan
    return metrics


def load_run(run_dir):
    info_file = run_dir / 'run_info.yaml'
    if not info_file.exists():
        info_file = run_dir / 'config.yaml'
    if not info_file.exists():
        return None
    val_dirs = sorted(run_dir.glob('validation/val_*/ordinal_metrics.json'))
    if not val_dirs:
        return None
    with open(info_file) as f:
        info = yaml.safe_load(f)
    with open(val_dirs[0]) as f:
        metrics = json.load(f)
    return info, add_derived(metrics)


def setting_of(info):
    k = int(info.get('k_neighbors') or 0)
    alpha = float(info.get('alpha') or 0.0)
    sigma = float(info['sigma']) if k > 0 else None
    default_loss = bool(info.get('rtdetr_default_loss')) and k == 0 and alpha == 0
    aux = info.get('aux') or 'none'
    if aux == 'none':
        aux_key = ()
    else:
        aux_key = (aux, float(info.get('beta', 1.0)))
        if aux == 'toral':
            aux_key += (float(info['aux_sigma']), int(info['aux_k']), float(info.get('mu', 0.0)))
        if aux == 'ls':
            aux_key += (float(info.get('ls_eps', 0.1)),)
    return k, sigma, alpha, default_loss, aux_key


def label_of(setting):
    k, sigma, alpha, default_loss, aux_key = setting
    if aux_key:
        aux, beta, *rest = aux_key
        if aux == 'toral':
            label = f'aux toral b={beta:g} psi={rest[0]:g} K={rest[1]} mu={rest[2]:g}'
        elif aux == 'ls':
            label = f'aux ls b={beta:g} eps={rest[0]:g}'
        else:
            label = f'aux {aux} b={beta:g}'
        return label if k == 0 and alpha == 0 else f'{label} + psi={sigma} K={k} lambda={alpha:g}'
    if k == 0 and alpha == 0:
        return 'baseline (varifocal)' if default_loss else 'baseline'
    parts = []
    if k > 0:
        parts.append(f'psi={sigma:g} K={k}')
    if alpha > 0:
        parts.append(f'lambda={alpha:g}')
    return ' '.join(parts)


def main():
    parser = argparse.ArgumentParser(description='Aggregate TORAL results across seeds')
    parser.add_argument('--results', default='runs')
    parser.add_argument('--models', nargs='*', default=None, help='Restrict to these model folders')
    parser.add_argument('--ddof', type=int, default=0)
    args = parser.parse_args()

    groups = defaultdict(list)
    for model_dir in sorted(p for p in Path(args.results).iterdir() if p.is_dir()):
        if args.models and model_dir.name not in args.models:
            continue
        for run_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            loaded = load_run(run_dir)
            if loaded is None:
                continue
            info, metrics = loaded
            groups[(model_dir.name, setting_of(info))].append((run_dir.name, info.get('seed'), metrics))

    for model in sorted({m for m, _ in groups}):
        print(f"\n=== {model}")
        print(f"{'setting':40s} {'n':>2s}  " + '  '.join(f'{h:>17s}' for h in HEADERS) + f"  {'FPS':>5s}  {'Params (M)':>10s}")
        settings = sorted((s for m, s in groups if m == model), key=lambda s: (bool(s[4]), s[0] > 0, s[2] > 0, s[0], s[1] or 0, s[2], s[3], str(s[4])))
        for setting in settings:
            runs = groups[(model, setting)]
            cells = []
            for key, scale, digits in COLUMNS:
                values = np.array([r[2][key] for r in runs]) * scale
                cells.append(f'{values.mean():.{digits}f} ± {values.std(ddof=args.ddof):.{digits}f}')
            fps = np.mean([r[2].get('fps', np.nan) for r in runs])
            params = np.mean([r[2].get('params_M', np.nan) for r in runs])
            print(f"{label_of(setting):40s} {len(runs):>2d}  " + '  '.join(f'{c:>17s}' for c in cells)
                  + f"  {fps:5.0f}  {params:10.1f}")
            seeds = ', '.join(f'{name} (seed {seed})' for name, seed, _ in runs)
            print(f"{'':43s}runs: {seeds}")


if __name__ == '__main__':
    main()
