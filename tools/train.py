"""Train a YOLO or RT-DETR detector on TORAL with optional ordinal supervision.

Examples:
    # Baseline (K=0, lambda=0)
    python tools/train.py --model yolov8l.pt
    # Gaussian soft targets (Table 3)
    python tools/train.py --model rtdetr-l.pt --sigma 0.5 --k_neighbors 1
    # Ordinal-distance penalty (Table 3)
    python tools/train.py --model yolov8l.pt --alpha 0.05
    # Auxiliary ordinal loss on the softmax view (Table S3), or a comparison method
    python tools/train.py --model rtdetr-l.pt --aux toral --beta 1 --aux_sigma 0.5 --aux_k 1 --mu 0.5
    python tools/train.py --model rtdetr-l.pt --aux sord --beta 1

Each seed creates <project>/<model>/<timestamp>_<tag>/ containing config.yaml and the
Ultralytics training output in training/.
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import os
from datetime import datetime

import torch.multiprocessing
import yaml
from ultralytics import RTDETR, YOLO

from toral.ordinal_aux import METHODS
from toral.ordinal_rtdetr_loss import inject_ordinal_loss_rtdetr
from toral.ordinal_yolo_loss import OrdinalDetectionLoss


# Pass data-loader batches through files rather than file descriptors: avoids worker crashes
# ("rebuild_storage_fd ... Connection reset by peer") when the container's descriptor limits are low.
torch.multiprocessing.set_sharing_strategy('file_system')


def train_with_ordinal_loss(model_name, data, sigma=0.5, k_neighbors=0, alpha=0.0, ordinal_loss=False,
                            rtdetr_default_loss=False, aux_kwargs=None, **kwargs):
    is_rtdetr = 'rtdetr' in model_name.lower()
    model = RTDETR(model_name) if is_rtdetr else YOLO(model_name)
    aux_kwargs = aux_kwargs or {'aux': 'none'}

    def inject_yolo(trainer):
        trainer.model.criterion = OrdinalDetectionLoss(
            trainer.model, sigma=sigma, k_neighbors=k_neighbors, alpha=alpha, **aux_kwargs
        )

    def inject_rtdetr(trainer):
        inject_ordinal_loss_rtdetr(trainer, k_neighbors=k_neighbors, sigma=sigma, alpha=alpha, **aux_kwargs)

    # RT-DETR always uses the injected focal loss, so the baseline (K=0, lambda=0) differs from
    # the ordinal runs only in the ordinal terms. Ultralytics' default RT-DETR criterion uses
    # varifocal loss instead; --rtdetr_default_loss restores it for the baseline.
    # The YOLO baseline keeps Ultralytics' default BCE, which the injected loss reduces to at K=0, lambda=0.
    use_ordinal = ordinal_loss or alpha > 0.0 or k_neighbors > 0 or aux_kwargs['aux'] != 'none'
    if is_rtdetr and (use_ordinal or not rtdetr_default_loss):
        model.add_callback('on_train_start', inject_rtdetr)
    elif not is_rtdetr and use_ordinal:
        model.add_callback('on_train_start', inject_yolo)

    return model.train(data=data, **kwargs)


def run_tag(args):
    if args.aux != 'none':
        return f'aux_{args.aux}'
    if args.ordinal_loss or args.alpha > 0.0 or args.k_neighbors > 0:
        if args.k_neighbors > 0:
            return 'ordinal_k'
        if args.alpha > 0.0:
            return 'ordinal_alpha'
        return 'ordinal'
    return 'baseline'


def setting_name(args):
    parts = [f'K{args.k_neighbors}', f'lam{args.alpha:g}']
    if args.k_neighbors > 0:
        parts.insert(0, f'psi{args.sigma:g}')
    if args.rtdetr_default_loss:
        parts.append('vfl')
    if args.aux != 'none':
        parts.append(f'{args.aux}_b{args.beta:g}')
        if args.aux == 'toral':
            parts.append(f'apsi{args.aux_sigma:g}_aK{args.aux_k}_mu{args.mu:g}')
        if args.aux == 'ls':
            parts.append(f'eps{args.ls_eps:g}')
    return '_'.join(parts)


def main():
    parser = argparse.ArgumentParser(description='Train YOLO / RT-DETR with ordinal supervision on TORAL')
    parser.add_argument('--model', type=str, default='yolov8l.pt')
    parser.add_argument('--data', type=str, default=str(_Path(__file__).resolve().parents[1] / 'data' / 'toral.yaml'))
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=896)
    parser.add_argument('--no_rect', dest='rect', action='store_false', help='Disable rectangular training')
    parser.add_argument('--no_multi_scale', dest='multi_scale', action='store_false', help='Disable multi-scale training')
    parser.add_argument('--no_augment', dest='augment', action='store_false', help='Disable augment')
    parser.add_argument('--close_mosaic', type=int, default=10)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--no_amp', dest='amp', action='store_false', help='Train in full precision (FP32)')
    parser.add_argument('--lr0', type=float, default=None, help='Initial learning rate (default: Ultralytics auto)')
    parser.add_argument('--sigma', type=float, default=0.25, help='Gaussian width psi')
    parser.add_argument('--k_neighbors', type=int, default=0, help='Truncation radius K (0 = one-hot targets)')
    parser.add_argument('--alpha', type=float, default=0.0, help='Ordinal-distance penalty weight lambda')
    parser.add_argument('--ordinal_loss', action='store_true', help='Inject the ordinal loss even with K=0, lambda=0')
    parser.add_argument('--rtdetr_default_loss', action='store_true',
                        help="RT-DETR baseline only: use Ultralytics' default varifocal loss instead of focal loss")
    parser.add_argument('--aux', choices=METHODS, default='none',
                        help='Auxiliary ordinal loss on the softmax view of the positives (toral/ordinal_aux.py)')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight of the auxiliary loss')
    parser.add_argument('--aux_sigma', type=float, default=0.5, help='Gaussian width psi of the toral auxiliary targets')
    parser.add_argument('--aux_k', type=int, default=1, help='Truncation radius K of the toral auxiliary targets')
    parser.add_argument('--mu', type=float, default=0.0, help='Weight of the expected-rank term in the toral auxiliary loss')
    parser.add_argument('--ls_eps', type=float, default=0.1, help='Label-smoothing epsilon for --aux ls')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--device', type=str, default='0',
                        help='Single GPU only: callbacks (and so the ordinal loss) are not carried into Ultralytics DDP workers')
    parser.add_argument('--project', type=str, default='runs')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate each run on the test split right after training')
    args = parser.parse_args()

    if ',' in args.device:
        raise ValueError('Use a single device; the ordinal loss is injected via a callback that DDP does not propagate.')

    model_name = os.path.splitext(os.path.basename(args.model))[0]
    is_rtdetr = 'rtdetr' in model_name.lower()

    for seed in args.seeds:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        # Setting and seed in the name keep folders unique when several jobs start at once
        run_dir = os.path.join(args.project, model_name, f'{timestamp}_{run_tag(args)}_{setting_name(args)}_seed{seed}')
        os.makedirs(run_dir, exist_ok=True)

        config = dict(vars(args))
        config.pop('seeds')
        config.update(seed=seed, deterministic=not is_rtdetr)  # RT-DETR is unstable with deterministic training
        with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
            yaml.dump(config, f)

        print(f'Training {model_name} seed={seed} -> {run_dir}')
        results = train_with_ordinal_loss(
            model_name=args.model,
            data=args.data,
            sigma=args.sigma,
            k_neighbors=args.k_neighbors,
            alpha=args.alpha,
            ordinal_loss=args.ordinal_loss,
            rtdetr_default_loss=args.rtdetr_default_loss,
            aux_kwargs=dict(aux=args.aux, beta=args.beta, aux_sigma=args.aux_sigma, aux_k=args.aux_k,
                            mu=args.mu, ls_eps=args.ls_eps),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            rect=args.rect,
            multi_scale=args.multi_scale,
            augment=args.augment,
            close_mosaic=args.close_mosaic,
            patience=args.patience,
            amp=args.amp,
            **({'lr0': args.lr0, 'optimizer': 'AdamW'} if args.lr0 else {}),
            project=os.path.abspath(run_dir),
            name='training',
            exist_ok=True,
            seed=seed,
            deterministic=not is_rtdetr,
            cache=True,
            device=int(args.device) if args.device.isdigit() else args.device,
            plots=True,
            verbose=True,
            save=True,
        )
        print(f'Done: {results.save_dir}')

        if args.evaluate:
            from evaluate import OrdinalEvaluator
            weights = os.path.join(results.save_dir, 'weights', 'best.pt')
            OrdinalEvaluator(weights, args.data, run_dir, 'rtdetr' if is_rtdetr else 'yolo').evaluate()


if __name__ == '__main__':
    main()
