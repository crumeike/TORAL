"""Export the weights behind the paper's two-stage results and upload them to Hugging Face.

Run where the trained detectors (runs/) and the DINOv2 crop features (crops/feats_dinov2_*.pt) are:

    python tools/export_weights.py              # write weights/toral/ only
    python tools/export_weights.py --upload     # and upload to crumeike/tornadonet-checkpoints (toral/)

Uploading needs a Hugging Face token with write access (`hf auth login`, or HF_TOKEN).

Exported:
    detectors/<detector>_seed<s>/best.pt   the detectors of the two-stage experiments (two_stage.RUNS)
    graders/toral_<rule>_seed<s>.pt         TORAL grader heads on frozen DINOv2 ViT-L/14 features, one per
                                            decision rule (argmax, median) and grader seed

Using a grader head (see tools/crop_ordinal.py for cropping and embedding):

    ckpt = torch.load('graders/toral_argmax_seed0.pt')
    head = co.make_head(ckpt['loss'], ckpt['mean'].numel()); head.load_state_dict(ckpt['state_dict'])
    probs = co.probabilities(ckpt['loss'], head((emb - ckpt['mean']) / ckpt['std']))   # [N, 5], DS0..DS4
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import glob
import json
import shutil
from pathlib import Path

import torch

import crop_ordinal as co

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = 'crumeike/tornadonet-checkpoints'
DETECTORS = {  # name -> run folders (as in two_stage.RUNS)
    'rtdetr-l_focal': 'runs/rtdetr-l/*_baseline_K0_lam0_seed*',
    'yolov8l_psi0.1_K1': 'runs/yolov8l/*_ordinal_k_psi0.1_K1_lam0_seed*',
}
# TORAL settings chosen on validation images (two_stage.py --select); used if no selection.json exists
PAPER_SETTING = {'argmax': 'toral_psi0.5_K1_mu0', 'median': 'toral_psi0.5_K4_mu1'}
GRADER_SEEDS = (0, 1, 2, 3, 4)

CARD = """# TORAL weights

Weights for *TORAL: Transfer of ORdinal supervision Across reaL-time detectors for building damage
assessment* (arXiv:2603.11557). Code: https://github.com/crumeike/TORAL

- `detectors/`: the RT-DETR-L (focal loss) and YOLOv8l (psi = 0.1, K = 1) detectors of the two-stage
  experiments, one per training seed (Ultralytics 8.3.240 checkpoints).
- `graders/`: TORAL grader heads on frozen DINOv2 ViT-L/14 features (facebook/dinov2-large), for argmax
  and median decoding, five seeds each. Each file holds the head's state_dict, the feature mean and
  standard deviation used for normalization, the loss name and its settings.

Settings: {settings}
"""


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, pattern in DETECTORS.items():
        runs = sorted(glob.glob(str(ROOT / pattern)))
        if not runs:
            print(f'no runs for {name} ({pattern})')
        for run in runs:
            weights = sorted(glob.glob(f'{run}/training*/weights/best.pt'))
            seed = run.rsplit('seed', 1)[-1]
            dst = out / 'detectors' / f'{name}_seed{seed}' / 'best.pt'
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(weights[0], dst)
            print('detector', dst.relative_to(out))

    sel = ROOT / 'two_stage' / 'selection.json'
    settings = json.loads(sel.read_text())['chosen'] if sel.exists() else PAPER_SETTING
    data = [torch.load(co.OUT / f'feats_dinov2_{s}.pt') for s in co.SPLITS]
    (out / 'graders').mkdir(exist_ok=True)
    for rule, method in settings.items():
        _, loss, opts = next(m for m in co.METHODS if m[0] == method)
        for seed in GRADER_SEEDS:
            head, mean, std = co.train_grader(loss, opts, data, seed, rule)
            dst = out / 'graders' / f'toral_{rule}_seed{seed}.pt'
            torch.save({'state_dict': head.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(), 'method': method,
                        'loss': loss, 'opts': opts, 'rule': rule, 'seed': seed,
                        'backbone': co.BACKBONES['dinov2'], 'crop_context': co.CONTEXT}, dst)
            print('grader', dst.relative_to(out))
    (out / 'README.md').write_text(CARD.format(settings=json.dumps(settings)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'weights' / 'toral'))
    ap.add_argument('--upload', action='store_true', help=f'upload to {REPO_ID} under toral/')
    args = ap.parse_args()
    out = export(Path(args.out))
    if args.upload:
        from huggingface_hub import HfApi
        HfApi().upload_folder(repo_id=REPO_ID, folder_path=str(out), path_in_repo='toral',
                              commit_message='Add TORAL detector checkpoints and grader heads')
        print(f'uploaded to https://huggingface.co/{REPO_ID}/tree/main/toral')


if __name__ == '__main__':
    main()
