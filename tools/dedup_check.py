"""Near-duplicate check between splits, from image content rather than file names.

The TORAL images are frames from continuous drive-by video, so the same building can appear in
frames that landed in different splits. crop_ordinal.seen_mask() flags such overlap from the
IDs in the file names (target building = centroid, camera position = vPoint). This script checks
that flag against the images themselves:

1. Every image is embedded with frozen DINOv2 ViT-L/14. To cover the whole wide frame, the image
   is cut into three square tiles (left, centre, right); the image descriptor is the normalized
   concatenation of the three tile embeddings (CLS + mean patch token each).
2. For each test (and validation) image, the most similar training image is found by cosine
   similarity.
3. Contact sheets of image pairs are written for visual review, grouped by similarity band and
   by whether the file-name rule flags the pair, so a threshold can be set by inspection.

    python tools/dedup_check.py                     # embed (cached in dedup/), match, write sheets
    python tools/dedup_check.py --threshold 0.93    # also write dedup/unseen_test.txt at that threshold

Outputs in dedup/: feats_<split>.pt, pairs_<split>.csv, sheet_*.jpg, summary printed to stdout.
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import crop_ordinal as co

OUT = co.ROOT / 'dedup'
BANDS = [(0.97, 1.01), (0.95, 0.97), (0.93, 0.95), (0.91, 0.93), (0.89, 0.91), (0.85, 0.89), (0.0, 0.85)]


def tiles(image):
    """Left, centre and right square tiles of a PIL image, resized to 224 px."""
    from PIL import Image
    w, h = image.size
    s = min(w, h)
    xs = [0, (w - s) // 2, w - s] if w >= h else [0]
    return [image.crop((x, 0, x + s, s)).resize((224, 224), Image.BICUBIC) for x in xs]


def embed_split(split, model, proc, device, batch=16):
    path = OUT / f'feats_{split}.pt'
    if path.exists():
        return torch.load(path)
    from PIL import Image
    files = sorted((co.DATA / split / 'images').iterdir())
    feats = []
    for i in range(0, len(files), batch):
        ims = [t for f in files[i:i + batch] for t in tiles(Image.open(f).convert('RGB'))]
        e = F.normalize(co.embed(model, proc, 'dinov2', ims, device), dim=1)
        n = len(ims) // len(files[i:i + batch])
        feats.append(F.normalize(e.view(-1, n * e.shape[1]), dim=1).cpu())
        print(f'{split}: {min(i + batch, len(files))}/{len(files)}', end='\r', flush=True)
    out = {'x': torch.cat(feats), 'names': [f.name for f in files]}
    torch.save(out, path)
    print()
    return out


def sheet(pairs, path, title_fn, n=12, width=420):
    """Grid of (query, match) pairs, two images per row, similarity written on each row."""
    from PIL import Image, ImageDraw
    rows = []
    for q, m, label in pairs[:n]:
        a = Image.open(q).convert('RGB')
        b = Image.open(m).convert('RGB')
        a = a.resize((width, int(a.height * width / a.width)))
        b = b.resize((width, int(b.height * width / b.width)))
        h = max(a.height, b.height)
        row = Image.new('RGB', (2 * width + 10, h + 22), 'white')
        row.paste(a, (0, 22))
        row.paste(b, (width + 10, 22))
        ImageDraw.Draw(row).text((4, 4), label, fill='black')
        rows.append(row)
    if not rows:
        return
    canvas = Image.new('RGB', (rows[0].width, sum(r.height for r in rows) + 30), 'white')
    ImageDraw.Draw(canvas).text((4, 8), title_fn, fill='black')
    y = 30
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    canvas.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--splits', nargs='+', default=['test', 'valid'])
    ap.add_argument('--threshold', type=float, default=None,
                    help='similarity at or above which a pair counts as a near-duplicate')
    ap.add_argument('--per_band', type=int, default=12, help='pairs per contact sheet')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    model, proc = co.load_backbone('dinov2', 'cuda' if device == 'cuda' else 'cpu')
    if device == 'mps':
        model = model.to('mps')
    train = embed_split('train', model, proc, device)
    random.seed(0)
    for split in args.splits:
        q = embed_split(split, model, proc, device)
        sim = q['x'] @ train['x'].T
        best, idx = sim.max(1)
        rows = []
        name_flag = co.seen_mask(q['names'], train['names'])
        for i, (s, j) in enumerate(zip(best.tolist(), idx.tolist())):
            m = train['names'][j]
            kq, km = co.building_keys(q['names'][i]), co.building_keys(m)
            rows.append({'image': q['names'][i], 'nearest_train': m, 'cosine': round(s, 4),
                         'name_flag_any_train': bool(name_flag[i]),
                         'same_building_id': kq[0] is not None and kq[0] == km[0],
                         'same_camera_id': kq[1] is not None and kq[1] == km[1]})
        with open(OUT / f'pairs_{split}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        cos = np.array([r['cosine'] for r in rows])
        flag = np.array([r['name_flag_any_train'] for r in rows])
        print(f'\n=== {split}: {len(rows)} images; nearest training image by DINOv2 cosine')
        print(f'{"band":>13} {"images":>7} {"name-flagged":>13}')
        for lo, hi in BANDS:
            sel = (cos >= lo) & (cos < hi)
            print(f'{lo:5.2f}-{min(hi, 1):4.2f} {sel.sum():7d} {flag[sel].sum():13d}')
            pick = [r for r in rows if lo <= r['cosine'] < hi]
            random.shuffle(pick)
            pairs = [(co.DATA / split / 'images' / r['image'], co.DATA / 'train' / 'images' / r['nearest_train'],
                      f"cos {r['cosine']:.3f}  name flag {int(r['name_flag_any_train'])}  "
                      f"same building id {int(r['same_building_id'])}  same camera id {int(r['same_camera_id'])}")
                     for r in pick]
            sheet(pairs, OUT / f'sheet_{split}_{lo:.2f}-{min(hi, 1):.2f}.jpg',
                  f'{split}: nearest training image, cosine {lo:.2f}-{min(hi, 1):.2f} (random {args.per_band})',
                  n=args.per_band)
        # File-name flag versus content: each name-flagged image against its most similar *name-matched*
        # training image, lowest similarity first (same view, other heading, or a false ID match?)
        trk = [co.building_keys(n) for n in train['names']]
        named = []
        for i, r in enumerate(rows):
            kb, kc = co.building_keys(r['image'])
            js = [j for j, (b, c) in enumerate(trk) if (kb and b == kb) or (kc and c == kc)]
            if js:
                j = max(js, key=lambda j: sim[i, j])
                named.append((sim[i, j].item(), r['image'], train['names'][j], trk[j][0] == kb, trk[j][1] == kc))
        named.sort()
        sheet([(co.DATA / split / 'images' / a, co.DATA / 'train' / 'images' / b,
                f'cos {s_:.3f}  same building id {int(sb)}  same camera id {int(sc)}') for s_, a, b, sb, sc in named],
              OUT / f'sheet_{split}_nameflag_lowest.jpg',
              f'{split}: name-flagged images vs their name-matched training image, lowest similarity first',
              n=args.per_band)
        if args.threshold is not None:
            dup = cos >= args.threshold
            print(f'threshold {args.threshold}: {dup.sum()} near-duplicates; agreement with name flag: '
                  f'both {int((dup & flag).sum())}, content only {int((dup & ~flag).sum())}, '
                  f'name only {int((~dup & flag).sum())}')
            # Conservative unseen subset: neither the file-name rule nor image content flags an overlap
            keep = ~dup & ~flag
            print(f'conservative unseen subset (no name flag, cosine < {args.threshold}): {int(keep.sum())} images')
            (OUT / f'unseen_{split}.txt').write_text('\n'.join(r['image'] for r, k in zip(rows, keep) if k))


if __name__ == '__main__':
    main()
