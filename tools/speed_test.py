"""How fast is the two-stage pipeline? Per-image latency of detection alone and of detection + grading.

Each test image goes through, one image at a time (batch 1, as in deployment):

    detect   the detector at the paper's test settings (896 px, conf 0.25, NMS IoU 0.1), including
             pre-processing and NMS (Ultralytics predict)
    grade    crop every detected box, embed the crops with frozen DINOv2 ViT-L/14 (fp16, one forward
             pass per image), and apply the grading head and the fusion with the detector scores

Timed with CUDA synchronisation after a warm-up, with and without test-time augmentation (TTA,
used for the paper's accuracy numbers). Image decoding from disk is excluded from both stages.
The grading head has the trained heads' architecture; its weights do not affect the time.

    python tools/speed_test.py
    python tools/speed_test.py --runs 'runs/rtdetr-l/*_baseline_K0_lam0_seed*'
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO

import crop_ordinal as co

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    'runs/rtdetr-l/*_baseline_K0_lam0_seed*',
    'runs/yolov8l/*_ordinal_k_psi0.1_K1_lam0_seed*',
]


def gpu_crops(img_t, xyxy, proc):
    """GPU version of co.crop + the DINOv2 processor: square crop (black outside the image), bicubic to
    224, then the processor's resize (shortest edge 256), centre crop 224 and normalisation."""
    import torch.nn.functional as F
    _, H, W = img_t.shape
    size = proc.size.get('shortest_edge', 256)
    crop = proc.crop_size['height']
    mean = torch.tensor(proc.image_mean, device=img_t.device).view(3, 1, 1)
    std = torch.tensor(proc.image_std, device=img_t.device).view(3, 1, 1)
    out = []
    for b in xyxy:
        x1, y1, x2, y2 = (round(v) for v in co.square_box(*b))
        patch = torch.zeros(3, y2 - y1, x2 - x1, device=img_t.device)
        sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        if sx2 > sx1 and sy2 > sy1:
            patch[:, sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img_t[:, sy1:sy2, sx1:sx2]
        out.append(F.interpolate(patch[None], size=(224, 224), mode='bicubic', antialias=True, align_corners=False))
    x = F.interpolate(torch.cat(out).clamp(0, 255), size=(size, size), mode='bicubic', antialias=True, align_corners=False)
    o = (size - crop) // 2
    x = x[:, :, o:o + crop, o:o + crop] / 255.0
    return (x - mean) / std


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=RUNS, help='one checkpoint (the first match) per pattern')
    ap.add_argument('--imgsz', type=int, default=896)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.1)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--no_cache_pos', action='store_true',
                    help='do not cache RT-DETR position embeddings (Ultralytics rebuilds them on the CPU every forward pass)')
    ap.add_argument('--profile', action='store_true', help='print the slowest operations in one network forward pass and stop')
    ap.add_argument('--half', action='store_true', help='run the detector in fp16')
    ap.add_argument('--limit', type=int, default=0, help='first N test images only')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not args.no_cache_pos:
        # RT-DETR's AIFI layer rebuilds its fixed 2D sine-cosine position embedding on the CPU in every forward
        # pass (~270 ms of CPU time per image here, against ~13 ms of GPU work). It depends only on the feature
        # map size, so cache it: outputs are unchanged (exported models fold it into a constant the same way).
        import functools
        from ultralytics.nn.modules.transformer import AIFI
        AIFI.build_2d_sincos_position_embedding = staticmethod(
            functools.lru_cache(maxsize=8)(AIFI.build_2d_sincos_position_embedding))
    gpu = torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'
    paths = sorted((co.DATA / 'test' / 'images').glob('*'))[:args.limit or None]
    images = [Image.open(p).convert('RGB') for p in paths]  # decoded once, outside the timing
    backbone, proc = co.load_backbone('dinov2', device)
    head = co.make_head('toral', 2 * backbone.config.hidden_size).to(device).eval()
    print(f'{len(images)} test images, {gpu}, torch {torch.__version__}', flush=True)
    if device == 'cuda':  # other jobs on the GPU or CPU inflate the times; report them
        try:
            print('GPU processes:', torch.cuda.list_gpu_processes(), flush=True)
        except Exception as e:
            print('GPU processes: unavailable', e, flush=True)
    print(f'CPU threads: {torch.get_num_threads()}, load average: {__import__("os").getloadavg()}', flush=True)

    rows = []
    for pattern in args.runs:
        run = next(iter(sorted(glob.glob(str(ROOT / pattern)))), None)
        weights = run and (next(Path(run).glob('*/weights/best.pt'), None) or next(Path(run).glob('weights/best.pt'), None))
        if weights is None:
            print(f'no checkpoint for {pattern}')
            continue
        model = RTDETR(str(weights)) if 'rtdetr' in str(weights) else YOLO(str(weights))
        # The network alone, batch 1, without the Ultralytics predict wrapper (no pre/post-processing)
        if device == 'cuda':
            net = model.model.to(device).eval()
            net = net.half() if args.half else net.float()
            x = torch.zeros(1, 3, args.imgsz, args.imgsz, device=device, dtype=torch.float16 if args.half else torch.float32)
            with torch.no_grad():
                for _ in range(args.warmup):
                    net(x)
                sync()
                t0 = time.perf_counter()
                for _ in range(100):
                    net(x)
                sync()
            raw_ms = (time.perf_counter() - t0) * 10
            if args.profile:
                from torch.profiler import ProfilerActivity, profile
                with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        net(x)
                    sync()
                print(f"--- {pattern.split('/')[1]}: 3 forward passes, sorted by CPU time", flush=True)
                print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=15), flush=True)
                print(f"--- {pattern.split('/')[1]}: sorted by CUDA time", flush=True)
                print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10), flush=True)
            print(f"{pattern.split('/')[1]:9s} network forward only, batch 1, {args.imgsz} px, "
                  f"{'fp16' if args.half else 'fp32'}: {raw_ms:.1f} ms ({1000 / raw_ms:.1f} FPS)", flush=True)
            if args.profile:
                continue
            model = RTDETR(str(weights)) if 'rtdetr' in str(weights) else YOLO(str(weights))  # fresh copy for predict
        for augment in (False, True):
            kw = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, augment=augment, device=device, half=args.half, verbose=False)
            for im in images[:args.warmup]:
                model.predict(im, **kw)
            t_det, t_grade, n_boxes, t_pre, t_fwd, t_gpu, det_split, cos = [], [], [], [], [], [], [], []
            for im in images:
                sync()
                t0 = time.perf_counter()
                res = model.predict(im, **kw)[0]
                sync()
                t1 = time.perf_counter()
                xyxy = res.boxes.xyxy.tolist()
                det_split.append([res.speed.get(k, 0.0) for k in ('preprocess', 'inference', 'postprocess')])
                ta = tb = t1
                if xyxy:
                    with torch.no_grad():
                        crops = [co.crop(im, b) for b in xyxy]
                        pix = proc(images=crops, return_tensors='pt')['pixel_values'].to(device, torch.float16 if device == 'cuda' else torch.float32)
                        sync()
                        ta = time.perf_counter()
                        h = backbone(pixel_values=pix).last_hidden_state.float()
                        emb = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)  # same as co.embed
                        sync()
                        tb = time.perf_counter()
                        q = head(emb).softmax(1)
                        p = torch.rand(len(xyxy), 5, device=device)  # stands in for the detector scores
                        fused = (q * p / p.sum(1, keepdim=True)).sqrt()
                        (fused / fused.sum(1, keepdim=True)).argmax(1).cpu()
                sync()
                t2 = time.perf_counter()
                # same grading with crop + preprocessing on the GPU (image upload included)
                t3 = time.perf_counter()
                if xyxy:
                    with torch.no_grad():
                        img_t = torch.from_numpy(np.array(im)).to(device).permute(2, 0, 1).float()
                        pix_g = gpu_crops(img_t, xyxy, proc).to(pix.dtype)
                        h_g = backbone(pixel_values=pix_g).last_hidden_state.float()
                        emb_g = torch.cat([h_g[:, 0], h_g[:, 1:].mean(1)], 1)
                        q_g = head(emb_g).softmax(1)
                        fused_g = (q_g * p / p.sum(1, keepdim=True)).sqrt()
                        (fused_g / fused_g.sum(1, keepdim=True)).argmax(1).cpu()
                    cos.extend(torch.nn.functional.cosine_similarity(emb, emb_g).tolist())
                sync()
                t4 = time.perf_counter()
                t_gpu.append((t4 - t3) * 1000)
                t_det.append((t1 - t0) * 1000)
                t_grade.append((t2 - t1) * 1000)
                t_pre.append((ta - t1) * 1000)
                t_fwd.append((tb - ta) * 1000)
                n_boxes.append(len(xyxy))
            det, grade, gpre = np.array(t_det), np.array(t_grade), np.array(t_gpu)
            ds = np.array(det_split).mean(0)
            total = det + grade
            row = {'run': Path(run).name, 'detector': pattern.split('/')[1], 'tta': augment, 'gpu': gpu,
                   'images': len(images), 'boxes_per_image': float(np.mean(n_boxes)),
                   'detect_ms': float(det.mean()), 'grade_ms': float(grade.mean()),
                   'grade_crop_preprocess_ms': float(np.mean(t_pre)), 'grade_dinov2_forward_ms': float(np.mean(t_fwd)), 'total_ms': float(total.mean()),
                   'total_ms_median': float(np.median(total)), 'total_ms_p95': float(np.percentile(total, 95)),
                   'fps_detector': 1000 / float(det.mean()), 'fps_two_stage': 1000 / float(total.mean()),
                   'detector_pre_inf_post_ms': ds.tolist(),
                   'grade_gpu_preprocess_ms': float(gpre.mean()), 'total_gpu_preprocess_ms': float((det + gpre).mean()),
                   'fps_two_stage_gpu_preprocess': 1000 / float((det + gpre).mean()), 'half': args.half, 'cache_pos': not args.no_cache_pos,
                   'mean_cosine_cpu_vs_gpu_features': float(np.mean(cos)) if cos else None,
                   'min_cosine_cpu_vs_gpu_features': float(min(cos)) if cos else None}
            rows.append(row)
            print(f"{row['detector']:9s} TTA {str(augment):5s} detect {row['detect_ms']:6.1f} ms  "
                  f"grade {row['grade_ms']:6.1f} ms  total {row['total_ms']:6.1f} ms (median "
                  f"{row['total_ms_median']:.1f}, p95 {row['total_ms_p95']:.1f})  FPS {row['fps_detector']:5.1f} -> "
                  f"{row['fps_two_stage']:5.1f}  ({row['boxes_per_image']:.2f} boxes/image)\n"
                  f"          grade = crop + preprocess {row['grade_crop_preprocess_ms']:6.1f} ms, DINOv2 forward "
                  f"{row['grade_dinov2_forward_ms']:6.1f} ms, head + fusion "
                  f"{row['grade_ms'] - row['grade_crop_preprocess_ms'] - row['grade_dinov2_forward_ms']:5.1f} ms\n"
                  f"          detector (Ultralytics) preprocess / inference / postprocess {ds[0]:.1f} / {ds[1]:.1f} / {ds[2]:.1f} ms\n"
                  f"          with GPU preprocessing: grade {row['grade_gpu_preprocess_ms']:6.1f} ms  total "
                  f"{row['total_gpu_preprocess_ms']:6.1f} ms  FPS {row['fps_two_stage_gpu_preprocess']:5.1f}  "
                  f"(feature cosine CPU vs GPU path, mean {row['mean_cosine_cpu_vs_gpu_features']:.4f}, min {row['min_cosine_cpu_vs_gpu_features']:.4f})", flush=True)
    out = ROOT / 'speed'
    out.mkdir(exist_ok=True)
    (out / ('speed_half.json' if args.half else 'speed.json')).write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
