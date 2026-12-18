"""Off-the-shelf vision-language model (VLM) as a damage grader, prompted with the IN-CORE criteria.

Each ground-truth test box is cropped as in crop_ordinal.py (same square window, larger image) and
shown to an instruction-tuned VLM together with the damage-state decision matrix of the paper
(Table S2). The model is asked for one digit, 0-4. Instead of parsing generated text, the
probabilities of the five digit tokens at the answer position are read out, giving a distribution
over DS0..DS4 that is decoded by argmax and by its median, like the trained graders. No training.

    zero-shot   rubric + crop
    few-shot    rubric + one labelled training crop per damage state (5 examples) + crop;
                repeated with different examples (--shot_seeds)

Reported on the test crops with crop_ordinal.py's metrics, next to the majority-class guess; the
trained graders' rows are in crops/results.csv. "digit mass" is the probability the model puts on
the five digit tokens: near 1 means it answers in the requested format.

    python tools/vlm_grade.py download                       # once, with internet
    python tools/vlm_grade.py run                            # default model, zero- and few-shot
    python tools/vlm_grade.py run --model Qwen/Qwen2.5-VL-72B-Instruct --quant 4bit   # ~45 GB of GPU memory
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

import crop_ordinal as co

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'vlm'
MODEL = 'Qwen/Qwen2.5-VL-7B-Instruct'

# Paper Table S2 (IN-CORE criteria for archetypes T1-T5). DS0 is not in the table: it means
# no damage at all.
RUBRIC = """You are a structural engineer assessing tornado damage to a building from a street-level photo.
Assign one IN-CORE damage state using this decision matrix. Criteria within a damage state are combined with AND/OR.

DS0 - Undamaged: no damage to the building (no roof covering damage, no window or door failure, no roof sheathing failure, no roof-to-wall connection failure).
DS1 - Slight: 2-15% of roof covering damaged; and/or 1 window or door failure; no roof sheathing failure; no roof-to-wall connection failure.
DS2 - Moderate: 15-50% of roof covering damaged; and/or 2 or 3 windows/doors failed; and/or 1-3 sections of roof sheathing failed; no roof-to-wall connection failure.
DS3 - Extensive: more than 50% of roof covering damaged; and/or more than 3 windows/doors failed; and/or more than 3 sections and less than 35% of roof sheathing failed; no roof-to-wall connection failure.
DS4 - Complete: more than 50% of roof covering damaged (typically); and/or more than 3 windows/doors failed (typically); and/or more than 35% of roof sheathing failed; and/or roof-to-wall connection failure."""
QUESTION = 'What is the damage state of the building in this image? Answer with a single digit: 0, 1, 2, 3 or 4.'


def crops(split, size):
    """(PIL crops at size x size, damage ranks) for every labelled box of a split."""
    from PIL import Image
    images, ranks, cache = [], [], {}
    for img, rank, *xyxy in co.boxes(split):
        if img not in cache:
            cache.clear()
            cache[img] = Image.open(img).convert('RGB')
        window = tuple(round(v) for v in co.square_box(*xyxy))
        images.append(cache[img].crop(window).resize((size, size), Image.BICUBIC))
        ranks.append(rank)
    return images, np.array(ranks)


def load(name, device, quant='none'):
    """bf16 weights; on GPU spread over all visible GPUs (device_map='auto'). quant='4bit' loads
    NF4 weights with bf16 compute (bitsandbytes), so a 72B model fits on one 80 GB A100;
    the vision encoder and output layer stay in bf16."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    kw = {}
    if device == 'cuda':
        kw['device_map'] = 'auto'
    if quant == '4bit':
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       llm_int8_skip_modules=['visual', 'lm_head'])
    try:
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, **kw)
    except TypeError:  # transformers 4.x
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16, **kw)
    if device != 'cuda':
        model = model.to(device)
    if device == 'cuda':
        print(f'{name} ({quant}): {torch.cuda.memory_allocated() / 2**30:.1f} GB on '
              f'{torch.cuda.device_count()} GPU(s)', flush=True)
    return model.eval(), AutoProcessor.from_pretrained(name)


def digit_ids(proc):
    ids = [proc.tokenizer.encode(str(k), add_special_tokens=False) for k in range(5)]
    assert all(len(i) == 1 for i in ids), f'digits are not single tokens: {ids}'
    return [i[0] for i in ids]


@torch.no_grad()
def grade(model, proc, image, examples, ids):
    """Distribution over DS0..DS4 and the probability mass on the five digit tokens."""
    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': RUBRIC}]}]
    images = []
    for ex_image, ex_rank in examples:
        messages += [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': QUESTION}]},
                     {'role': 'assistant', 'content': [{'type': 'text', 'text': str(ex_rank)}]}]
        images.append(ex_image)
    messages.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': QUESTION}]})
    images.append(image)
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=[text], images=images, return_tensors='pt').to(model.device)
    p = model(**inputs).logits[0, -1].float().softmax(-1)[ids]
    return (p / p.sum()).cpu().numpy(), p.sum().item()


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, proc = load(args.model, device, args.quant)
    ids = digit_ids(proc)
    test_images, y = crops('test', args.size)
    train_images, y_train = crops('train', args.size)
    if args.limit:
        test_images, y = test_images[:args.limit], y[:args.limit]
    OUT.mkdir(exist_ok=True)
    tag = args.model.split('/')[-1] + ('' if args.quant == 'none' else f'-{args.quant}')

    settings = [('zero-shot', None)] + [('few-shot', s) for s in args.shot_seeds]
    results = {}
    for label, seed in settings:
        examples = []
        if seed is not None:  # one random training crop per damage state, shown DS0..DS4
            rng = random.Random(seed)
            examples = [(train_images[i], k) for k in range(5)
                        for i in [rng.choice(np.flatnonzero(y_train == k).tolist())]]
        probs, mass = [], []
        for i, image in enumerate(test_images):
            p, m = grade(model, proc, image, examples, ids)
            probs.append(p)
            mass.append(m)
            if (i + 1) % 200 == 0:
                print(f'  {label} {seed}: {i + 1}/{len(test_images)}', flush=True)
        probs = np.stack(probs)
        np.save(OUT / f"probs_{tag}_{label}{'' if seed is None else f'_seed{seed}'}.npy", probs)
        argmax, median = probs.argmax(1), (probs.cumsum(1) < 0.5).sum(1).clip(max=4)
        results[(label, seed)] = {'argmax': co.metrics(argmax, y), 'median': co.metrics(median, y),
                                  'digit_mass': float(np.mean(mass)),
                                  'predicted_per_class': np.bincount(argmax, minlength=5).tolist()}
        print(f"{label} {seed}: digit mass {np.mean(mass):.3f}, argmax predictions per DS "
              f"{results[(label, seed)]['predicted_per_class']}", flush=True)

    print(f'\n=== {args.model} ({args.quant}) on {len(y)} ground-truth test crops ({args.size} px), IN-CORE rubric prompt')
    print(f"true per DS {np.bincount(y, minlength=5).tolist()}")
    print(f"{'setting':28s}" + ''.join(f'{k:>17s}' for k, _ in co.KEYS))
    rows = {'majority class': co.metrics(np.full_like(y, np.bincount(y_train).argmax()), y)}
    for rule in co.RULES:
        for label in ('zero-shot', 'few-shot'):
            rs = [r[rule] for (lab, _), r in results.items() if lab == label]
            if rs:
                rows[f'{label} [{rule}]'] = {k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs]))
                                             for k, _ in co.KEYS}
    for name, m in rows.items():
        cells = [(f'{fmt.format(v[0])} ± {fmt.format(v[1])}' if isinstance(v, tuple) else fmt.format(v))
                 for (k, fmt), v in zip(co.KEYS, [m[k] for k, _ in co.KEYS])]
        print(f'{name:28s}' + ''.join(f'{c:>17s}' for c in cells))
    print(f'(few-shot: mean ± std over example draws {list(args.shot_seeds)})')
    (OUT / f'results_{tag}.json').write_text(json.dumps(
        {f'{lab}|{s}': r for (lab, s), r in results.items()}, indent=2, default=float))


def download(args):
    from huggingface_hub import snapshot_download
    print(snapshot_download(args.model))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['download', 'run'])
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--quant', default='none', choices=['none', '4bit'],
                    help='4bit: quantize the full weights to NF4 on load (bitsandbytes)')
    ap.add_argument('--size', type=int, default=448, help='crop side in pixels shown to the VLM')
    ap.add_argument('--shot_seeds', nargs='*', type=int, default=[0, 1, 2], help='few-shot example draws')
    ap.add_argument('--limit', type=int, default=0, help='first N test crops only (quick check)')
    args = ap.parse_args()
    {'download': download, 'run': run}[args.step](args)


if __name__ == '__main__':
    main()
