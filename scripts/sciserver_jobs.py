"""Submit the TORAL experiments as SciServer batch jobs on the A100 GPUs domain.

One job per setting, 3 seeds each. Follows the job pattern of SciServer's sample_gpu_job.ipynb:
volumes are selected by full path so that only your own persistent and scratch volumes are mounted.

Run from a SciServer notebook, in the repository folder:

    %run scripts/sciserver_jobs.py
    check_setup()                      # domain, image, volumes, paths
    smoke = submit_smoke_test()        # 2 epochs at the paper's settings
    wait(smoke)                        # then read logs/smoke.log
    jobs = submit_core()               # the 45 runs, as 15 jobs
    run_queue(VFL)                     # optional: RT-DETR-L varifocal baseline, retries if no GPU is free
    run_queue(AUX_RTDETR + AUX_YOLO)   # auxiliary ordinal losses (TORAL target and comparisons)
    run_queue(CROP)                    # DINOv2/CLIP crop-level ordinal grading (tools/crop_ordinal.py)
    run_queue(CROP_TRAIN + CONF_TEST)  # re-train crop heads on saved features; confidence-splitting test
    run_queue(TWO_STAGE)               # detect-then-grade evaluation (tools/two_stage.py)
    run_queue(VLM + CROP_TRAIN)        # VLM baseline; crop heads with validation-chosen TORAL setting
    run_queue(LEAKAGE + TWO_STAGE)     # leakage test (crop level); two-stage with unseen-building rows
    run_queue(PENALTY)                 # penalty ablation of the crop grader
    run_queue(GRADER_SWEEP)            # psi / K sweep of the crop grader on the detector grid
    run_queue(TWO_STAGE_SELECT)        # TORAL setting chosen on validation images after fusion, then test
    run_queue(TOWNS + SPEED)           # leave-one-town-out grader test; two-stage latency
    run_queue(SWEEP + BASE_X)          # wider psi / K sweep in the detectors; RT-DETR-X focal-loss baseline
    run_queue(FIG_DATA)                # two-stage test rerun that also saves confusion matrices (figures)
    status(jobs)

Each job writes its training log to logs/<job name>.log and its runs to runs/ in the repository.
SciServer's own job records (stdout/stderr) go to RESULTS_PARENT. Afterwards:

    python tools/aggregate_results.py --results runs
"""

import copy
import os
import re
import time
from pathlib import Path

from SciServer import Authentication, Jobs

DOMAIN = 'A100 GPUs'
IMAGE = 'GPU Essentials (CUDA 12.6.2)'
USER_VOLUMES = ['Storage/{me}/persistent', 'Temporary/{me}/scratch']  # <rootvolume>/<owner>/<uservolume>

ME = Authentication.getKeystoneUserWithToken(Authentication.getToken()).userName
STORAGE = f'/home/idies/workspace/Storage/{ME}/persistent'
REPO = f'{STORAGE}/Post_Disaster_Damage_Assessment/damage-detection/TORAL'
ENV = f'{STORAGE}/envs/toral'
VLM_ENV = f'{STORAGE}/envs/vlm'   # torch 2.14.1+cu126 + bitsandbytes; only for the Qwen 72B jobs (see README)
YOLO_CONFIG_DIR = f'{STORAGE}/ultralytics_config'
HF_HOME_SCRATCH = f'/home/idies/workspace/Temporary/{ME}/scratch/hf_cache'   # Qwen 72B (too big for persistent)
HF_HOME = f'{STORAGE}/hf_cache'  # run `HF_HOME=<this> python tools/crop_ordinal.py download` once beforehand
RESULTS_PARENT = f'/home/idies/workspace/Temporary/{ME}/scratch/toral_jobs'

# The `core` set: (job name, tools/train.py arguments)
CORE = [('rtdetr-l_baseline', '--model rtdetr-l.pt')]
for _m in ['yolov8l', 'rtdetr-l']:
    CORE += [(f'{_m}_psi{psi}_K1', f'--model {_m}.pt --sigma {psi} --k_neighbors 1') for psi in ['0.1', '0.3', '0.5']]
    CORE += [(f'{_m}_psi0.5_K2', f'--model {_m}.pt --sigma 0.5 --k_neighbors 2')]
    CORE += [(f'{_m}_lam{lam}', f'--model {_m}.pt --alpha {lam} --k_neighbors 0') for lam in ['0.05', '0.1', '0.2']]

# RT-DETR-L baseline with Ultralytics' default varifocal loss
VFL = [('rtdetr-l_baseline_vfl', '--model rtdetr-l.pt --rtdetr_default_loss')]

# Auxiliary ordinal loss on the softmax view (toral/ordinal_aux.py): the TORAL target, its ablations and
# the comparison methods. Detection targets stay one-hot (K=0, lambda=0). Most informative first.
AUX_SETTINGS = [
    ('toral_b1_psi0.5_K1_mu0.5', '--aux toral --beta 1 --aux_sigma 0.5 --aux_k 1 --mu 0.5'),  # TORAL target
    ('ce_b1',                    '--aux ce --beta 1'),                                         # softmax only
    ('sord_b1',                  '--aux sord --beta 1'),
    ('toral_b1_psi0.5_K1_mu0',   '--aux toral --beta 1 --aux_sigma 0.5 --aux_k 1 --mu 0'),     # Gaussian only
    ('cum_b1',                   '--aux cum --beta 1'),
    ('emd_b1',                   '--aux emd --beta 1'),
    ('mv_b1',                    '--aux mv --beta 1'),
    ('ls_b1',                    '--aux ls --beta 1 --ls_eps 0.1'),
    ('toral_b0.5_psi0.5_K1_mu0.5', '--aux toral --beta 0.5 --aux_sigma 0.5 --aux_k 1 --mu 0.5'),
    ('toral_b1_psi1_K1_mu0.5',   '--aux toral --beta 1 --aux_sigma 1 --aux_k 1 --mu 0.5'),
    ('toral_b1_psi0.5_K4_mu0.5', '--aux toral --beta 1 --aux_sigma 0.5 --aux_k 4 --mu 0.5'),
]
AUX_RTDETR = [(f'rtdetr-l_aux_{n}', f'--model rtdetr-l.pt {a}') for n, a in AUX_SETTINGS]
# YOLOv8l takes about 3x longer per run: the TORAL target and the main controls only
AUX_YOLO = [(f'yolov8l_aux_{n}', f'--model yolov8l.pt {a}') for n, a in AUX_SETTINGS[:4]]

# Crop-level grading with frozen DINOv2 / CLIP features: extract, zero-shot, all methods x 5 seeds.
# 'PY:' tells _command to run this script instead of tools/train.py.
CROP = [('crop_ordinal', 'PY:tools/crop_ordinal.py all')]
CROP_TRAIN = [('crop_ordinal_train', 'PY:tools/crop_ordinal.py train')]  # reuses crops/feats_*.pt
# Re-scores trained checkpoints with factorized confidence (tools/confidence_test.py); no training
CONF_TEST = [('confidence_test', 'PY:tools/confidence_test.py')]
# RT-DETR building-level rows only (re-run after the single_cls label fix)
CONF_TEST_RTDETR = [('confidence_test_rtdetr', "PY:tools/confidence_test.py --levels building --runs "
                     "'runs/rtdetr-l/*_baseline_K0_lam0_seed*' 'runs/rtdetr-l/*_baseline_K0_lam0_vfl_seed*'")]

# Detect-then-grade: detector boxes graded by a DINOv2 head; scored like Tables 4-6
TWO_STAGE = [('two_stage', 'PY:tools/two_stage.py')]
# Same, with the TORAL setting chosen on validation images after fusion (tools/two_stage.py --select)
TWO_STAGE_SELECT = [('two_stage_select', 'PY:tools/two_stage.py --select')]
# Off-the-shelf VLM prompted with the IN-CORE rubric (tools/vlm_grade.py); run `python tools/vlm_grade.py download` first
VLM = [('vlm_qwen7b', 'PY:tools/vlm_grade.py run')]
# 72B: full weights (~147 GB, cached in scratch) quantized to 4-bit NF4 on load (~42 GB on one A100).
# First, in a terminal: HF_HOME=<HF_HOME_SCRATCH> python tools/vlm_grade.py download --model Qwen/Qwen2.5-VL-72B-Instruct
VLM72 = [('vlm_qwen72b', 'PY:tools/vlm_grade.py run --model Qwen/Qwen2.5-VL-72B-Instruct --quant 4bit')]
VLM72_CHECK = [('vlm_qwen72b_check', 'PY:tools/vlm_grade.py run --model Qwen/Qwen2.5-VL-72B-Instruct --quant 4bit --limit 20 --shot_seeds')]
# Building-overlap (leakage) test of the crop graders: seen/unseen test split and grouped re-split
LEAKAGE = [('crop_leakage', 'PY:tools/crop_ordinal.py leakage --backbones dinov2')]
# Crop grader: Gaussian targets and ordinal penalties (additive mu, original lambda), alone and combined
PENALTY = [('crop_penalty', 'PY:tools/crop_ordinal.py penalty --backbones dinov2')]
GRADER_SWEEP = [('crop_sweep', 'PY:tools/crop_ordinal.py sweep --backbones dinov2')]
# Crop grader trained on all towns but one and tested on that town, for each town in turn
TOWNS = [('crop_towns', 'PY:tools/crop_ordinal.py towns --backbones dinov2')]
# Per-image latency of the detectors and of the two-stage pipeline (needs a GPU to itself for clean timing)
SPEED_PROFILE = [('speed_profile', 'PY:tools/speed_test.py --profile --warmup 5')]
SPEED = [('speed_test', 'PY:tools/speed_test.py'), ('speed_test_half', 'PY:tools/speed_test.py --half')]

# Wider sweep inside the detectors, for the sensitivity figure: psi up to 2.0 at K = 1, and K = 4
# (no truncation) at psi = 0.5, completing K in {1, 2, 4}. 6 jobs x 3 seeds.
SWEEP = []
for _m in ['yolov8l', 'rtdetr-l']:
    SWEEP += [(f'{_m}_psi{psi}_K1', f'--model {_m}.pt --sigma {psi} --k_neighbors 1') for psi in ['1.0', '2.0']]
    SWEEP += [(f'{_m}_psi0.5_K4', f'--model {_m}.pt --sigma 0.5 --k_neighbors 4')]

# RT-DETR-X baseline with focal loss, the classification loss of every ordinal run (Table 2)
# FP32 and a fixed lower learning rate (the AMP run diverged to NaN weights); batch 8 to fit FP32 in 80 GB
BASE_X = [('rtdetr-x_baseline', '--model rtdetr-x.pt --no_amp --lr0 0.0001 --batch 8')]

# Two-stage test evaluation with the stored validation choice; also writes confusion.npz for the figures
FIG_DATA = [('two_stage_fig', 'PY:tools/two_stage.py --use_selection --out two_stage_fig')]

# Near-duplicate check between splits from image content (tools/dedup_check.py)
DEDUP = [('dedup_check', 'PY:tools/dedup_check.py')]
# Trade-off between per-state detection and grading as fusion moves from grader (w=0) to detector (w=1)
FUSION_SWEEP = [('two_stage_weights', 'PY:tools/two_stage.py --fusion_weights 0 0.25 0.5 0.75 1 --out two_stage_weights')]
# Leave one town out with TORAL's targets on the learned-uncertainty (latent) grader; writes towns_dinov2_latent.csv
# One fusion weight per damage state, fitted on validation images (mAP@0.5 subject to keeping the
# ordinal error of the paper's fusion), scored on test with a paired bootstrap incl. mAP@0.5 and F1
PER_STATE = [('two_stage_per_state', 'PY:tools/two_stage.py --per_state --out two_stage_per_state')]
TOWNS_LATENT = [('crop_towns_latent', 'PY:tools/crop_ordinal.py towns --backbones dinov2 --tag latent --methods ce latent '
                 'latent_toral_psi0.5_K1 latent_toral_psi1_K4 toral_psi0.5_K1_mu0 sord')]

TERMINAL = {32, 64, 128}  # SUCCESS, ERROR, CANCELED


def _job_domain():
    """A copy of the domain whose userVolumes holds exactly USER_VOLUMES, and the matching volume list."""
    domain = Jobs.getDockerComputeDomainFromName(DOMAIN)
    if IMAGE not in [i['name'] for i in domain['images']]:
        raise ValueError(f'{IMAGE!r} not in {DOMAIN!r}: {[i["name"] for i in domain["images"]]}')
    chosen = []
    for path in USER_VOLUMES:
        root, owner, name = path.format(me=ME).split('/')
        hits = [v for v in domain['userVolumes'] if (v['rootVolumeName'], v['owner'], v['name']) == (root, owner, name)]
        if len(hits) != 1:
            raise ValueError(f'{path}: {len(hits)} matching volumes in {DOMAIN!r}')
        chosen += hits
    job_domain = copy.deepcopy(domain)
    job_domain['userVolumes'] = chosen
    user_volumes = [{'name': v['name'], 'needsWriteAccess': 'write' in v['allowedActions']} for v in chosen]
    return job_domain, user_volumes


def check_setup():
    """Print what the jobs will use and flag missing files."""
    job_domain, _ = _job_domain()
    print('user:', ME, '| domain:', job_domain['name'], '| image:', IMAGE)
    print('volumes:', [f"{v['rootVolumeName']}/{v['owner']}/{v['name']}" for v in job_domain['userVolumes']])
    for label, path in [('repo', REPO), ('env python', f'{ENV}/bin/python'), ('vlm env python', f'{VLM_ENV}/bin/python'),
                        ('rtdetr-l.pt', f'{REPO}/rtdetr-l.pt'), ('yolov8l.pt', f'{REPO}/yolov8l.pt')]:
        print(f"{label:12s} {path}: {'ok' if os.path.exists(path) else 'MISSING'}")


def _command(name, train_args, project='runs'):
    # 'PY:<script and args>' runs that script instead of tools/train.py
    py = train_args[3:] if train_args.startswith('PY:') else f'tools/train.py {train_args} --project {project} --evaluate'
    big_vlm = name.startswith('vlm_qwen72b')
    env = VLM_ENV if big_vlm else ENV
    hf = HF_HOME_SCRATCH if big_vlm else HF_HOME
    return (
        f'set -e; cd {REPO}; mkdir -p logs; '
        f'export PATH={env}/bin:$PATH YOLO_CONFIG_DIR={YOLO_CONFIG_DIR} HF_HOME={hf} PYTHONUNBUFFERED=1; '
        f'nvidia-smi > logs/{name}.gpu.txt; '
        f'python {py} > logs/{name}.log 2>&1'
    )


def _submit(name, train_args, project='runs'):
    job_domain, user_volumes = _job_domain()
    job_id = Jobs.submitShellCommandJob(
        shellCommand=_command(name, train_args, project),
        dockerComputeDomain=job_domain,
        dockerImageName=IMAGE,
        userVolumes=user_volumes,
        dataVolumes=[],
        resultsFolderPath=RESULTS_PARENT,
        jobAlias=f'toral_{name}',
    )
    print(f'submitted {name}: job {job_id}')
    return job_id


def submit_smoke_test():
    """One RT-DETR-L job, 2 epochs, 1 seed, at the paper's batch size and multi-scale settings."""
    return {'smoke': _submit('smoke', '--model rtdetr-l.pt --sigma 0.5 --k_neighbors 1 --epochs 2 --seeds 42',
                             project='smoke')}


def submit_core(only=None):
    """Submit the 15 core jobs (or only the named ones). Returns {job name: job id}."""
    return {name: _submit(name, args) for name, args in CORE if only is None or name in only}


def submit_vfl():
    """Submit the RT-DETR-L varifocal-loss baseline (3 seeds). Returns {job name: job id}."""
    return {name: _submit(name, args) for name, args in VFL}


def run_queue(pairs, max_running=4, poll=300):
    """Submit (job name, tools/train.py arguments) pairs, at most max_running at a time.

    A job the scheduler rejects for lack of a free GPU ends in ERROR before it writes
    logs/<name>.log; such jobs are resubmitted. Blocks until all have finished.
    Example: run_queue(VFL) or run_queue([p for p in CORE if p[0] == 'rtdetr-l_lam0.1'])
    """
    todo, running, final, started = list(pairs), {}, {}, {}
    while todo or running:
        for name, (job_id, args) in list(running.items()):
            s = Jobs.getJobStatus(job_id)
            if s['status'] in TERMINAL:
                del running[name]
                log = Path(REPO, 'logs', f'{name}.log')
                # A rejected job (no free GPU) writes no log; an older log from an earlier attempt
                # must not count, so compare with the submission time
                if s['status'] == 64 and (not log.exists() or log.stat().st_mtime < started[name]):
                    print(f'{name}: no GPU free, will retry')
                    todo.append((name, args))
                else:
                    final[name] = job_id
                    print(f"{name}: {s['statusMeaning']}")
        if todo and len(running) < max_running:
            name, args = todo.pop(0)
            started[name] = time.time()
            running[name] = (_submit(name, args), args)
            continue  # submit the next one right away if there is room
        time.sleep(poll)
    return final


def status(jobs):
    """Print the current status of each job."""
    for name, job_id in jobs.items():
        s = Jobs.getJobStatus(job_id)
        print(f"{name:22s} job {job_id}: {s['statusMeaning']}")


def wait(jobs, poll=60):
    """Block until every job has finished, succeeded with an error, or been canceled."""
    final = {}
    while len(final) < len(jobs):
        for name, job_id in jobs.items():
            if name not in final:
                s = Jobs.getJobStatus(job_id)
                if s['status'] in TERMINAL:
                    final[name] = s['statusMeaning']
                    print(f'{name}: {final[name]}')
        if len(final) < len(jobs):
            time.sleep(poll)
    return final


def job_output(job_id, tail=3000):
    """Print the end of SciServer's stdout/stderr for a job (training output is in logs/<name>.log)."""
    folder = Path(re.sub(r'^[0-9a-f-]{36}:', '', Jobs.getJobDescription(job_id)['resultsFolderURI']))
    print('results folder:', folder)
    for fname in ('stdout.txt', 'stderr.txt'):
        f = folder / fname
        print(f'\n===== {fname}\n' + (f.read_text(errors='replace')[-tail:] if f.exists() else '(missing)'))


if __name__ == '__main__':
    print(f'{len(CORE)} core jobs:')
    for n, a in CORE:
        print(f'  {n:22s} python tools/train.py {a}')
