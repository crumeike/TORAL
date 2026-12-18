"""Ordinal auxiliary losses on a softmax view of a detector's class logits.

YOLO and RT-DETR score each class with an independent sigmoid, so classes do not compete and
soft ordinal targets placed in those sigmoid targets carry little ordinal signal. Here the
detection loss keeps its one-hot targets, and an auxiliary loss is added on the positive
samples (YOLO foreground anchors, RT-DETR matched queries) using softmax over the same 5
logits, reordered to damage rank DS0..DS4:

    L = L_det + beta * mean_over_positives( aux(z, c) )

Methods (all take logits [N, 5] in model class order and true model class indices [N]):

    toral  Truncated Gaussian targets q (width psi, radius K) as soft cross-entropy, plus
           mu * SmoothL1(c_hat - c) with c_hat = sum_k k * softmax(z)_k (expected rank).
           lam > 0 instead scales the cross-entropy by the original TORAL penalty, the detached
           factor 1 + lam * |c_hat - c| (Eqs. S3-S5). K = 0 gives one-hot targets.
    ce     Cross-entropy. Non-ordinal control: softmax coupling alone.
    ls     Label smoothing (epsilon). Non-ordinal soft targets.
    sord   SORD (Diaz & Marathe, CVPR 2019): q = softmax(-|k - c|^2), soft cross-entropy.
    mv     Mean-variance loss (Pan et al., CVPR 2018): CE + 0.2 * (m - c)^2 / 2 + 0.05 * var.
    cum    Cumulative binary loss (CORAL-style; Cao et al., 2020) on the softmax view:
           sum_k BCE(P(rank > k), 1[c > k]) for k = 0..3.
    emd    Squared earth mover's distance (Hou et al., 2016): sum_k (CDF_p(k) - CDF_y(k))^2.
"""

import torch
import torch.nn.functional as F

from toral.classes import NUM_CLASSES, RANK_TO_MODEL

METHODS = ('none', 'toral', 'ce', 'ls', 'sord', 'mv', 'cum', 'emd')
MV_LAMBDA_MEAN, MV_LAMBDA_VAR = 0.2, 0.05  # Pan et al.'s published weights


def truncated_gaussian_targets(true_rank, sigma, k_neighbors, n=NUM_CLASSES):
    """q_k = w_k / sum_j w_j with w_k = exp(-(k - c)^2 / (2 sigma^2)) for |k - c| <= K, else 0."""
    ranks = torch.arange(n, device=true_rank.device, dtype=torch.float32)
    d = ranks.unsqueeze(0) - true_rank.float().unsqueeze(1)
    w = torch.exp(-d ** 2 / (2 * sigma ** 2)) * (d.abs() <= k_neighbors)
    return w / w.sum(1, keepdim=True)


def ordinal_aux_loss(logits, true_cls, method, sigma=0.5, k_neighbors=1, mu=0.0, eps=0.1, lam=0.0):
    """Per-sample auxiliary loss [N]. logits: [N, 5] in model class order; true_cls: [N] model indices."""
    order = torch.tensor(RANK_TO_MODEL, device=logits.device)
    z = logits.float()[:, order]                                   # rank order DS0..DS4
    rank_of_model = torch.argsort(order)                           # model index -> rank
    r = rank_of_model[true_cls.long()]
    n = z.shape[1]
    ranks = torch.arange(n, device=z.device, dtype=torch.float32)
    log_p = F.log_softmax(z, dim=1)
    p = log_p.exp()

    def soft_ce(q):
        return -(q * log_p).sum(1)

    if method == 'toral':
        loss = soft_ce(truncated_gaussian_targets(r, sigma, k_neighbors, n))
        c_hat = (p * ranks).sum(1)
        if lam > 0:
            loss = loss * (1 + lam * (c_hat.detach() - r.float()).abs())
        if mu > 0:
            loss = loss + mu * F.smooth_l1_loss(c_hat, r.float(), reduction='none')
        return loss
    if method == 'ce':
        return F.nll_loss(log_p, r, reduction='none')
    if method == 'ls':
        q = torch.full_like(p, eps / n).scatter_(1, r.unsqueeze(1), 1 - eps + eps / n)
        return soft_ce(q)
    if method == 'sord':
        q = torch.softmax(-(ranks.unsqueeze(0) - r.float().unsqueeze(1)) ** 2, dim=1)
        return soft_ce(q)
    if method == 'mv':
        m = (p * ranks).sum(1)
        var = (p * (ranks.unsqueeze(0) - m.unsqueeze(1)) ** 2).sum(1)
        return F.nll_loss(log_p, r, reduction='none') + MV_LAMBDA_MEAN * 0.5 * (m - r.float()) ** 2 + MV_LAMBDA_VAR * var
    if method == 'cum':
        greater = (1 - p.cumsum(1))[:, :-1].clamp(1e-6, 1 - 1e-6)  # P(rank > k), k = 0..n-2
        target = (r.unsqueeze(1) > ranks[:-1].unsqueeze(0)).float()
        # Written out: F.binary_cross_entropy is refused under CUDA autocast (AMP)
        return -(target * greater.log() + (1 - target) * (1 - greater).log()).sum(1)
    if method == 'emd':
        y = F.one_hot(r, n).float()
        return ((p.cumsum(1) - y.cumsum(1))[:, :-1] ** 2).sum(1)
    raise ValueError(f'Unknown auxiliary method {method!r}; choose from {METHODS}')


def describe(method, beta, sigma, k_neighbors, mu, eps):
    if method == 'none':
        return 'none'
    extra = {'toral': f', psi={sigma}, K={k_neighbors}, mu={mu}', 'ls': f', eps={eps}'}.get(method, '')
    return f'{method} (beta={beta}{extra})'
