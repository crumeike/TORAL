"""RT-DETR classification loss with K-neighbor Gaussian ordinal targets and an ordinal-distance penalty.

Implements Eqs. 2-4, S2-S3 and S5 of the paper (penalty applied per matched query) by replacing the `_get_loss_class` method of
Ultralytics' RT-DETR criterion. The replacement is applied to every decoder layer and
the denoising branch, since they all call the same method.

Ordinal distances are computed on the damage rank (DS0..DS4), not the label index; see
toral/classes.py. With K=0 and lambda=0 this is focal loss with IoU-scaled one-hot targets,
which is the RT-DETR baseline in this repository.
"""

import torch
import torch.nn.functional as F

from toral.classes import rank_tensor
from toral.ordinal_aux import describe, ordinal_aux_loss


def create_soft_ordinal_targets(true_class_idx, class_rank, sigma, k_neighbors):
    """Truncated, normalized Gaussian targets w_k / sum_j w_j over damage ranks (Eqs. 2-4, before scaling by s).

    Args:
        true_class_idx: [N] label indices
        class_rank: [nc] damage rank of each label index
    """
    true_rank = class_rank[true_class_idx.long()]
    distances = class_rank.unsqueeze(0) - true_rank.unsqueeze(1)

    weights = torch.exp(-(distances ** 2) / (2 * sigma ** 2))
    weights = torch.where(distances.abs() <= k_neighbors, weights, torch.zeros_like(weights))
    return weights / (weights.sum(dim=1, keepdim=True) + 1e-8)


def focal_loss_elementwise(pred, label, gamma, alpha):
    """Ultralytics' FocalLoss before its final reduction: [bs, nq, nc] losses."""
    loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
    pred_prob = pred.sigmoid()
    p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
    loss = loss * (1.0 - p_t) ** gamma
    alpha = torch.as_tensor(alpha, device=pred.device, dtype=pred.dtype)
    if (alpha > 0).any():
        loss = loss * (label * alpha + (1 - label) * (1 - alpha))
    return loss


class OrdinalClassLoss:
    """Replacement for RTDETRDetectionLoss._get_loss_class (same signature).

    A module-level class rather than a closure so the criterion stays picklable: Ultralytics
    deep-copies and saves the model, criterion included, when it recovers from a NaN loss.
    """

    def __init__(self, criterion, nc, k_neighbors, sigma, alpha, aux, beta, aux_sigma, aux_k, mu, ls_eps):
        self.criterion, self.nc = criterion, nc
        self.k_neighbors, self.sigma, self.alpha = k_neighbors, sigma, alpha
        self.aux, self.beta, self.aux_sigma, self.aux_k, self.mu, self.ls_eps = aux, beta, aux_sigma, aux_k, mu, ls_eps

    def __call__(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        nc, criterion = self.nc, self.criterion
        bs, nq = pred_scores.shape[:2]
        name_class = f"loss_class{postfix}"
        class_rank = rank_tensor(pred_scores.device)

        if self.k_neighbors > 0:
            targets_flat = targets.reshape(-1)
            valid_mask = targets_flat < nc  # index nc is background
            soft_targets = torch.zeros((bs * nq, nc), device=pred_scores.device)
            if valid_mask.sum() > 0:
                soft_targets[valid_mask] = create_soft_ordinal_targets(
                    targets_flat[valid_mask], class_rank, self.sigma, self.k_neighbors
                )
            soft_targets = soft_targets.reshape(bs, nq, nc)
        else:
            one_hot = torch.zeros((bs, nq, nc + 1), dtype=torch.int64, device=targets.device)
            one_hot.scatter_(2, targets.unsqueeze(-1), 1)
            soft_targets = one_hot[..., :-1].float()

        # Scale by the matched IoU s (Eq. 4)
        soft_targets = gt_scores.view(bs, nq, 1) * soft_targets

        # Focal loss with soft targets (Eq. S2), kept per element so the penalty can weight each query
        loss_elem = focal_loss_elementwise(pred_scores, soft_targets, criterion.fl.gamma, criterion.fl.alpha)

        # Ordinal-distance penalty, applied per matched query as YOLO applies it per positive
        # anchor (Eqs. S3 and S5); background queries keep a factor of 1.
        if self.alpha > 0:
            valid_mask = targets < nc
            if valid_mask.sum() > 0:
                # Detached: the penalty is a scalar multiplier on the loss, not a training objective.
                pred_probs = F.softmax(pred_scores.detach(), dim=-1)
                pred_rank_soft = (pred_probs * class_rank).sum(dim=-1)
                penalty = torch.ones((bs, nq), device=pred_scores.device, dtype=loss_elem.dtype)
                true_rank = class_rank[targets[valid_mask].long()]
                penalty[valid_mask] = 1.0 + self.alpha * torch.abs(pred_rank_soft[valid_mask] - true_rank)
                loss_elem = loss_elem * penalty.unsqueeze(-1)

        # Same reduction as Ultralytics' FocalLoss (.mean(1).sum()) and DETR normalization
        loss_cls = loss_elem.mean(1).sum() / (max(num_gts, 1) / nq)

        # Auxiliary ordinal loss on the softmax view of the matched queries' class logits
        if self.aux != 'none':
            matched = targets < nc
            if matched.any():
                aux_loss = ordinal_aux_loss(pred_scores[matched], targets[matched], self.aux,
                                            self.aux_sigma, self.aux_k, self.mu, self.ls_eps)
                loss_cls = loss_cls + self.beta * aux_loss.mean()

        return {name_class: loss_cls.squeeze() * criterion.loss_gain["class"]}


def inject_ordinal_loss_rtdetr(trainer, k_neighbors=1, sigma=0.5, alpha=0.0,
                               aux='none', beta=1.0, aux_sigma=0.5, aux_k=1, mu=0.0, ls_eps=0.1):
    """Install the ordinal classification loss into an RT-DETR trainer (call from on_train_start).

    aux adds an auxiliary ordinal loss on the matched queries' softmax view (toral/ordinal_aux.py),
    weighted by beta; 'none' disables it.
    """
    if k_neighbors < 0 or alpha < 0:
        raise ValueError("k_neighbors and alpha must be non-negative")

    criterion = trainer.model.init_criterion()
    trainer.model.criterion = criterion
    criterion._get_loss_class = OrdinalClassLoss(criterion, trainer.data['nc'], k_neighbors, sigma, alpha,
                                                 aux, beta, aux_sigma, aux_k, mu, ls_eps)
    print(f"Ordinal loss (RT-DETR): sigma={sigma}, K={k_neighbors}, lambda={alpha}, "
          f"aux={describe(aux, beta, aux_sigma, aux_k, mu, ls_eps)}")
    return trainer
