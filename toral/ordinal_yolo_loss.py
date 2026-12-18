"""YOLO detection loss with K-neighbor Gaussian ordinal targets and an ordinal-distance penalty.

Implements Eqs. 2-4 and S1, S3-S4 of the paper on top of Ultralytics' v8DetectionLoss.
Ordinal distances are computed on the damage rank (DS0..DS4), not the label index;
see toral/classes.py.
"""

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from toral.classes import rank_tensor
from toral.ordinal_aux import describe, ordinal_aux_loss


class OrdinalDetectionLoss(v8DetectionLoss):
    """
    Args:
        model: Ultralytics detection model
        sigma: Gaussian width psi (Eq. 2)
        k_neighbors: truncation radius K (Eq. 3); 0 disables soft targets (one-hot BCE)
        alpha: ordinal-distance penalty weight lambda (Eq. S4); 0 disables the penalty
        aux: auxiliary ordinal loss on the foreground anchors' softmax view (toral/ordinal_aux.py);
            'none' disables it. beta weights it; aux_sigma, aux_k, mu, ls_eps are its parameters.
    """

    def __init__(self, model, sigma=0.5, k_neighbors=0, alpha=0.0,
                 aux='none', beta=1.0, aux_sigma=0.5, aux_k=1, mu=0.0, ls_eps=0.1):
        super().__init__(model)
        self.sigma = sigma
        self.k_neighbors = k_neighbors
        self.alpha = alpha
        self.aux, self.beta, self.aux_sigma, self.aux_k, self.mu, self.ls_eps = aux, beta, aux_sigma, aux_k, mu, ls_eps
        self.class_rank = rank_tensor(self.device)  # damage rank of each class index
        if self.class_rank.numel() != self.nc:
            raise ValueError(f"Rank mapping has {self.class_rank.numel()} classes, model has {self.nc}")
        print(f"Ordinal loss (YOLO): sigma={sigma}, K={k_neighbors}, lambda={alpha}, "
              f"aux={describe(aux, beta, aux_sigma, aux_k, mu, ls_eps)}")

    def create_soft_ordinal_targets(self, target_scores, gt_labels, target_gt_idx, fg_mask, batch_size):
        """Replace the scaled one-hot target of each foreground anchor with s * w_k / sum_j w_j (Eq. 4)."""
        soft_targets = target_scores.clone()

        for b in range(batch_size):
            img_fg_mask = fg_mask[b]
            if img_fg_mask.sum() == 0:
                continue

            img_gt_labels = gt_labels[b].squeeze(-1)
            img_target_idx = target_gt_idx[b][img_fg_mask].long().clamp(0, len(img_gt_labels) - 1)
            true_classes = img_gt_labels[img_target_idx]
            fg_anchor_indices = torch.where(img_fg_mask)[0]

            for i, true_class in enumerate(true_classes):
                if true_class < 0:
                    continue

                # Gaussian weights over damage ranks (Eq. 2)
                true_rank = self.class_rank[int(true_class)]
                distances = torch.abs(self.class_rank - true_rank)
                weights = torch.exp(-(distances ** 2) / (2 * self.sigma ** 2))

                # K-neighbor truncation (Eq. 3)
                weights[distances > self.k_neighbors] = 0.0

                # Normalize over the non-zero support
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                else:
                    weights = torch.zeros_like(weights)
                    weights[int(true_class)] = 1.0

                # Scale by the task-aligned assignment strength s (Eq. 4)
                anchor_idx = fg_anchor_indices[i]
                strength = target_scores[b, anchor_idx].sum()
                soft_targets[b, anchor_idx] = weights.to(soft_targets.dtype) * strength

        return soft_targets

    def __call__(self, preds, batch):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds

        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum_box = max(target_scores.sum(), 1)

        # Classification loss (Eq. S1)
        if self.k_neighbors <= 0:
            target_scores_sum_cls = max(target_scores.sum(), 1)
            bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        else:
            soft_target_scores = self.create_soft_ordinal_targets(
                target_scores, gt_labels, target_gt_idx, fg_mask, batch_size
            )
            target_scores_sum_cls = max(soft_target_scores.sum(), 1)
            bce_loss = self.bce(pred_scores, soft_target_scores.to(dtype))

        # Ordinal-distance penalty, applied per positive anchor (Eqs. S3-S4)
        if self.alpha > 0 and fg_mask.sum().item() > 0:
            ordinal_penalty = torch.ones_like(bce_loss)

            for b in range(batch_size):
                img_fg_mask = fg_mask[b]
                if img_fg_mask.sum() == 0:
                    continue

                img_gt_labels = gt_labels[b].squeeze(-1)
                img_target_idx = target_gt_idx[b][img_fg_mask].long().clamp(0, len(img_gt_labels) - 1)
                true_classes = img_gt_labels[img_target_idx]

                # c_hat = sum_k rank(k) * softmax(z)_k  (Eq. S3), an expected rank as for RT-DETR.
                # Detached: the penalty is a scalar multiplier on the loss, not a training objective.
                fg_preds = pred_scores[b, img_fg_mask].detach().softmax(dim=-1)
                pred_rank_soft = (fg_preds * self.class_rank.to(fg_preds.dtype)).sum(dim=1)
                fg_anchor_indices = torch.where(img_fg_mask)[0]

                for i, (true_cls, pred_soft) in enumerate(zip(true_classes, pred_rank_soft)):
                    if true_cls < 0:
                        continue
                    distance = torch.abs(pred_soft - self.class_rank[int(true_cls)])
                    ordinal_penalty[b, fg_anchor_indices[i]] *= 1.0 + self.alpha * distance

            loss[1] = (bce_loss * ordinal_penalty).sum() / target_scores_sum_cls
        else:
            loss[1] = bce_loss.sum() / target_scores_sum_cls

        # Auxiliary ordinal loss on the softmax view of the foreground anchors' class logits
        if self.aux != 'none' and fg_mask.any():
            aux = ordinal_aux_loss(pred_scores[fg_mask], target_labels[fg_mask], self.aux,
                                   self.aux_sigma, self.aux_k, self.mu, self.ls_eps)
            loss[1] = loss[1] + self.beta * aux.mean()

        # Box and DFL losses are unchanged
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum_box, fg_mask
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss.sum() * batch_size, loss.detach()
