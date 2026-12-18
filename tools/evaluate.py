"""Evaluate a trained run on the TORAL test split: detection, ordinal and efficiency metrics.

Example:
    python tools/evaluate.py --run_dir runs/rtdetr-l/20260102_135449_ordinal_k

Writes <run_dir>/validation/val_<timestamp>/ with ordinal_metrics.json, evaluation_report.txt,
validation_config.json and an ordinal confusion-matrix figure.

Confusion matrices follow Ultralytics' orientation: rows = predicted class, columns = true class.
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repository root, for the toral package

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from ultralytics import RTDETR, YOLO

from toral.classes import CLASS_NAMES_ORDINAL, RANK_TO_MODEL


class OrdinalEvaluator:
    def __init__(self, model_path, data_yaml_path, results_dir, model_type='yolo'):
        self.model_path = Path(model_path)
        self.data_yaml_path = Path(data_yaml_path)
        self.results_dir = Path(results_dir)
        self.model_type = model_type.lower()

        if self.model_type == 'yolo':
            self.model = YOLO(str(model_path))
        elif self.model_type == 'rtdetr':
            self.model = RTDETR(str(model_path))
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.class_names_ordered = CLASS_NAMES_ORDINAL
        self.new_order = RANK_TO_MODEL  # reorder model classes to DS0..DS4
        print(f"Loaded {model_type.upper()} model from {model_path}: {self.model.names}")

    def run_validation(self, conf_threshold=0.25, iou_threshold=0.1, batch_size=16, augment=True, split='test'):
        val_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        val_dir = self.results_dir / 'validation' / f'val_{val_timestamp}'
        val_dir.mkdir(parents=True, exist_ok=True)
        agnostic_nms = False

        val_results = self.model.val(
            data=str(self.data_yaml_path),
            split=split,
            plots=True,
            project=str(self.results_dir / 'validation'),
            name=f'val_{val_timestamp}',
            exist_ok=True,
            save_txt=True,
            save_conf=True,
            save_json=True,
            conf=conf_threshold,
            iou=iou_threshold,
            batch=batch_size,
            augment=augment,
            verbose=True,
            agnostic_nms=agnostic_nms,
        )

        val_config = {
            'model_path': str(self.model_path),
            'model_type': self.model_type,
            'data_yaml_path': str(self.data_yaml_path),
            'split': split,
            'conf_threshold': conf_threshold,
            'iou_threshold': iou_threshold,
            'batch_size': batch_size,
            'augment': augment,
            'timestamp': val_timestamp,
            'agnostic_nms': agnostic_nms,
        }
        with open(val_dir / 'validation_config.json', 'w') as f:
            json.dump(val_config, f, indent=4)

        return val_results, val_timestamp

    def compute_ordinal_metrics(self, val_results):
        # Ultralytics matrix is (nc+1, nc+1) with rows = predicted, columns = true; drop background
        cm = val_results.confusion_matrix.matrix[:5, :5]
        cm_reordered = cm[self.new_order, :][:, self.new_order]

        true_labels, pred_labels = [], []
        for p in range(5):
            for t in range(5):
                count = int(cm_reordered[p, t])
                pred_labels.extend([p] * count)
                true_labels.extend([t] * count)
        true_labels = np.array(true_labels)
        pred_labels = np.array(pred_labels)

        if len(true_labels) == 0:
            print("No matched detections found")
            return None

        # MAOE (Eq. 10) and Ordinal Top-1 (Eq. 11, k=1)
        ordinal_errors = np.abs(pred_labels - true_labels)
        maoe = ordinal_errors.mean()
        ordinal_top1_acc = (ordinal_errors <= 1).mean()

        per_class_ordinal_acc = {}
        for i, class_name in enumerate(self.class_names_ordered):
            mask = true_labels == i
            per_class_ordinal_acc[class_name] = (ordinal_errors[mask] <= 1).mean() if mask.sum() > 0 else np.nan

        # Per-class detection metrics are stored in the order of ap_class_index
        ap_index = [int(c) for c in val_results.box.ap_class_index]

        def per_class(values):
            by_model_class = {c: float(v) for c, v in zip(ap_index, values)}
            return {self.class_names_ordered[r]: by_model_class.get(self.new_order[r], float('nan')) for r in range(5)}

        metrics = {
            'mAP@0.5': float(val_results.box.map50),
            'mAP@0.5:0.95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
            'f1_score': float(val_results.box.f1.mean()),
            'per_class_f1': per_class(val_results.box.f1),
            'per_class_AP50': per_class(val_results.box.ap50),
            'MAOE': float(maoe),
            'ordinal_top1_accuracy': float(ordinal_top1_acc),
            'per_class_ordinal_accuracy': per_class_ordinal_acc,
            'confusion_matrix_ordered': cm_reordered.tolist(),  # rows = predicted, columns = true, DS0..DS4
            'confusion_matrix_original': cm.tolist(),
            'total_matched_detections': int(len(true_labels)),
            'class_distribution': {
                self.class_names_ordered[i]: int((true_labels == i).sum()) for i in range(5)
            },
        }

        print(f"mAP@0.5={metrics['mAP@0.5']:.4f}  F1={metrics['f1_score']:.4f}  "
              f"MAOE={metrics['MAOE']:.4f}  Ordinal Top-1={metrics['ordinal_top1_accuracy']:.4f}")
        return metrics

    def compute_efficiency_metrics(self, val_results):
        params_m = sum(p.numel() for p in self.model.model.parameters()) / 1e6
        model_size_mb = self.model_path.stat().st_size / (1024 * 1024)
        inference_time_ms = val_results.speed['inference']
        fps = 1000 / inference_time_ms if inference_time_ms > 0 else 0
        return {
            'params_M': float(params_m),
            'model_size_MB': float(model_size_mb),
            'inference_time_ms': float(inference_time_ms),
            'fps': float(fps),
        }

    def plot_ordinal_confusion_matrix(self, conf_matrix, output_path, figsize=(12, 10)):
        """Rows = predicted damage state, columns = true damage state; each column (true class) sums to 1."""
        plt.figure(figsize=figsize)
        with np.errstate(divide='ignore', invalid='ignore'):
            conf_matrix_norm = np.nan_to_num(conf_matrix.astype('float') / conf_matrix.sum(axis=0)[np.newaxis, :])

        n = len(self.class_names_ordered)
        ordinal_dist_matrix = np.array([[abs(i - j) / (n - 1) for j in range(n)] for i in range(n)])
        cmap = plt.get_cmap('RdYlGn_r')

        ax = plt.gca()
        ax.imshow(ordinal_dist_matrix, cmap=cmap, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{conf_matrix_norm[i, j]:.2f}', ha="center", va="center",
                        color='black', fontsize=19, fontweight='bold')

        labels = ['DS0', 'DS1', 'DS2', 'DS3', 'DS4']
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.grid(False)
        ax.tick_params(axis='both', which='both', length=0)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=19)
        plt.setp(ax.get_yticklabels(), fontsize=19)
        plt.ylabel('Predicted Damage State', fontsize=20, fontweight='bold')
        plt.xlabel('True Damage State', fontsize=20, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(1.0)

        legend_elements = [
            Patch(facecolor=cmap(0.0), label='Correct'),
            Patch(facecolor=cmap(0.25), label='Off by 1'),
            Patch(facecolor=cmap(0.5), label='Off by 2'),
            Patch(facecolor=cmap(0.75), label='Off by 3'),
            Patch(facecolor=cmap(1.0), label='Off by 4'),
        ]
        plt.legend(handles=legend_elements, bbox_to_anchor=(1.21, 1.01), loc='upper right', frameon=False, fontsize=15)
        plt.tight_layout()
        plt.savefig(output_path, dpi=600, bbox_inches='tight')
        plt.close()

    def generate_evaluation_report(self, metrics, val_timestamp):
        report_path = self.results_dir / 'validation' / f'val_{val_timestamp}' / 'evaluation_report.txt'
        line = "=" * 70 + "\n"
        with open(report_path, 'w') as f:
            f.write(line + "ORDINAL DAMAGE DETECTION EVALUATION REPORT\n" + line + "\n")
            f.write(f"Model: {self.model_path}\nModel Type: {self.model_type.upper()}\n")
            f.write(f"Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write(line + "STANDARD DETECTION METRICS\n" + line)
            for key in ['mAP@0.5', 'mAP@0.5:0.95', 'precision', 'recall', 'f1_score']:
                f.write(f"{key:15s} {metrics[key]:.4f}\n")
            f.write("\nPer-Class F1 / AP@0.5:\n")
            for cls_name, val in metrics['per_class_f1'].items():
                f.write(f"  {cls_name:20s}: {val:.4f} / {metrics['per_class_AP50'][cls_name]:.4f}\n")

            f.write("\n" + line + "ORDINAL-AWARE METRICS\n" + line)
            f.write(f"Mean Absolute Ordinal Error (MAOE): {metrics['MAOE']:.4f}\n")
            f.write(f"Ordinal Top-1 Accuracy (±1 class):  {metrics['ordinal_top1_accuracy']:.4f}\n\n")
            f.write("Per-Class Ordinal Accuracy (±1 class, by true class):\n")
            for cls_name, acc in metrics['per_class_ordinal_accuracy'].items():
                f.write(f"  {cls_name:20s}: {acc:.4f}\n")

            f.write("\n" + line + "EFFICIENCY METRICS\n" + line)
            f.write(f"Parameters (M):       {metrics['params_M']:.2f}\n")
            f.write(f"Model Size (MB):      {metrics['model_size_MB']:.2f}\n")
            f.write(f"Inference Time (ms):  {metrics['inference_time_ms']:.2f}\n")
            f.write(f"FPS:                  {metrics['fps']:.1f}\n")

            f.write("\n" + line + "CLASS DISTRIBUTION\n" + line)
            f.write(f"Total Matched Detections (by true class): {metrics['total_matched_detections']}\n\n")
            for cls_name, count in metrics['class_distribution'].items():
                f.write(f"  {cls_name:20s}: {count:5d}\n")

    def evaluate(self, conf_threshold=0.25, iou_threshold=0.1, batch_size=16, augment=True, split='test'):
        val_results, val_timestamp = self.run_validation(conf_threshold, iou_threshold, batch_size, augment, split)

        metrics = self.compute_ordinal_metrics(val_results)
        if metrics is None:
            return None
        metrics.update(self.compute_efficiency_metrics(val_results))

        val_dir = self.results_dir / 'validation' / f'val_{val_timestamp}'
        self.plot_ordinal_confusion_matrix(np.array(metrics['confusion_matrix_ordered']),
                                           val_dir / 'ordinal_confusion_matrix.png')
        self.generate_evaluation_report(metrics, val_timestamp)
        with open(val_dir / 'ordinal_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)

        print(f"Results saved to {val_dir}")
        return metrics


def find_weights(run_dir):
    candidates = sorted(Path(run_dir).glob('training*/weights/best.pt'))
    if not candidates:
        raise FileNotFoundError(f"No training*/weights/best.pt under {run_dir}")
    return candidates[-1]


def main():
    parser = argparse.ArgumentParser(description='Evaluate a TORAL run')
    parser.add_argument('--run_dir', required=True, help='Run folder created by train.py')
    parser.add_argument('--weights', default=None, help='Defaults to <run_dir>/training*/weights/best.pt')
    parser.add_argument('--data', default=str(_Path(__file__).resolve().parents[1] / 'data' / 'toral.yaml'))
    parser.add_argument('--split', default='test')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.1, help='NMS IoU threshold')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--no_augment', dest='augment', action='store_false', help='Disable test-time augmentation')
    args = parser.parse_args()

    weights = args.weights or find_weights(args.run_dir)
    model_type = 'rtdetr' if 'rtdetr' in str(Path(args.run_dir).resolve()).lower() else 'yolo'
    OrdinalEvaluator(weights, args.data, args.run_dir, model_type).evaluate(
        conf_threshold=args.conf, iou_threshold=args.iou, batch_size=args.batch,
        augment=args.augment, split=args.split,
    )


if __name__ == '__main__':
    main()
