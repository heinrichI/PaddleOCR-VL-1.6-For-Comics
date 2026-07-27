"""
Metrics computation for PaddleOCR-VL evaluation.

Provides CER (Character Error Rate) and accuracy metrics
for evaluating OCR model performance during training.
"""

import evaluate
import numpy as np


class OCRMetrics:
    """Compute CER and accuracy metrics for OCR evaluation."""

    def __init__(self, processor):
        self.cer_metric = evaluate.load("cer")
        self.processor = processor

    def compute_cer(self, pred):
        """
        Compute CER and accuracy from predictions.
        Handles response boundary detection for proper comparison.
        """
        label_ids = pred.label_ids
        pred_ids = pred.predictions

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        if len(pred_ids.shape) == 3:
            pred_ids = np.argmax(pred_ids, axis=-1)

        batch_pred_strs = []
        batch_label_strs = []

        for i in range(len(label_ids)):
            valid_mask = label_ids[i] != -100
            valid_positions = np.where(valid_mask)[0]

            if len(valid_positions) == 0:
                batch_pred_strs.append("")
                batch_label_strs.append("")
                continue

            response_start = valid_positions[0]
            response_end = valid_positions[-1] + 1

            pred_start = max(0, response_start - 1)
            pred_end = response_end - 1

            if pred_start < pred_end:
                pred_tokens = pred_ids[i][pred_start:pred_end]
                pred_str = self.processor.tokenizer.decode(
                    pred_tokens, skip_special_tokens=True
                )
            else:
                pred_str = ""

            label_tokens = label_ids[i][response_start:response_end]
            label_tokens = np.where(
                label_tokens == -100,
                self.processor.tokenizer.pad_token_id,
                label_tokens,
            )
            label_str = self.processor.tokenizer.decode(
                label_tokens, skip_special_tokens=True
            )

            batch_pred_strs.append(pred_str)
            batch_label_strs.append(label_str)

            if i == 0:
                print(f"\n[DEBUG] First sample:")
                print(f"  Label: {label_str[:100]}...")
                print(f"  Pred:  {pred_str[:100]}...")

        cer = self.cer_metric.compute(
            predictions=batch_pred_strs,
            references=batch_label_strs,
        )

        accuracy = np.mean(
            [
                p.replace(" ", "") == r.replace(" ", "")
                for p, r in zip(batch_pred_strs, batch_label_strs)
            ]
        )

        return {"cer": cer, "accuracy": accuracy}
