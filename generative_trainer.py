import torch
from transformers import Trainer
from tqdm import tqdm
import evaluate
import numpy as np


class GenerativeEvalTrainer(Trainer):
    """Trainer that uses model.generate() for evaluation metrics."""

    def __init__(self, *args, generation_max_new_tokens=512, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation_max_new_tokens = generation_max_new_tokens
        self.cer_metric = evaluate.load("cer")

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        self.model.eval()
        all_predictions = []
        all_references = []
        total_loss = 0.0
        num_batches = 0

        print("\nRunning generation-based evaluation...")

        for batch_idx, batch in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
            with torch.no_grad():
                batch = self._prepare_inputs(batch)

                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                num_batches += 1

                labels = batch["labels"]
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]

                for i in range(len(labels)):
                    valid_mask = labels[i] != -100
                    valid_positions = torch.where(valid_mask)[0]

                    if len(valid_positions) == 0:
                        all_predictions.append("")
                        all_references.append("")
                        continue

                    response_start = valid_positions[0].item()
                    response_end = valid_positions[-1].item() + 1

                    reference_ids = labels[i, response_start:response_end]
                    reference = self.processing_class.tokenizer.decode(
                        reference_ids, skip_special_tokens=True
                    )
                    reference_clean = reference.lstrip(": ").lstrip(":")
                    all_references.append(reference_clean)

                    prompt_end = response_start
                    for offset in range(min(3, len(input_ids[i]) - response_start)):
                        pos = response_start + offset
                        token_id = input_ids[i, pos].item()
                        token_str = self.processing_class.tokenizer.decode([token_id])

                        if ":" in token_str:
                            prompt_end = pos + 1
                            if pos + 1 < len(input_ids[i]):
                                next_token = self.processing_class.tokenizer.decode(
                                    [input_ids[i, pos + 1].item()]
                                )
                                if next_token.strip() == "" or next_token in [" ", "\n"]:
                                    prompt_end = pos + 2
                            break
                        elif token_str.strip() and token_str.strip().isalnum():
                            break

                    prompt_ids = input_ids[i, :prompt_end].unsqueeze(0)
                    prompt_mask = attention_mask[i, :prompt_end].unsqueeze(0)

                    gen_kwargs = {
                        "input_ids": prompt_ids,
                        "attention_mask": prompt_mask,
                        "max_new_tokens": self.generation_max_new_tokens,
                        "do_sample": False,
                        "use_cache": True,
                    }

                    if "pixel_values" in batch and batch["pixel_values"] is not None:
                        gen_kwargs["pixel_values"] = batch["pixel_values"]
                    if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                        gen_kwargs["image_grid_thw"] = batch["image_grid_thw"]

                    try:
                        generated = self.model.generate(**gen_kwargs)
                        new_tokens = generated[0, prompt_end:]
                        prediction = self.processing_class.tokenizer.decode(
                            new_tokens, skip_special_tokens=True
                        )
                        all_predictions.append(prediction)
                    except Exception as e:
                        print(f"Generation error: {e}")
                        all_predictions.append("")

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        pred_clean = ["".join(p.split()) for p in all_predictions]
        ref_clean = ["".join(r.split()) for r in all_references]

        valid_pairs = [(p, r) for p, r in zip(pred_clean, ref_clean) if r]
        if valid_pairs:
            pred_clean_filtered = [p for p, r in valid_pairs]
            ref_clean_filtered = [r for p, r in valid_pairs]
        else:
            pred_clean_filtered, ref_clean_filtered = [], []

        if len(pred_clean_filtered) > 0:
            cer = self.cer_metric.compute(
                predictions=pred_clean_filtered,
                references=ref_clean_filtered,
            )
            accuracy = np.mean(
                [p == r for p, r in zip(pred_clean_filtered, ref_clean_filtered)]
            )
        else:
            cer = 1.0
            accuracy = 0.0

        metrics = {
            f"{metric_key_prefix}_loss": avg_loss,
            f"{metric_key_prefix}_cer": cer,
            f"{metric_key_prefix}_accuracy": accuracy,
            f"{metric_key_prefix}_samples": len(all_predictions),
        }

        print(f"\n[RESULTS] CER: {cer:.4f}, Accuracy: {accuracy:.4f}")
        self.print_sample_predictions(all_predictions, all_references, num_samples=5)

        self.log(metrics)
        self.model.train()

        return metrics

    def print_sample_predictions(self, predictions, references, num_samples=5):
        """Print sample predictions for qualitative analysis (only errors)."""
        print("\n" + "=" * 80)
        print("SAMPLE PREDICTIONS (ERRORS ONLY)")
        print("=" * 80)

        errors = []
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            if pred.replace(" ", "") != ref.replace(" ", ""):
                errors.append((i, pred, ref))

        if not errors:
            print("\nNo errors found! All predictions match references.")
            return

        print(f"\nTotal errors: {len(errors)} / {len(predictions)}")

        for idx, (i, pred, ref) in enumerate(errors[:num_samples]):
            print(f"\nError {idx + 1} (Sample #{i + 1}):")
            print(f"  Reference: {ref[:100]}{'...' if len(ref) > 100 else ''}")
            print(f"  Predicted: {pred[:100]}{'...' if len(pred) > 100 else ''}")

        if len(errors) > num_samples:
            print(f"\n... and {len(errors) - num_samples} more errors")
