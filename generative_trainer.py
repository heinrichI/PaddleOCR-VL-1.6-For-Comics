import torch
from tqdm import tqdm
from transformers import Trainer
import torch.nn.functional as F

from bracket_metrics import aggregate_generation_metrics


class GenerativeEvalTrainer(Trainer):
    """Trainer whose held-out metrics use the inference-time greedy path."""

    def __init__(self, *args, generation_max_new_tokens=512, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation_max_new_tokens = generation_max_new_tokens

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Custom token-level weighted loss: accepts extra Trainer kwargs (e.g. num_items_in_batch).
        # expects `loss_weights` in inputs aligned with labels.
        labels = inputs.pop("labels", None)
        loss_weights = inputs.pop("loss_weights", None)
        # Move tensors to model device
        if labels is not None:
            labels = labels.to(model.device)
        if loss_weights is not None:
            loss_weights = loss_weights.to(model.device)

        # Forward to get logits
        outputs = model(**inputs, return_dict=True)
        logits = outputs.logits  # (batch, seq_len, vocab)

        if labels is None:
            loss = outputs.loss if hasattr(outputs, "loss") else torch.tensor(0.0, device=logits.device)
            return (loss, outputs) if return_outputs else loss

        # Shift for causal LM: predict token t from logits at t-1
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        if loss_weights is not None:
            shift_weights = loss_weights[..., 1:].contiguous().float()
        else:
            shift_weights = (shift_labels != -100).float()

        vocab_size = shift_logits.size(-1)
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        loss_flat = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
        loss_flat = loss_flat.view(shift_labels.shape)

        # zero out ignored positions and apply weights
        mask = (shift_labels != -100).float()
        weighted = loss_flat * mask * shift_weights
        denom = (mask * shift_weights).sum()
        loss = weighted.sum() / denom if denom.item() > 0 else weighted.sum()

        return (loss, outputs) if return_outputs else loss

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        self.model.eval()
        all_predictions, all_references = [], []
        total_loss = 0.0
        num_batches = 0

        try:
            for batch in tqdm(eval_dataloader, desc="Generation evaluation"):
                with torch.no_grad():
                    batch = self._prepare_inputs(batch)
                    outputs = self.model(**batch)
                    total_loss += outputs.loss.item()
                    num_batches += 1
                    for index, labels in enumerate(batch["labels"]):
                        target_positions = torch.where(labels != -100)[0]
                        if len(target_positions) == 0:
                            raise ValueError(f"Evaluation sample {len(all_references)} has no supervised reference tokens")
                        response_start = target_positions[0].item()
                        reference = self.processing_class.tokenizer.decode(labels[target_positions].tolist(), skip_special_tokens=True)
                        if not reference:
                            raise ValueError(f"Evaluation sample {len(all_references)} decodes to an empty reference")
                        prompt_ids = batch["input_ids"][index:index + 1, :response_start]
                        generation_inputs = {"input_ids": prompt_ids,
                                             "attention_mask": batch["attention_mask"][index:index + 1, :response_start],
                                             "max_new_tokens": self.generation_max_new_tokens,
                                             "do_sample": False, "use_cache": True}
                        for key in ("pixel_values", "image_grid_thw"):
                            if key in batch and batch[key] is not None:
                                generation_inputs[key] = batch[key]
                        generated = self.model.generate(**generation_inputs)
                        all_references.append(reference)
                        all_predictions.append(self.processing_class.tokenizer.decode(
                            generated[0, prompt_ids.shape[-1]:].tolist(), skip_special_tokens=True))
            generated_metrics = aggregate_generation_metrics(all_references, all_predictions)
            metrics = {
                f"{metric_key_prefix}_loss": total_loss / max(num_batches, 1),
                f"{metric_key_prefix}_cer": generated_metrics.cer,
                f"{metric_key_prefix}_accuracy": generated_metrics.exact_match_accuracy,
                f"{metric_key_prefix}_bracket_exact_accuracy": generated_metrics.bracket_exact_accuracy,
                f"{metric_key_prefix}_bracket_character_cer": generated_metrics.bracket_character_cer,
                f"{metric_key_prefix}_bracket_samples": generated_metrics.bracket_samples,
                f"{metric_key_prefix}_samples": generated_metrics.samples,
            }
            self.print_sample_predictions(all_predictions, all_references, num_samples=5)
            self.log(metrics)
            return metrics
        finally:
            self.model.train()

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
