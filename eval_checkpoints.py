import os
import sys
from datetime import datetime
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from image_caption_dataset import ImageCaptionDataset

load_dotenv()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = os.environ.get("MODEL_PATH")
# EVAL_DATA_PATH = os.environ.get("EVAL_DATA_PATH")
EVAL_DATA_PATH = "j:/Comic translate/PaddleOCR-VL-For-Manga/data/train"

if not MODEL_PATH:
    print("ERROR: MODEL_PATH environment variable is required")
    sys.exit(1)
if not EVAL_DATA_PATH:
    print("ERROR: EVAL_DATA_PATH environment variable is required")
    sys.exit(1)


def collate_fn(batch):
    images = [sample["images"] for sample in batch]
    user_messages = [[sample["messages"][0]] for sample in batch]
    full_messages = [sample["messages"] for sample in batch]
    return {
        "images": images,
        "user_messages": user_messages,
        "full_messages": full_messages,
    }


def generate_predictions(model, processor, dataloader, max_new_tokens=1024):
    model.eval()
    predictions = []
    references = []

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Evaluating"):
            for msgs in batch["full_messages"]:
                assistant_content = msgs[1]["content"]
                if isinstance(assistant_content, list):
                    reference_text = assistant_content[0]["text"]
                else:
                    reference_text = assistant_content
                references.append(reference_text)

            texts = processor.apply_chat_template(
                batch["user_messages"], tokenize=False, add_generation_prompt=True
            )

            inputs = processor(
                text=texts,
                images=batch["images"],
                return_tensors="pt",
                padding=True,
                max_length=2048,
            )
            inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = generated[:, input_length:]
            pred_texts = processor.batch_decode(generated_tokens, skip_special_tokens=True)
            predictions.extend(pred_texts)

    return predictions, references


def compute_cer(predictions, references):
    """Compute Character Error Rate manually"""
    total_chars = 0
    total_errors = 0
    
    for pred, ref in zip(predictions, references):
        pred_clean = "".join(pred.split())
        ref_clean = "".join(ref.split())
        
        total_chars += len(ref_clean)
        
        # Levenshtein distance for CER
        m, n = len(pred_clean), len(ref_clean)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_clean[i-1] == ref_clean[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        total_errors += dp[m][n]
    
    cer = total_errors / total_chars if total_chars > 0 else 0.0
    return cer


def compute_specific_cer(predictions, references, target_chars):
    """Compute CER for specific characters only"""
    total_chars = 0
    total_errors = 0
    
    for pred, ref in zip(predictions, references):
        pred_clean = "".join(pred.split())
        ref_clean = "".join(ref.split())
        
        # Filter to only target characters
        pred_filtered = "".join(c for c in pred_clean if c in target_chars)
        ref_filtered = "".join(c for c in ref_clean if c in target_chars)
        
        total_chars += len(ref_filtered)
        
        # Skip if no target characters in reference
        if len(ref_filtered) == 0:
            continue
        
        # Levenshtein distance for CER
        m, n = len(pred_filtered), len(ref_filtered)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_filtered[i-1] == ref_filtered[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        total_errors += dp[m][n]
    
    cer = total_errors / total_chars if total_chars > 0 else 0.0
    return cer, total_chars

def compute_metrics(predictions, references):
    predictions_clean = ["".join(text.split()) for text in predictions]
    references_clean = ["".join(text.split()) for text in references]

    cer = compute_cer(predictions_clean, references_clean)
    accuracy = (np.array(predictions_clean) == np.array(references_clean)).mean()

    # Calculate specific CER for punctuation symbols
    target_symbols = ["[", "]", "!", "?"]
    
    # Individual CER for each symbol
    cer_open_bracket, count_open_bracket = compute_specific_cer(predictions_clean, references_clean, "[")
    cer_close_bracket, count_close_bracket = compute_specific_cer(predictions_clean, references_clean, "]")
    cer_exclamation, count_exclamation = compute_specific_cer(predictions_clean, references_clean, "!")
    cer_question, count_question = compute_specific_cer(predictions_clean, references_clean, "?")
    
    # Combined CER for all symbols
    cer_combined, count_combined = compute_specific_cer(predictions_clean, references_clean, "".join(target_symbols))

    return {
        "cer": cer,
        "accuracy": accuracy,
        "num_samples": len(predictions),
        "cer_open_bracket": cer_open_bracket,
        "cer_close_bracket": cer_close_bracket,
        "cer_exclamation": cer_exclamation,
        "cer_question": cer_question,
        "cer_combined": cer_combined,
        "count_open_bracket": count_open_bracket,
        "count_close_bracket": count_close_bracket,
        "count_exclamation": count_exclamation,
        "count_question": count_question,
        "count_combined": count_combined,
    }


def main():
    batch_size = 1
    max_new_tokens = 1024

    print("=" * 60)
    print("CHECKPOINTs EVALUATION")
    print("=" * 60)
    print(f"Model (processor): {MODEL_PATH}")
    print(f"Dataset: {EVAL_DATA_PATH}")
    print(f"Device: {DEVICE}")

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

    dataset = ImageCaptionDataset(EVAL_DATA_PATH)
    print(f"Dataset loaded: {len(dataset)} samples")

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    checkpoints = [
        "./train-0.0006",
        "./output_braket/best_model",
        "./output_braket/checkpoint-2200",
        "./output_braket/checkpoint-2400",
        "./output_braket/checkpoint-2600",
        "./output_braket/checkpoint-2800",
        "./output_braket/checkpoint-2848",
        "./output/checkpoint-400",
        "./output/checkpoint-600",
        "./output/checkpoint-800",
        "./output/checkpoint-1000",
        "./output/checkpoint-1200",
        "./output/checkpoint-1400",
        "./output/checkpoint-1600",
        "./output/checkpoint-1800",
        "./output/checkpoint-2000",
        "./output/checkpoint-2200",
        "./output/checkpoint-2400",
        "./output/checkpoint-2600",
        "./output/checkpoint-2752",
    ]

    results_log = []

    for checkpoint_path in checkpoints:
        print(f"\n{'=' * 60}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"{'=' * 60}")

        if not Path(checkpoint_path).exists():
            print(f"  SKIP: not found")
            continue

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
        ).to(DEVICE).eval()

        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = processor.tokenizer.eos_token_id

        predictions, references = generate_predictions(model, processor, dataloader, max_new_tokens)

        metrics = compute_metrics(predictions, references)

        print(f"\nResults:")
        print(f"  Samples:  {metrics['num_samples']}")
        print(f"  Overall CER:      {metrics['cer']:.4f}")
        print(f"  Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
        print(f"  CER [ :           {metrics['cer_open_bracket']:.4f} ({metrics['count_open_bracket']} chars)")
        print(f"  CER ] :           {metrics['cer_close_bracket']:.4f} ({metrics['count_close_bracket']} chars)")
        print(f"  CER ! :           {metrics['cer_exclamation']:.4f} ({metrics['count_exclamation']} chars)")
        print(f"  CER ? :           {metrics['cer_question']:.4f} ({metrics['count_question']} chars)")
        print(f"  Combined CER [ ] ! ?: {metrics['cer_combined']:.4f} ({metrics['count_combined']} chars)")

        results_log.append({
            "checkpoint": checkpoint_path,
            "cer": metrics["cer"],
            "accuracy": metrics["accuracy"],
            "samples": metrics["num_samples"],
            "cer_open_bracket": metrics["cer_open_bracket"],
            "cer_close_bracket": metrics["cer_close_bracket"],
            "cer_exclamation": metrics["cer_exclamation"],
            "cer_question": metrics["cer_question"],
            "cer_combined": metrics["cer_combined"],
            "count_open_bracket": metrics["count_open_bracket"],
            "count_close_bracket": metrics["count_close_bracket"],
            "count_exclamation": metrics["count_exclamation"],
            "count_question": metrics["count_question"],
            "count_combined": metrics["count_combined"],
        })

        del model
        torch.cuda.empty_cache()

    # Save summary
    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = output_dir / f"eval_checkpoints_{timestamp}.txt"

    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint Evaluation Results\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(f"Date:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model:    {MODEL_PATH}\n")
        f.write(f"Dataset:  {EVAL_DATA_PATH}\n")
        f.write(f"Samples:  {len(dataset)}\n\n")
        f.write(f"{'Checkpoint':<40s} {'Overall CER':>12s} {'Accuracy':>10s} {'CER [':>8s} {'CER ]':>8s} {'CER !':>8s} {'CER ?':>8s} {'Combined':>10s}\n")
        f.write(f"{'-' * 104}\n")
        for r in results_log:
            f.write(f"{r['checkpoint']:<40s} {r['cer']:>12.4f} {r['accuracy']:>9.4f} {r['cer_open_bracket']:>8.4f} {r['cer_close_bracket']:>8.4f} {r['cer_exclamation']:>8.4f} {r['cer_question']:>8.4f} {r['cer_combined']:>10.4f}\n")
        
        # Add character counts section
        f.write(f"\n{'=' * 104}\n")
        f.write(f"Character Counts:\n")
        f.write(f"{'Checkpoint':<40s} {'[':>8s} {']':>8s} {'!':>8s} {'?':>8s} {'Total':>10s}\n")
        f.write(f"{'-' * 88}\n")
        for r in results_log:
            f.write(f"{r['checkpoint']:<40s} {r['count_open_bracket']:>8d} {r['count_close_bracket']:>8d} {r['count_exclamation']:>8d} {r['count_question']:>8d} {r['count_combined']:>10d}\n")

    print(f"\nResults saved to: {summary_file}")
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
