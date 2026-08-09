import os
import shutil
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
EVAL_DATA_PATH = os.environ.get("EVAL_DATA_PATH")

if not MODEL_PATH:
    print("ERROR: MODEL_PATH environment variable is required")
    sys.exit(1)
if not EVAL_DATA_PATH:
    print("ERROR: EVAL_DATA_PATH environment variable is required")
    sys.exit(1)

# Allow command line override
if len(sys.argv) > 1:
    EVAL_DATA_PATH = sys.argv[1]

WRONG_PREDICT_DIR = Path("WrongPredict")


def collate_fn(batch):
    images = [sample["images"] for sample in batch]
    user_messages = [[sample["messages"][0]] for sample in batch]
    full_messages = [sample["messages"] for sample in batch]
    image_paths = [sample["image_path"] for sample in batch]
    return {
        "images": images,
        "user_messages": user_messages,
        "full_messages": full_messages,
        "image_paths": image_paths,
    }


def generate_predictions(model, processor, dataloader, max_new_tokens=1024):
    model.eval()
    predictions = []
    references = []
    image_paths = []

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Evaluating"):
            image_paths.extend(batch["image_paths"])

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
                text=texts, images=batch["images"],
                return_tensors="pt", padding=True, max_length=2048,
            )
            inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            input_length = inputs["input_ids"].shape[1]
            pred_texts = processor.batch_decode(generated[:, input_length:], skip_special_tokens=True)
            predictions.extend(pred_texts)

    return predictions, references, image_paths


def save_wrong_predictions(predictions, references, image_paths, checkpoint_path):
    checkpoint_name = Path(checkpoint_path).name
    output_dir = WRONG_PREDICT_DIR / checkpoint_name
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_clean = ["".join(t.split()) for t in predictions]
    references_clean = ["".join(t.split()) for t in references]

    wrong_count = 0
    for pred, ref, pred_raw, ref_raw, img_path in zip(
        predictions_clean, references_clean, predictions, references, image_paths
    ):
        if pred == ref:
            continue

        wrong_count += 1
        src = Path(img_path)
        shutil.copy2(src, output_dir / src.name)

        with open(output_dir / (src.stem + ".txt"), "w", encoding="utf-8") as f:
            f.write(f"Image: {src.name}\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"PREDICTION:\n{pred_raw}\n")
            f.write(f"{'-' * 60}\n")
            f.write(f"REFERENCE:\n{ref_raw}\n")
            f.write(f"{'=' * 60}\n")

    print(f"  Wrong predictions saved: {wrong_count} to {output_dir}")
    return wrong_count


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

def compute_metrics(predictions, references):
    predictions_clean = ["".join(text.split()) for text in predictions]
    references_clean = ["".join(text.split()) for text in references]

    cer = compute_cer(predictions_clean, references_clean)
    accuracy = (np.array(predictions_clean) == np.array(references_clean)).mean()

    return {"cer": cer, "accuracy": accuracy, "num_samples": len(predictions)}


def main():
    batch_size = 1
    max_new_tokens = 1024

    print("=" * 60)
    print("CHECKPOINTs EVALUATION (with wrong prediction export)")
    print("=" * 60)
    print(f"Model (processor): {MODEL_PATH}")
    print(f"Dataset: {EVAL_DATA_PATH}")
    print(f"Device: {DEVICE}")

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

    dataset = ImageCaptionDataset(EVAL_DATA_PATH, promt="OCR with formatting:")
    print(f"Dataset loaded: {len(dataset)} samples")

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    checkpoints = [
        "./output/best_model",
        "./output/checkpoint-86",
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

        predictions, references, image_paths = generate_predictions(model, processor, dataloader, max_new_tokens)

        metrics = compute_metrics(predictions, references)

        print(f"\nResults:")
        print(f"  Samples:  {metrics['num_samples']}")
        print(f"  CER:      {metrics['cer']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")

        wrong_count = save_wrong_predictions(predictions, references, image_paths, checkpoint_path)

        results_log.append({
            "checkpoint": checkpoint_path,
            "cer": metrics["cer"],
            "accuracy": metrics["accuracy"],
            "samples": metrics["num_samples"],
            "wrong": wrong_count,
        })

        del model
        torch.cuda.empty_cache()

    # Save summary
    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = output_dir / f"eval_checkpoints_wrong_{timestamp}.txt"

    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint Evaluation Results (with wrong prediction export)\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(f"Date:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model:    {MODEL_PATH}\n")
        f.write(f"Dataset:  {EVAL_DATA_PATH}\n")
        f.write(f"Samples:  {len(dataset)}\n\n")
        f.write(f"{'Checkpoint':<40s} {'CER':>8s} {'Accuracy':>10s} {'Wrong':>8s}\n")
        f.write(f"{'-' * 66}\n")
        for r in results_log:
            f.write(f"{r['checkpoint']:<40s} {r['cer']:>8.4f} {r['accuracy']:>9.4f} {r['wrong']:>8d}\n")

    print(f"\nResults saved to: {summary_file}")
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
