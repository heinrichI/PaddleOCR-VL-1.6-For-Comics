"""Deterministic bracket-focused OCR evaluation with JSON and text reports."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from bracket_metrics import aggregate_generation_metrics, as_dict, compute_bracket_sample_metrics

load_dotenv()
PROMPT = "OCR:"


def evaluate_folder(data_dir, model_path, max_new_tokens=512, output_dir="eval_results"):
    root = Path(data_dir)
    pairs = [(image, image.with_suffix(".txt")) for extension in (".png", ".jpg", ".jpeg")
             for image in sorted(root.glob(f"*{extension}")) if image.with_suffix(".txt").exists()]
    if not pairs:
        raise ValueError(f"No image+txt pairs found in {data_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    results, references, predictions = [], [], []
    for image_path, text_path in tqdm(pairs, desc="Bracket evaluation"):
        reference = text_path.read_text(encoding="utf-8").strip()
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        prediction = processor.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        results.append({"file": image_path.name, "reference": reference, "prediction": prediction,
                        "bracket": as_dict(compute_bracket_sample_metrics(reference, prediction))})
        references.append(reference); predictions.append(prediction)
    metrics = aggregate_generation_metrics(references, predictions)
    summary = {"created_at": datetime.now().isoformat(timespec="seconds"), "model_path": str(model_path), "data_dir": str(data_dir),
               "max_new_tokens": max_new_tokens, "metrics": as_dict(metrics), "samples": results}
    destination = Path(output_dir); destination.mkdir(parents=True, exist_ok=True)
    stem = f"eval_brackets_{root.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, text_path = destination / f"{stem}.json", destination / f"{stem}.txt"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    text_path.write_text("Bracket evaluation\n" + json.dumps(summary["metrics"], indent=2) + "\n\n" + "\n".join(
        f"{item['file']}: {item['reference']!r} -> {item['prediction']!r}" for item in results), encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2)); print(f"Reports: {text_path}, {json_path}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--fail-under", type=float)
    args = parser.parse_args()
    if not args.model_path: parser.error("--model-path or MODEL_PATH is required")
    summary = evaluate_folder(args.data_dir, args.model_path, args.max_new_tokens, args.output_dir)
    if args.fail_under is not None and (summary["metrics"]["bracket_exact_accuracy"] is None or summary["metrics"]["bracket_exact_accuracy"] < args.fail_under):
        raise SystemExit(2)


if __name__ == "__main__": main()