import os
import sys
from datetime import datetime
from pathlib import Path

import torch
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

load_dotenv()

MODEL_PATH = os.environ.get("MODEL_PATH")
if not MODEL_PATH:
    print("ERROR: MODEL_PATH environment variable is required")
    sys.exit(1)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}


def compute_wer(reference, hypothesis):
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + 1)
    return d[len(ref_words)][len(hyp_words)] / max(len(ref_words), 1)


def compute_cer(reference, hypothesis):
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)
    d = [[0] * (len(hyp_chars) + 1) for _ in range(len(ref_chars) + 1)]
    for i in range(len(ref_chars) + 1):
        d[i][0] = i
    for j in range(len(hyp_chars) + 1):
        d[0][j] = j
    for i in range(1, len(ref_chars) + 1):
        for j in range(1, len(hyp_chars) + 1):
            if ref_chars[i - 1] == hyp_chars[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + 1)
    return d[len(ref_chars)][len(hyp_chars)] / max(len(ref_chars), 1)


def evaluate_folder(data_dir, task="ocr", max_samples=None, output_dir=None):
    data_path = Path(data_dir)
    extensions = [".png", ".jpg", ".jpeg"]

    pairs = []
    for ext in extensions:
        for img_path in sorted(data_path.glob(f"*{ext}")):
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                pairs.append((img_path, txt_path))

    if max_samples:
        pairs = pairs[:max_samples]

    if not pairs:
        print(f"No image+txt pairs found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(pairs)} image+txt pairs in {data_dir}")
    print(f"Loading model from {MODEL_PATH}...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

    prompt_text = PROMPTS[task]
    total_cer = 0.0
    total_wer = 0.0
    exact_matches = 0
    errors = []
    all_results = []

    for img_path, txt_path in tqdm(pairs, desc="Evaluating"):
        with open(txt_path, "r", encoding="utf-8") as f:
            reference = f.read().strip()

        image = Image.open(img_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)

        prediction = processor.decode(
            outputs[0][inputs["input_ids"].shape[-1]:-1], skip_special_tokens=True
        )

        ref_clean = "".join(reference.split())
        pred_clean = "".join(prediction.split())

        cer = compute_cer(ref_clean, pred_clean)
        wer = compute_wer(reference, prediction)
        total_cer += cer
        total_wer += wer

        all_results.append({
            "file": img_path.name,
            "reference": reference,
            "prediction": prediction,
            "cer": cer,
            "wer": wer,
        })

        if ref_clean == pred_clean:
            exact_matches += 1
        else:
            errors.append((img_path.name, reference[:80], prediction[:80], cer))

    n = len(pairs)
    avg_cer = total_cer / n
    avg_wer = total_wer / n
    accuracy = exact_matches / n

    print(f"\n{'=' * 60}")
    print(f"Results ({n} samples, task: {task})")
    print(f"{'=' * 60}")
    print(f"  CER:      {avg_cer:.4f}")
    print(f"  WER:      {avg_wer:.4f}")
    print(f"  Accuracy: {accuracy:.4f} ({exact_matches}/{n})")

    if errors:
        print(f"\nSample errors (showing up to 10):")
        for name, ref, pred, cer in errors[:10]:
            print(f"\n  {name} (CER={cer:.3f})")
            print(f"    Ref: {ref}")
            print(f"    Pred: {pred}")

    # Save results to file
    if output_dir is None:
        output_dir = Path("eval_results")
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(MODEL_PATH).name
    folder_name = data_path.name
    result_file = output_dir / f"eval_{folder_name}_{model_name}_{timestamp}.txt"

    with open(result_file, "w", encoding="utf-8") as f:
        f.write(f"Evaluation Results\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(f"Date:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model:      {MODEL_PATH}\n")
        f.write(f"Folder:     {data_dir}\n")
        f.write(f"Images:     {n}\n")
        f.write(f"Task:       {task}\n")
        f.write(f"Prompt:     {prompt_text}\n\n")
        f.write(f"Metrics\n")
        f.write(f"{'-' * 60}\n")
        f.write(f"  CER:      {avg_cer:.4f}\n")
        f.write(f"  WER:      {avg_wer:.4f}\n")
        f.write(f"  Accuracy: {accuracy:.4f} ({exact_matches}/{n})\n\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"Per-file results\n")
        f.write(f"{'-' * 60}\n")
        for r in all_results:
            match = "OK" if r["cer"] == 0 else f"ERR CER={r['cer']:.3f}"
            f.write(f"  {r['file']:40s} {match}\n")
            if r["cer"] > 0:
                f.write(f"    Ref:  {r['reference'][:120]}\n")
                f.write(f"    Pred: {r['prediction'][:120]}\n")

    print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python eval_cer_wer.py <folder> [task] [max_samples]")
        print(f"Tasks: ocr, table, formula, chart, spotting, seal")
        sys.exit(1)

    data_dir = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "ocr"
    max_samples = int(sys.argv[3]) if len(sys.argv) > 3 else None

    evaluate_folder(data_dir, task, max_samples)
