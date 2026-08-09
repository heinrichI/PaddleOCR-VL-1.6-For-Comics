import os
import sys

import torch
from dotenv import load_dotenv
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

load_dotenv()

MODEL_PATH = os.environ.get("MODEL_PATH")
if not MODEL_PATH:
    print("ERROR: MODEL_PATH environment variable is required")
    sys.exit(1)

PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPOTTING_UPSCALE_THRESHOLD = 1500


def preprocess_image(image, task):
    """Preprocess image based on task type."""
    orig_w, orig_h = image.size

    if task == "spotting" and orig_w < SPOTTING_UPSCALE_THRESHOLD and orig_h < SPOTTING_UPSCALE_THRESHOLD:
        process_w, process_h = orig_w * 2, orig_h * 2
        try:
            resample_filter = Image.Resampling.LANCZOS
        except AttributeError:
            resample_filter = Image.LANCZOS
        image = image.resize((process_w, process_h), resample_filter)

    return image


def run_inference(image_path, task="ocr"):
    """Run inference on a single image."""
    if task not in PROMPTS:
        print(f"Unknown task: {task}. Available: {list(PROMPTS.keys())}")
        sys.exit(1)

    image = Image.open(image_path).convert("RGB")
    image = preprocess_image(image, task)

    max_pixels = 2048 * 28 * 28 if task == "spotting" else 1280 * 28 * 28

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPTS[task]},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        images_kwargs={
            "size": {
                "shortest_edge": processor.image_processor.min_pixels,
                "longest_edge": max_pixels,
            }
        },
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True)
    result = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path> [task]")
        print(f"Tasks: {list(PROMPTS.keys())}")
        sys.exit(1)

    image_path = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "ocr"

    result = run_inference(image_path, task)
    print(result)
