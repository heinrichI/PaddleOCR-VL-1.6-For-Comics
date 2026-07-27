import argparse
import sys
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, utils

# Monkey-patch: PaddleOCR-VL model checkpoint imports check_model_inputs
# from transformers.utils.generic, but in transformers 4.55+ this was
# moved/removed. Provide a no-op fallback so the model can be loaded.
try:
    # In older transformers: from transformers.utils.generic import check_model_inputs
    from transformers.utils.generic import check_model_inputs as _check_inputs
except ImportError:
    # In transformers 4.55+: module was renamed or function removed
    # Provide a no-op identity decorator
    import transformers.utils.generic as _generic
    def _check_inputs(fn):
        return fn
    _generic.check_model_inputs = _check_inputs


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ImageOnlyDataset(Dataset):
    """Dataset that loads only images (no ground truth captions needed).

    Designed for inference/caption generation where we don't have labels.
    Yields PIL images in the same format expected by PaddleOCR-VL processor.
    """

    def __init__(self, image_dir, prompt="OCR:"):
        self.image_dir = Path(image_dir)
        self.prompt = prompt
        self.image_paths = []

        # Supported image extensions (lowercase)
        extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

        # Collect all image files (case-insensitive)
        for ext in list(extensions):
            self.image_paths.extend(sorted(self.image_dir.glob(f"*{ext}")))
            self.image_paths.extend(sorted(self.image_dir.glob(f"*{ext.upper()}")))

        # Remove duplicates if any (e.g. both .PNG and .png matched)
        seen = set()
        unique = []
        for p in self.image_paths:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        self.image_paths = unique

        if len(self.image_paths) == 0:
            print(f"Warning: No images found in {image_dir}")
        else:
            print(f"Found {len(self.image_paths)} images in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")

        # Build message in the same format as training data
        # This matches what ImageCaptionDataset returns, but without assistant message
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        return {
            "images": [image],
            "messages": messages,
        }


def collate_fn(batch):
    """Collate function for inference batching.

    Dataset returns: {"images": [PIL.Image], "messages": [...]}
    Processor expects: images=[[img1], [img2], ...] (list-of-lists)

    Returns only user messages (no assistant messages — we're generating them).
    """
    images = [sample["images"] for sample in batch]
    # For chat template: [[user_msg_1], [user_msg_2], ...]
    user_messages = [[sample["messages"][0]] for sample in batch]

    return {
        "images": images,
        "user_messages": user_messages,
    }


def generate_predictions(model, processor, dataloader, max_new_tokens=1024):
    """Generate predictions for all images in the dataloader.

    Returns only the completion part (generated text), not the prompt.

    Args:
        model: The trained model
        processor: The processor for tokenization
        dataloader: DataLoader with image samples
        max_new_tokens: Maximum tokens to generate

    Returns:
        predictions: List of predicted texts (completions only)
    """
    model.eval()
    predictions = []

    print("\nGenerating predictions in batches...")
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Generating"):
            # Apply chat template to all user messages in batch
            texts = processor.apply_chat_template(
                batch["user_messages"], tokenize=False, add_generation_prompt=True
            )

            # Process images and text together
            inputs = processor(
                text=texts,
                images=batch["images"],
                return_tensors="pt",
                padding=True,
            )

            inputs = {
                k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v)
                for k, v in inputs.items()
            }

            # Generate for the batch
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

            # Decode only the generated tokens (completion only, no prompt)
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = generated[:, input_length:]

            # Batch decode all predictions
            pred_texts = processor.batch_decode(
                generated_tokens, skip_special_tokens=True
            )
            predictions.extend(pred_texts)

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Generate OCR/text captions for comic images using a trained PaddleOCR-VL model"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="j:/Comic translate/PaddleOCR-VL-For-Manga/data/trainEval2",
        help="Directory containing images to caption (default: trainEval)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="j:/Comic translate/PaddleOCR-VL-1.6-For-Comics/train-0.0006",
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="OCR:",
        help="Prompt prefix for generation (default: 'OCR:')",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Maximum new tokens to generate (default: 1024)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for generation (default: 1)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .txt files (default: skip if exists)",
    )

    args = parser.parse_args()

    # Resolve paths
    model_path = Path(args.model_path)
    image_dir = Path(args.image_dir)

    if not model_path.exists():
        print(f"Error: Model path not found: {model_path}")
        sys.exit(1)
    if not image_dir.exists():
        print(f"Error: Image directory not found: {image_dir}")
        sys.exit(1)

    # Load model and processor
    print(f"Loading model from {model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=DEVICE,
        attn_implementation="sdpa",
    ).eval()

    processor = AutoProcessor.from_pretrained(
        str(model_path),
        trust_remote_code=True,
    )

    # Set pad_token_id in generation config to avoid warning
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = processor.tokenizer.eos_token_id

    print("✓ Model loaded successfully")

    # Load dataset (images only — no labels needed)
    print(f"\nLoading images from {image_dir}...")
    dataset = ImageOnlyDataset(str(image_dir), prompt=args.prompt)

    print(f"✓ Dataset loaded: {len(dataset)} samples")
    if len(dataset) == 0:
        print("Error: No images found. Exiting.")
        sys.exit(1)

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Generate predictions
    predictions = generate_predictions(
        model, processor, dataloader, args.max_new_tokens
    )

    # Save predictions to .txt files alongside images
    print("\nSaving predictions...")
    saved_count = 0
    skipped_count = 0
    for pred_text, img_path in zip(predictions, dataset.image_paths):
        output_file = img_path.with_suffix(".txt")

        if output_file.exists() and not args.overwrite:
            skipped_count += 1
            continue

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(pred_text.strip())

        saved_count += 1
        print(f"  [{saved_count}] Saved: {output_file.name}")

    print(f"\n✓ Done! Saved {saved_count} captions", end="")
    if skipped_count > 0:
        print(f" (skipped {skipped_count} existing, use --overwrite to replace)")
    else:
        print()


if __name__ == "__main__":
    main()