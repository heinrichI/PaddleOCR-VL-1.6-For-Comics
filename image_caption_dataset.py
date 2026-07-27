import os
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):
    """
    Dataset that loads images (PNG/JPG) from a directory and
    their corresponding captions from text files with the same name.

    Args:
        root_dir: Path to the directory containing images and caption files
        transform: Optional transform to be applied on images
        augment: Whether to apply image augmentation
        extensions: List of image file extensions to consider
        promt: Prompt text for the model (note: keeping original spelling)
    """

    def __init__(
        self,
        root_dir,
        transform=None,
        augment=False,
        extensions=None,
        limit_size=None,
        promt="OCR:",
    ):
        if extensions is None:
            extensions = [".png", ".jpg", ".jpeg"]

        self.root_dir = Path(root_dir).expanduser()
        self.transform = transform
        self.augment = augment
        self.extensions = extensions
        self.prompt = promt

        self.image_paths = []
        self.caption_paths = []

        for ext in extensions:
            for img_path in sorted(self.root_dir.glob(f"*{ext}")):
                caption_path = img_path.with_suffix(".txt")

                if caption_path.exists():
                    self.image_paths.append(img_path)
                    self.caption_paths.append(caption_path)

                if limit_size is not None and len(self.image_paths) >= limit_size:
                    break

        print(f"Found {len(self.image_paths)} valid image-caption pairs")

        if augment:
            self.transform_medium, self.transform_heavy = self._get_transforms()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        caption_path = self.caption_paths[idx]
        with open(caption_path, "r", encoding="utf-8") as f:
            caption = f.read().strip()

        if self.transform:
            image_np = np.array(image)

            if self.augment:
                medium_p = 0.8
                heavy_p = 0.02
                transform_variant = np.random.choice(
                    ["none", "medium", "heavy"],
                    p=[1 - medium_p - heavy_p, medium_p, heavy_p],
                )
                transform = {
                    "none": None,
                    "medium": self.transform_medium,
                    "heavy": self.transform_heavy,
                }[transform_variant]

                if transform:
                    image_np = transform(image=image_np)["image"]
            else:
                image_np = self.transform(image=image_np)["image"]

            image = Image.fromarray(image_np)

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": self.prompt},
            ],
        }

        assistant_msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": caption}],
        }

        if not caption.strip():
            print(f"Empty caption in {caption_path}")
            return self[(idx + 1) % len(self)]

        return {
            "images": [image],
            "caption": caption,
            "messages": [user_msg, assistant_msg],
            "image_path": str(img_path),
            "caption_path": str(caption_path),
        }

    def _get_transforms(self, use_replay=False):
        Composer = A.ReplayCompose if use_replay else A.Compose

        t_medium = Composer(
            [
                A.SafeRotate(
                    limit=5,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(255, 255, 255),
                    p=0.2,
                ),
                A.Perspective((0.01, 0.05), pad_mode=cv2.BORDER_REPLICATE, p=0.2),
                A.RandomCropFromBorders(
                    crop_left=0.05, crop_right=0.05, crop_top=0.05, crop_bottom=0.05, p=0.2
                ),
                A.InvertImg(p=0.05),
                A.OneOf(
                    [
                        A.Downscale(scale_min=0.5, scale_max=0.9, interpolation=cv2.INTER_LINEAR, p=0.5),
                        A.Downscale(scale_min=0.5, scale_max=0.9, interpolation=cv2.INTER_NEAREST, p=0.5),
                    ],
                    p=0.1,
                ),
                A.Blur(p=0.2),
                A.Sharpen(p=0.2),
                A.RandomBrightnessContrast(p=0.2),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.ImageCompression(quality_lower=1, quality_upper=30, p=0.1),
                A.ToGray(always_apply=True),
            ]
        )

        t_heavy = Composer(
            [
                A.SafeRotate(
                    limit=10,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(255, 255, 255),
                    p=0.2,
                ),
                A.Perspective((0.01, 0.05), pad_mode=cv2.BORDER_REPLICATE, p=0.2),
                A.RandomCropFromBorders(
                    crop_left=0.1, crop_right=0.1, crop_top=0.1, crop_bottom=0.1, p=0.2
                ),
                A.InvertImg(p=0.05),
                A.OneOf(
                    [
                        A.Downscale(scale_min=0.3, scale_max=0.5, interpolation=cv2.INTER_LINEAR),
                        A.Downscale(scale_min=0.3, scale_max=0.5, interpolation=cv2.INTER_NEAREST),
                    ],
                    p=0.1,
                ),
                A.Blur((3, 9), p=0.5),
                A.Sharpen(p=0.5),
                A.RandomBrightnessContrast(0.4, 0.4, p=1.0),
                A.GaussNoise(var_limit=(50, 200), p=0.3),
                A.ImageCompression(quality_lower=1, quality_upper=10, p=0.5),
                A.ToGray(always_apply=True),
            ]
        )

        t_heavy = Composer(
            [
                A.SafeRotate(
                    limit=10,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(255, 255, 255),
                    p=0.2,
                ),
                A.Perspective((0.01, 0.05), pad_mode=cv2.BORDER_REPLICATE, p=0.2),
                A.RandomCropFromBorders(
                    crop_left=0.1, crop_right=0.1, crop_top=0.1, crop_bottom=0.1, p=0.2
                ),
                A.InvertImg(p=0.05),
                A.OneOf(
                    [
                        A.Downscale(scale_min=0.3, scale_max=0.5, interpolation=cv2.INTER_LINEAR),
                        A.Downscale(scale_min=0.3, scale_max=0.5, interpolation=cv2.INTER_NEAREST),
                    ],
                    p=0.1,
                ),
                A.Blur((3, 9), p=0.5),
                A.Sharpen(p=0.5),
                A.RandomBrightnessContrast(0.4, 0.4, p=1.0),
                A.GaussNoise(var_limit=(50, 200), p=0.3),
                A.ImageCompression(quality_lower=1, quality_upper=10, p=0.5),
                A.ToGray(always_apply=True),
            ]
        )

        return t_medium, t_heavy


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Apply augmentations to images and save results for evaluation"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        nargs="?",
        default=".",
        help="Path to directory with images",
    )
    parser.add_argument(
        "--num_samples", "-n", type=int, default=5, help="Number of augmented versions per image"
    )
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of images")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = input_dir / "transformed"

    if not input_dir.exists():
        print(f"Error: Directory '{input_dir}' does not exist")
        sys.exit(1)

    extensions = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG", ".webp", ".WEBP"]
    image_paths = []
    for ext in extensions:
        image_paths.extend(input_dir.glob(f"*{ext}"))

    image_paths = [p for p in image_paths if "transformed" not in str(p)]
    image_paths = sorted(image_paths)

    if args.limit:
        image_paths = image_paths[: args.limit]

    if not image_paths:
        print(f"No images found in '{input_dir}'")
        sys.exit(1)

    print(f"Found {len(image_paths)} images in '{input_dir}'")
    output_dir.mkdir(exist_ok=True)

    class TransformGetter:
        def _get_transforms(self, use_replay=False):
            return ImageCaptionDataset._get_transforms(self, use_replay=use_replay)

    getter = TransformGetter()
    t_medium, t_heavy = getter._get_transforms(use_replay=True)

    transforms = {"medium": t_medium, "heavy": t_heavy}

    total_saved = 0

    for img_path in image_paths:
        try:
            image = Image.open(img_path).convert("RGB")
            image_np = np.array(image)

            stem = img_path.stem
            suffix = img_path.suffix

            original_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            original_gray_rgb = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB)
            original_pil = Image.fromarray(original_gray_rgb)
            original_pil.save(output_dir / f"{stem}_00_original{suffix}")
            total_saved += 1

            for transform_name, transform in transforms.items():
                for i in range(args.num_samples):
                    result = transform(image=image_np)
                    augmented = result["image"]

                    output_name = f"{stem}_{transform_name}_{i+1:02d}"
                    Image.fromarray(augmented).save(output_dir / f"{output_name}{suffix}")
                    total_saved += 1

        except Exception as e:
            print(f"Error processing '{img_path.name}': {e}")
            continue

    print(f"\nDone! Saved {total_saved} images to '{output_dir}'")
