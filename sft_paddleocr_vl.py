"""
Supervised Fine-Tuning (SFT) script for PaddleOCR-VL-1.6-0.9B.

Uses TRL/HuggingFace Trainer with GenerativeEvalTrainer for evaluation.

Available tasks:
- 'ocr' -> 'OCR:'
- 'table' -> 'Table Recognition:'
- 'chart' -> 'Chart Recognition:'
- 'formula' -> 'Formula Recognition:'
- 'spotting' -> 'Spotting:'
- 'seal' -> 'Seal Recognition:'
"""

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.utils.data import ConcatDataset
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    HfArgumentParser,
    IntervalStrategy,
    TrainingArguments,
)

from custom_collator import CustomDataCollatorForVisionLanguageModeling
from generative_trainer import GenerativeEvalTrainer
from image_caption_dataset import ImageCaptionDataset
from bracket_metrics import audit_caption_directory, as_dict

load_dotenv()

# ==================== Environment Variables ====================
MODEL_PATH = os.environ.get("MODEL_PATH")
TRAIN_DATA_PATH = os.environ.get("TRAIN_DATA_PATH")
EVAL_DATA_PATH = os.environ.get("EVAL_DATA_PATH")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./output")

if not MODEL_PATH:
    raise ValueError("MODEL_PATH environment variable is required")
if not TRAIN_DATA_PATH:
    raise ValueError("TRAIN_DATA_PATH environment variable is required")
if not EVAL_DATA_PATH:
    raise ValueError("EVAL_DATA_PATH environment variable is required")

# ==================== Configuration ====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== Data Classes ====================
@dataclass
class ModelArguments:
    model_path: str = field(default=MODEL_PATH)
    use_flash_attention_2: bool = field(
        default=False,
        metadata={"help": "Enable Flash Attention 2 (requires flash-attn + A100/H100)"},
    )


@dataclass
class DataArguments:
    max_length: int = field(
        default=16384,
        metadata={"help": "Maximum sequence length (image + text tokens)"},
    )
    pad_to_multiple_of: Optional[int] = field(
        default=8,
        metadata={"help": "Pad to multiple for GPU efficiency (8 for A100/H100)"},
    )
    eval_limit_size: Optional[int] = field(
        default=1000,
        metadata={"help": "Limit eval dataset size. None for full set."},
    )


def train():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Training configuration (optimized based on CER comparison with PaddleOCR-VL)
    training_args.remove_unused_columns = False
    training_args.per_device_train_batch_size = 1
    training_args.per_device_eval_batch_size = 1
    training_args.num_train_epochs = 16
    training_args.gradient_accumulation_steps = 2
    training_args.save_strategy = IntervalStrategy.STEPS
    training_args.save_steps = 200
    training_args.save_total_limit = 5
    training_args.logging_steps = 1
    training_args.optim = "adamw_torch"
    training_args.adam_beta2 = 0.95
    training_args.lr_scheduler_type = "cosine"
    training_args.learning_rate = 1e-5
    training_args.weight_decay = 0.1
    training_args.warmup_ratio = 0.1
    training_args.max_grad_norm = 1.0
    training_args.label_smoothing_factor = 0.0
    training_args.gradient_checkpointing = True
    training_args.bf16 = True
    # training_args.eval_strategy = IntervalStrategy.STEPS
    training_args.eval_strategy = IntervalStrategy.NO
    training_args.eval_steps = training_args.save_steps
    training_args.load_best_model_at_end = True

    # Load model and processor
    print(f"Loading model from {model_args.model_path}...")
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if model_args.use_flash_attention_2:
        print("Flash Attention 2 enabled")
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_path, **model_kwargs
    ).to(DEVICE)

    processor = AutoProcessor.from_pretrained(
        model_args.model_path, trust_remote_code=True
    )

    # Load datasets
    train_stats = audit_caption_directory(TRAIN_DATA_PATH)
    eval_stats = audit_caption_directory(EVAL_DATA_PATH)
    print(f"\nTrain bracket preflight: {as_dict(train_stats)}")
    print(f"Eval bracket preflight: {as_dict(eval_stats)}")
    if train_stats.malformed_captions or eval_stats.malformed_captions:
        raise ValueError("Malformed bracket captions found; correct labels before bracket-focused training.")
    if eval_stats.samples_with_brackets:
        training_args.metric_for_best_model = "eval_bracket_exact_accuracy"
        training_args.greater_is_better = True
    else:
        print("Eval split has no bracket samples; falling back to lowest CER for best checkpoint selection.")
        training_args.metric_for_best_model = "eval_cer"
        training_args.greater_is_better = False

    print(f"\nLoading training dataset from {TRAIN_DATA_PATH}...")
    train_dataset = ImageCaptionDataset(
        TRAIN_DATA_PATH, augment=True, promt="OCR:"
    )
    print(f"Training dataset size: {len(train_dataset)}")

    # Load bracket-specific dataset with repetition to balance training
    # BRACKETS_PATH = r"j:\Comic translate\PaddleOCR-VL-For-Manga\data\BracketsSynth"
    # brackets_dataset = ImageCaptionDataset(BRACKETS_PATH, augment=True, promt="OCR:")
    # print(f"Brackets dataset size: {len(brackets_dataset)}")

    # Repeat brackets dataset ~23x to match main dataset size (347 ÷ 15 ≈ 23.1)
    # BRACKET_REPEAT = 1
    # brackets_repeated = ConcatDataset([brackets_dataset] * BRACKET_REPEAT)
    # print(f"Brackets repeated ({BRACKET_REPEAT}x): {len(brackets_repeated)}")

    # Combine main train + repeated brackets
    # combined_train = ConcatDataset([train_dataset, brackets_repeated])
    # print(f"Combined training dataset size: {len(combined_train)}")


    print(f"\nLoading eval dataset from {EVAL_DATA_PATH}...")
    eval_dataset = ImageCaptionDataset(EVAL_DATA_PATH, augment=False, limit_size=data_args.eval_limit_size, promt="OCR:")
    print(f"Evaluation dataset size: {len(eval_dataset)}")

    # Data collator
    my_collator = CustomDataCollatorForVisionLanguageModeling(
        processor,
        max_length=data_args.max_length,
        pad_to_multiple_of=data_args.pad_to_multiple_of,
    )

    # Trainer
    print("Initializing Trainer...")
    trainer = GenerativeEvalTrainer(
        model=model,
        args=training_args,
        # train_dataset=combined_train,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=my_collator,
        processing_class=processor,
    )

    # Train
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50)

    # Автоматически найти последний чекпоинт, если не указан явно
    checkpoint = training_args.resume_from_checkpoint
    if checkpoint is None:
        import glob
        checkpoints = glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-*"))
        if checkpoints:
            latest_checkpoint = max(
                checkpoints,
                key=lambda ckpt: int(ckpt.split("-")[-1]) if ckpt.split("-")[-1].isdigit() else -1
            )
            print(f"Найден последний чекпоинт: {latest_checkpoint}")
            checkpoint = latest_checkpoint
        else:
            print("Чекпоинты не найдены, начинаем обучение с нуля.")
    else:
        print(f"Продолжаем обучение с указанного чекпоинта: {checkpoint}")

    trainer.train(resume_from_checkpoint=checkpoint)

    # Save
    best_model_path = os.path.join(training_args.output_dir, "best_model")
    trainer.save_model(best_model_path)
    processor.save_pretrained(best_model_path)
    print(f"Best model saved to: {best_model_path}")

    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    print(f"Final model saved to: {training_args.output_dir}")
    print("Training complete!")


if __name__ == "__main__":
    train()