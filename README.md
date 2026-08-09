# PaddleOCR-VL-1.6 FineTune for Comics

Supervised Fine-Tuning (SFT) pipeline for [PaddleOCR-VL-1.6-0.9B](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) optimized for manga/comic OCR tasks.

Hyperparameters based on [official PaddlePaddle config](https://github.com/PaddlePaddle/ERNIE/blob/release/v1.5/examples/configs/PaddleOCR-VL/sft/run_ocr_vl_sft_16k.yaml).

## Supported Tasks

| Task | Prompt | Description |
|------|--------|-------------|
| `ocr` | `OCR:` | General text recognition |
| `table` | `Table Recognition:` | Table structure parsing |
| `chart` | `Chart Recognition:` | Chart content extraction |
| `formula` | `Formula Recognition:` | Math formula recognition |
| `spotting` | `Spotting:` | Text spotting with bounding boxes |
| `seal` | `Seal Recognition:` | Seal/stamp recognition |

## Requirements

- Python 3.10
- CUDA-capable GPU (RTX 4090+ recommended)
- PyTorch with CUDA support

```bash
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and set your paths:

```bash
cp .env.example .env
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `MODEL_PATH` | Yes | Path to PaddleOCR-VL-1.6 model directory |
| `TRAIN_DATA_PATH` | Yes | Path to training data (images + .txt captions) |
| `EVAL_DATA_PATH` | Yes | Path to evaluation data |
| `OUTPUT_DIR` | No | Output directory (default: `./output`) |

## Data Format

Directory with image files and matching text files:

```
data/
  image_001.png
  image_001.txt    <- OCR ground truth
  image_002.jpg
  image_002.txt
  ...
```

## Usage

### Training

Keep `TRAIN_DATA_PATH` and `EVAL_DATA_PATH` disjoint. The evaluation split is a
frozen, non-augmented held-out set: never fix bracket coverage by copying its
images into training. Expand the bracket-bearing held-out set separately before
claiming generalization; the existing four images are only a smoke test.

The training script prints a bracket corpus audit before it loads the model. It
fails if labels have malformed brackets, or if evaluation has brackets but the
training corpus has none. Check that report before starting a costly run.

Clean runs do **not** resume checkpoints found in the output directory:

```bash
python sft_paddleocr_vl.py \
    --output_dir ./output_clean \
    --num_train_epochs 16 \
    --logging_steps 1 \
    --report_to none
```

Resume only when explicitly requested:

```bash
python sft_paddleocr_vl.py --output_dir ./output_clean \
    --resume_from_checkpoint ./output_clean/checkpoint-200 --report_to none
```

Validation uses greedy `model.generate()` (`do_sample=False`) rather than only
teacher-forced loss. When the held-out set contains brackets, the best checkpoint
is selected with `eval_bracket_exact_accuracy`; otherwise it falls back to lowest
`eval_cer`. Logs also include `eval_bracket_character_cer` and
`eval_bracket_samples`.

### Bracket Evaluation

Run the same deterministic decoding path before training for a baseline and for
each saved checkpoint afterward. Both a text report and JSON summary are written.

```bash
python eval_brackets.py "%EVAL_DATA_PATH%" --model-path "<checkpoint-or-base-model>" \
    --max-new-tokens 512 --output-dir eval_results --fail-under 1.0
python eval_cer_wer.py "%EVAL_DATA_PATH%" --model-path "<checkpoint-or-base-model>"
```

Acceptance requires no malformed labels or all-masked batch labels, held-out
bracket metrics for checkpoint selection, 100% exact bracket accuracy on the
four-image smoke split **and** the same threshold on an expanded held-out set,
without a full-OCR CER regression from the baseline.

### Inference

```bash
python inference.py <image_path> [task]
```

Example:

```bash
python inference.py comic_page.png ocr
python inference.py table.png table
```

### Augmentation Preview

```bash
python image_caption_dataset.py <input_dir> --num_samples 5
```

## Project Structure

```
.
├── sft_paddleocr_vl.py           # Main training script
├── inference.py                  # Single image inference
├── custom_collator.py            # Data collator with completion-only loss
├── generative_trainer.py         # Custom Trainer with generation-based eval
├── bracket_metrics.py             # Shared bracket/CER metrics and corpus audit
├── tests/                         # Unit tests for metrics and loss masks
├── image_caption_dataset.py      # Image+caption dataset class
├── requirements.txt
├── .env.example
└── README.md
```

## Training Parameters

Based on official PaddlePaddle SFT config:

| Parameter | Value |
|-----------|-------|
| Epochs | 2 |
| Learning Rate | 5e-6 |
| LR Scheduler | cosine |
| Warmup Steps | 10 |
| Weight Decay | 0.1 |
| Adam beta2 | 0.95 |
| Optimizer | adamw_torch |
| Batch Size | 1 |
| Gradient Accumulation | 8 |
| Max Seq Length | 16384 |
| Save Strategy | steps (every 200) |
| Logging Steps | 1 |

## Model Architecture

- **Base**: ERNIE-4.5-0.3B-Paddle
- **Vision**: SigLIP (patch_size=14, hidden_size=1152)
- **LLM**: 18-layer transformer (hidden_size=1024, 16 heads)
- **Parameters**: ~1.0B

## Training Tips: Improving CER

Based on comparison with the previous PaddleOCR-VL fine-tuned model (Archie-0.0004, CER=0.0603) on the same 344 comic images:

### Key Differences That Affected CER

| Parameter | Old (CER 0.0603) | Current (CER 0.1139) |
|-----------|------------------|----------------------|
| Learning Rate | 2e-5 | 5e-6 |
| Epochs | 16 (576 steps) | 6 (132 steps) |
| Batch Size (global) | 4 | 16 |
| Warmup | ratio 0.1 | 30 steps |

### Recommendations

1. **Increase Learning Rate**: Use `lr=2e-5` instead of `5e-6`. The lower LR with only 132 steps caused the model to underfit (final loss ~0.58 vs ~0.01).

2. **Increase Epochs**: Train for at least 16 epochs (576+ steps). The model needs more iterations on small datasets.

3. **Reduce Batch Size**: Use `per_device_train_batch_size=1`, `gradient_accumulation_steps=2` (global batch=2). Smaller batches provide more frequent updates, helping convergence on small datasets.

4. **Match Train/Eval Prompts**: Use the same prompt for both training and evaluation (e.g., both `"OCR:"` or both `"OCR with formatting:"`). A mismatch hurts eval scores.

5. **Select by held-out generation**: use `eval_bracket_exact_accuracy` for a
   bracket-bearing validation split (otherwise use `eval_cer`), never only the
   teacher-forced loss.

### Suggested Training Config

```python
num_train_epochs = 16
learning_rate = 2e-5
per_device_train_batch_size = 1
gradient_accumulation_steps = 2
warmup_ratio = 0.1
eval_steps = 72  # evaluate each epoch
load_best_model_at_end = True
metric_for_best_model = "eval_bracket_exact_accuracy"
greater_is_better = True
```

## Known Issues

- **transformers version**: Must use `transformers==4.55.0`. The model's custom code uses `create_causal_mask(input_embeds=...)` which changed between versions.
- **Windows**: Remove `deepspeed` and `tensorflow` if installed — they cause crashes on Windows.
- **albumentations**: Pinned to `==1.3.1` (API differs in newer versions).

## License

Apache 2.0 (same as PaddleOCR-VL-1.6)
