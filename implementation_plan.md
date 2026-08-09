# Implementation Plan

[Overview]
Make square-bracket OCR failures measurable and prevent a near-zero teacher-forced training loss from being mistaken for successful autoregressive recognition.

The current evidence does **not** indicate a tokenizer or loss-mask defect: the installed chat template renders `Assistant:\n`, `[SIGH]` is representable by the tokenizer, and an inspected collated sample starts supervision at the caption and includes `[SIGH]`. The current model nevertheless generates `: SIGH!`, `GASP:`, `: UGH!`, and `?! YAWN!` for all four held-out bracket examples. This is a generation/generalization failure, not proof that the labels omit the brackets.

The pipeline currently loads `EVAL_DATA_PATH` but does not give it to `GenerativeEvalTrainer`; evaluation is disabled with `IntervalStrategy.NO`. Consequently no checkpoint is selected by held-out generation quality. The script also calls `train()` twice and silently resumes from the latest `OUTPUT_DIR/checkpoint-*`, so a nominal run can continue stale state and train twice. Evaluation images are currently augmented, making comparison nondeterministic. The implementation will retain the held-out set as validation (never concatenate it into training), enable deterministic generation-based validation, select the best checkpoint with bracket-aware metrics, and add data/metric diagnostics so the training set’s coverage of `[` and `]` is visible before costly training begins.

The corrective workflow is: inspect and report bracket coverage in the actual training corpus; use a deterministic validation corpus; score both general OCR quality and exact bracket constructs with the same `model.generate()` path as inference; stop/choose models based on those metrics; then retrain from an explicitly chosen base model or explicit checkpoint. A four-image validation set is useful as a smoke test but is too small to establish broad generalization, so the plan requires expanding it with additional held-out bracket examples before declaring the issue resolved.

[Types]
Add typed diagnostic and metric records for bracket-bearing samples while preserving the model, processor, and dataset message formats.

Create the following `dataclass` records in a new `bracket_metrics.py` module:

- `BracketOccurrence`: `value: str`, `start: int`, `end: int`. `value` must match the non-nested square-bracket pattern `\[[^\[\]\r\n]*\]`; positions are zero-based offsets in the original OCR string.
- `BracketSampleMetrics`: `reference_brackets: list[str]`, `prediction_brackets: list[str]`, `expected_bracket_characters: int`, `predicted_bracket_characters: int`, `bracket_character_cer: float`, `exact_bracket_match: bool`, and `mismatches: list[tuple[str, str]]`. Bracket character CER compares only `[` and `]`; exact matching requires equal ordered lists, including content and punctuation inside each construct.
- `BracketCorpusStats`: `total_samples: int`, `samples_with_brackets: int`, `total_constructs: int`, `construct_counts: dict[str, int]`, `opening_brackets: int`, `closing_brackets: int`, `empty_captions: int`, and `malformed_captions: list[str]`. Invariants: `samples_with_brackets <= total_samples`, `opening_brackets == closing_brackets` for well-formed captions, and every counted construct contributes to `total_constructs`.
- `GenerationEvaluationMetrics`: `cer: float`, `exact_match_accuracy: float`, `bracket_exact_accuracy: float | None`, `bracket_character_cer: float | None`, `samples: int`, and `bracket_samples: int`. Use `None` for bracket-only aggregate values when the evaluation split has no bracket-bearing references rather than returning a misleading zero.

No model configuration type changes are needed. `configuration_paddleocr_vl.py` already correctly declares `num_hidden_layers=18`; it must not be changed solely to address this incident.

[Files]
Add one reusable metrics module and tests, then modify the training/evaluation entry points and documentation without changing checkpointed model source files.

**New files**

- `bracket_metrics.py` — pure-Python extraction, corpus-audit, edit-distance, per-sample comparison, and aggregate metric functions. It must not import Torch or load a model, allowing fast tests and preflight checks.
- `tests/test_bracket_metrics.py` — `unittest` coverage for ordered exact matches, missing/opening/closing brackets, punctuation differences (`[UGH!]` vs `[UGH]`), samples with no brackets, malformed nested/unmatched text, and aggregate behavior when no bracket references exist.
- `tests/test_custom_collator.py` — a lightweight fake processor/tokenizer test proving prompt/image tokens are `-100`, caption tokens including brackets are supervised, padding is `-100`, and a missing assistant delimiter fails loudly rather than silently masking every label.

**Existing files to modify**

- `custom_collator.py` — replace heuristic multi-pattern delimiter scanning with token-boundary validation based on the processor’s rendered assistant prefix. Cache the delimiter IDs once; find exactly one delimiter per sample; mask through the delimiter only; preserve every caption token through EOS as a label. Raise a descriptive `ValueError` containing the sample index/rendered template when no unique boundary is found. This makes zero loss caused by accidentally all-masked labels impossible to overlook.
- `generative_trainer.py` — import the reusable aggregate metric functions; generate from the unmasked prompt for each eval item; compute regular CER/exact accuracy and bracket-specific metrics; log `eval_bracket_exact_accuracy`, `eval_bracket_character_cer`, and `eval_bracket_samples`; reject an evaluation dataset with zero usable references. Preserve deterministic greedy decoding (`do_sample=False`) and include the selected input image tensors/grid metadata per sample.
- `sft_paddleocr_vl.py` — remove unused imports (`numpy`, `Trainer`, `ConcatDataset`); construct the training dataset with augmentation and the evaluation dataset with `augment=False` and `limit_size=data_args.eval_limit_size`; pass `eval_dataset=eval_dataset` to `GenerativeEvalTrainer`; enable step-based evaluation/checkpoint saving with matching cadence; set `load_best_model_at_end=True`, `metric_for_best_model="eval_bracket_exact_accuracy"`, and `greater_is_better=True` when the validation set contains brackets; retain a clearly documented CER fallback for a validation set without brackets. Remove the duplicate second `train()` call. Replace implicit automatic resume with an explicit `--resume_from_checkpoint` decision; never resume from `OUTPUT_DIR` merely because stale checkpoints exist. Print corpus statistics for both splits before training and fail fast if the train split has zero bracket-bearing examples while the eval split has them.
- `eval_brackets.py` — reuse `bracket_metrics.py` instead of duplicating regex and CER code; add CLI options for `--model-path`, `--max-new-tokens`, `--output-dir`, and optionally `--fail-under` (minimum exact bracket accuracy); make output machine-readable by writing a JSON summary alongside the readable report. Decode with `skip_special_tokens=True` consistently, avoid stripping meaningful characters, and return a nonzero exit code when the required threshold is missed.
- `eval_cer_wer.py` — use the common generation helper/decoding convention or common metrics module so offline evaluation agrees with trainer and bracket evaluation. Add an explicit `--model-path` override rather than requiring mutation of `.env` to assess a checkpoint.
- `sft_paddleocr_vl.bat` — remove hard-coded epoch duplication/conflicts where appropriate; pass a fresh output directory or an explicit `--resume_from_checkpoint`; document that reruns do not silently continue a stale checkpoint.
- `README.md` — document held-out-split rules, the preflight bracket-coverage report, deterministic eval behavior, checkpoint-selection metric, clean-start versus resume commands, and acceptance thresholds. Correct outdated claims that recommend merging eval into train or identify a nonexistent two-layer configuration problem.

**Files not to delete or modify for this fix**

- `configuration_paddleocr_vl.py`, `modeling_paddleocr_vl.py`, and model files inside `output/`/checkpoint directories remain untouched. Architecture edits do not explain the observed output because the active configuration already has 18 layers.

[Functions]
Centralize bracket analysis and generation evaluation, tighten the supervision boundary, and make training lifecycle decisions explicit.

**New functions in `bracket_metrics.py`**

- `extract_bracket_occurrences(text: str) -> list[BracketOccurrence]`: extracts ordered non-nested `[...]` constructs without crossing line breaks; unmatched `[` or `]` is recorded by validation/audit rather than silently treated as a correct construct.
- `validate_bracket_syntax(text: str) -> list[str]`: returns human-readable errors for unmatched, nested, or empty constructs according to the chosen policy (empty `[]` is valid only if it exists in labels; otherwise report it).
- `compute_character_error_rate(reference: str, prediction: str) -> float`: deterministic Levenshtein CER with `max(len(reference), 1)` denominator.
- `compute_bracket_sample_metrics(reference: str, prediction: str) -> BracketSampleMetrics`: compares ordered bracket blocks and their delimiter characters; it must distinguish missing brackets from incorrect content.
- `audit_caption_directory(data_dir: Path, extensions: Sequence[str]) -> BracketCorpusStats`: reads paired captions, counts constructs, and reports syntax problems before training.
- `aggregate_generation_metrics(references: Sequence[str], predictions: Sequence[str]) -> GenerationEvaluationMetrics`: validates matching sequence lengths, computes whitespace-normalized full OCR CER/exact accuracy, and computes bracket metrics over only references containing brackets.

**Modified functions**

- `CustomDataCollatorForVisionLanguageModeling.__call__` in `custom_collator.py`: render templates, tokenize, construct labels, and validate that supervised decoded content contains the expected caption. It must continue to return processor image inputs plus `labels` compatible with the model’s `-100` ignore index.
- `CustomDataCollatorForVisionLanguageModeling._find_subsequence` in `custom_collator.py`: either remove it if a single validated assistant delimiter replaces heuristic matching, or make it return/validate exactly one position and raise for zero/multiple matches. Do not retain the current silent `labels[i, :] = -100` fallback.
- `GenerativeEvalTrainer.evaluate` in `generative_trainer.py`: keep loss reporting but make generation metrics its source of model selection; do not trim `:` characters from references because colon handling can hide boundary errors; log the new bracket metrics exactly under `eval_*` names.
- `train` in `sft_paddleocr_vl.py`: retain separate train/eval datasets, establish eval/save strategy compatibility required by `load_best_model_at_end`, supply both datasets to the trainer, and execute exactly once.
- `evaluate_folder` in `eval_brackets.py` and `eval_cer_wer.py`: accept explicit configuration, call the shared metric code, preserve literal bracket characters during decoding/normalization, write reproducible reports, and return a summary object for CLI exit-code decisions.

**Removed behavior**

- Remove automatic checkpoint discovery/resume from `sft_paddleocr_vl.py`; migration is passing the desired `--resume_from_checkpoint PATH` explicitly.
- Remove the second `train()` call from the module entry point; migration is one invocation per batch script run.
- Remove duplicated local CER/bracket regex implementations from evaluation scripts; migration is imports from `bracket_metrics.py`.

[Classes]
Modify the custom trainer and collator contracts and add only small value-object classes for metrics.

- `CustomDataCollatorForVisionLanguageModeling` (`custom_collator.py`): add a cached assistant-boundary token sequence and strict boundary validation. It remains a callable dataclass and must preserve `max_length`, padding, vision input, and `return_tensors` behavior.
- `GenerativeEvalTrainer` (`generative_trainer.py`): retain inheritance from `transformers.Trainer`; add a generation configuration field such as `generation_max_new_tokens: int = 512` and use the shared metric aggregator. It must set the model back to train mode after evaluation even when generation succeeds, and surface informative exceptions for invalid labels.
- `BracketOccurrence`, `BracketSampleMetrics`, `BracketCorpusStats`, and `GenerationEvaluationMetrics` (`bracket_metrics.py`): immutable or conventional dataclasses with no I/O/model dependencies; they define the stable data contract used by both trainer logs and CLI reports.
- No classes are removed, and no model architecture class changes are part of this implementation.

[Dependencies]
Use the existing Python, Torch, Transformers, and standard-library stack; no third-party dependency additions or version changes are required.

`dataclasses`, `json`, `pathlib`, `re`, `collections`, and `unittest` are part of Python 3.10+. Keep the pinned `transformers==4.55.0` because the repository documentation identifies model custom-code compatibility constraints. Do not add a metrics package merely for bracket matching; the required calculations are small and must remain transparent and testable.

[Testing]
Validate supervision, deterministic metrics, training lifecycle configuration, and real held-out generation before accepting a retrained checkpoint.

1. Run `python -m unittest discover -s tests -v`. Unit tests must cover extraction, malformed-label reporting, ordered mismatch handling, metric aggregation, and collator label masks; the collator test must assert `[SIGH]` stays supervised.
2. Run a preflight audit for both `TRAIN_DATA_PATH` and `EVAL_DATA_PATH`. It must report sample counts, bracket-bearing sample counts, construct frequency, and malformed labels. Block a bracket-focused run if training has no bracket examples but validation does.
3. Run one small deterministic evaluation before training against the base model and save its JSON/text report. This establishes a comparable baseline and verifies `eval_bracket_samples ==` the number of bracket-bearing held-out examples.
4. Start a clean training run in a new output directory (or explicitly resume a named checkpoint). Confirm logs show non-augmented eval, repeated `eval_bracket_exact_accuracy`/`eval_bracket_character_cer`, and no second invocation of `train()`.
5. Evaluate every saved candidate/best checkpoint with `eval_brackets.py --model-path <checkpoint>`. Compare outputs using greedy decoding and identical `max_new_tokens` to `inference.py`.
6. Acceptance criteria: (a) no all-masked labels in a batch; (b) no malformed bracket labels in the measured split; (c) best-model selection is based on a real held-out bracket metric; (d) 100% exact bracket accuracy on the existing four-image smoke set; and (e) the same threshold on an expanded held-out bracket set assembled without copying images into training. Full OCR CER should not regress from the chosen baseline; document any tradeoff.

[Implementation Order]
Implement observability and correctness checks first, then wire deterministic validation/model selection, test, and only then retrain from an explicit starting point.

1. Add `bracket_metrics.py` plus its unit tests; port `eval_brackets.py` to it and record the current checkpoint baseline without changing data or model weights.
2. Add strict collator-boundary validation and fake-processor tests; verify a real batch from each split includes bracket caption tokens in unmasked labels.
3. Audit train/eval caption corpora and decide whether the train corpus has sufficient distinct bracket examples; add *new labeled training data* if coverage is inadequate, never move held-out evaluation files into training.
4. Refactor `GenerativeEvalTrainer` to aggregate/log the shared bracket metrics from greedy generation and to fail clearly for invalid evaluation labels.
5. Refactor `sft_paddleocr_vl.py` to retain separate datasets, disable validation augmentation, pass `eval_dataset`, enable compatible save/eval cadence and best-checkpoint loading, remove implicit resume and the duplicate `train()` invocation, and expose a clean/resume choice in `sft_paddleocr_vl.bat`.
6. Align `eval_cer_wer.py`, `eval_brackets.py`, and `inference.py` generation/decode options; add report/threshold CLI behavior and update `README.md` with the reproducible workflow.
7. Run unit/preflight tests, execute a clean training run, evaluate all checkpoints on the frozen four-image smoke set and expanded held-out set, and retain only the checkpoint selected by the defined bracket-aware acceptance criteria.
