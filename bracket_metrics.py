"""Small, dependency-free metrics for square-bracket OCR evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Sequence


_BRACKET_PATTERN = re.compile(r"\[[^\[\]\r\n]*\]")


@dataclass(frozen=True)
class BracketOccurrence:
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class BracketSampleMetrics:
    reference_brackets: list[str]
    prediction_brackets: list[str]
    expected_bracket_characters: int
    predicted_bracket_characters: int
    bracket_character_cer: float
    exact_bracket_match: bool
    mismatches: list[tuple[str, str]]


@dataclass(frozen=True)
class BracketCorpusStats:
    total_samples: int
    samples_with_brackets: int
    total_constructs: int
    construct_counts: dict[str, int]
    opening_brackets: int
    closing_brackets: int
    empty_captions: int
    malformed_captions: list[str]


@dataclass(frozen=True)
class GenerationEvaluationMetrics:
    cer: float
    exact_match_accuracy: float
    bracket_exact_accuracy: float | None
    bracket_character_cer: float | None
    samples: int
    bracket_samples: int


def normalize_ocr_text(text: str) -> str:
    """Remove whitespace only; punctuation, including brackets, remains meaningful."""
    return "".join(text.split())


def extract_bracket_occurrences(text: str) -> list[BracketOccurrence]:
    return [BracketOccurrence(match.group(), match.start(), match.end()) for match in _BRACKET_PATTERN.finditer(text)]


def validate_bracket_syntax(text: str) -> list[str]:
    """Return syntax errors without treating malformed input as a bracket construct."""
    errors: list[str] = []
    opening_at: int | None = None
    for index, char in enumerate(text):
        if char == "[":
            if opening_at is not None:
                errors.append(f"nested opening bracket at offset {index}")
            else:
                opening_at = index
        elif char == "]":
            if opening_at is None:
                errors.append(f"unmatched closing bracket at offset {index}")
            else:
                opening_at = None
    if opening_at is not None:
        errors.append(f"unmatched opening bracket at offset {opening_at}")
    return errors


def compute_character_error_rate(reference: str, prediction: str) -> float:
    """Levenshtein CER using a nonzero denominator for empty references."""
    previous = list(range(len(prediction) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, pred_char in enumerate(prediction, start=1):
            current.append(min(previous[column] + 1, current[column - 1] + 1,
                               previous[column - 1] + (ref_char != pred_char)))
        previous = current
    return previous[-1] / max(len(reference), 1)


def compute_bracket_sample_metrics(reference: str, prediction: str) -> BracketSampleMetrics:
    expected = [item.value for item in extract_bracket_occurrences(reference)]
    predicted = [item.value for item in extract_bracket_occurrences(prediction)]
    expected_chars = "".join(char for char in reference if char in "[]")
    predicted_chars = "".join(char for char in prediction if char in "[]")
    mismatches = []
    for index in range(max(len(expected), len(predicted))):
        left = expected[index] if index < len(expected) else "(missing)"
        right = predicted[index] if index < len(predicted) else "(missing)"
        if left != right:
            mismatches.append((left, right))
    return BracketSampleMetrics(
        reference_brackets=expected,
        prediction_brackets=predicted,
        expected_bracket_characters=len(expected_chars),
        predicted_bracket_characters=len(predicted_chars),
        bracket_character_cer=compute_character_error_rate(expected_chars, predicted_chars),
        exact_bracket_match=not mismatches,
        mismatches=mismatches,
    )


def audit_caption_directory(data_dir: Path, extensions: Sequence[str] = (".png", ".jpg", ".jpeg")) -> BracketCorpusStats:
    captions: list[Path] = []
    for extension in extensions:
        captions.extend(sorted(Path(data_dir).glob(f"*{extension}")))
    constructs: Counter[str] = Counter()
    bracket_samples = opening = closing = empty = 0
    malformed: list[str] = []
    for image_path in captions:
        caption_path = image_path.with_suffix(".txt")
        if not caption_path.exists():
            continue
        text = caption_path.read_text(encoding="utf-8").strip()
        if not text:
            empty += 1
        occurrences = extract_bracket_occurrences(text)
        if occurrences:
            bracket_samples += 1
            constructs.update(item.value for item in occurrences)
        opening += text.count("[")
        closing += text.count("]")
        for error in validate_bracket_syntax(text):
            malformed.append(f"{caption_path}: {error}")
    return BracketCorpusStats(len(captions), bracket_samples, sum(constructs.values()), dict(constructs), opening, closing, empty, malformed)


def aggregate_generation_metrics(references: Sequence[str], predictions: Sequence[str]) -> GenerationEvaluationMetrics:
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have equal lengths")
    if not references:
        raise ValueError("evaluation requires at least one reference")
    normalized = [(normalize_ocr_text(ref), normalize_ocr_text(pred)) for ref, pred in zip(references, predictions)]
    sample_metrics = [compute_bracket_sample_metrics(ref, pred) for ref, pred in zip(references, predictions)]
    bracket_metrics = [metric for metric in sample_metrics if metric.reference_brackets]
    return GenerationEvaluationMetrics(
        cer=sum(compute_character_error_rate(ref, pred) for ref, pred in normalized) / len(normalized),
        exact_match_accuracy=sum(ref == pred for ref, pred in normalized) / len(normalized),
        bracket_exact_accuracy=(sum(metric.exact_bracket_match for metric in bracket_metrics) / len(bracket_metrics) if bracket_metrics else None),
        bracket_character_cer=(sum(metric.bracket_character_cer for metric in bracket_metrics) / len(bracket_metrics) if bracket_metrics else None),
        samples=len(references),
        bracket_samples=len(bracket_metrics),
    )


def as_dict(value: object) -> dict:
    """Convert a metric dataclass to JSON-ready data."""
    return asdict(value)