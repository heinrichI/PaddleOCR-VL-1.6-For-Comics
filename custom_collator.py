from dataclasses import dataclass, field
from typing import Any, Optional, Union

import torch
from transformers import ProcessorMixin

@dataclass
class CustomDataCollatorForVisionLanguageModeling:
    """Build completion-only labels using one validated assistant boundary."""

    processor: ProcessorMixin
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"
    response_template: Union[str, list[int]] = field(default="Assistant:\n")
    bracket_weight: float = field(default=5.0, metadata={"help": "Weight multiplier for tokens inside bracket constructs"})
    _response_template_ids: list[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._response_template_ids = (
            self.processor.tokenizer.encode(self.response_template, add_special_tokens=False)
            if isinstance(self.response_template, str)
            else list(self.response_template)
        )
        if not self._response_template_ids:
            raise ValueError("assistant response template must tokenize to at least one token")

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        images = [example["images"] for example in examples]
        messages = [example["messages"] for example in examples]
        captions = [
            example.get("caption", self._caption_from_messages(message))
            for example, message in zip(examples, messages)
        ]
        texts = self.processor.apply_chat_template(messages, tokenize=False)
        output = self.processor(
            text=texts,
            images=images,
            padding=True,
            padding_side="right",
            pad_to_multiple_of=self.pad_to_multiple_of,
            truncation=False,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
            add_special_tokens=False,
        )

        labels = output["input_ids"].clone()
        labels[output["attention_mask"] == 0] = -100

        for index, caption in enumerate(captions):
            positions = self._find_subsequence(output["input_ids"][index], self._response_template_ids)
            if len(positions) != 1:
                raise ValueError(
                    "Expected exactly one assistant boundary for sample "
                    f"{index}, found {len(positions)}. Template={self.response_template!r}; "
                    f"rendered={texts[index]!r}"
                )
            labels[index, : positions[0] + len(self._response_template_ids)] = -100

            supervised = self.processor.tokenizer.decode(
                labels[index][labels[index] != -100].tolist(), skip_special_tokens=True
            )
            if caption and caption not in supervised:
                raise ValueError(
                    f"Assistant caption was not fully supervised for sample {index}. "
                    f"caption={caption!r}; decoded_labels={supervised!r}; rendered={texts[index]!r}"
                )

        # Build per-token loss weights: default 1.0 for supervised tokens, 0 for masked tokens.
        loss_weights = torch.ones_like(labels, dtype=torch.float32)
        loss_weights[labels == -100] = 0.0

        # Increase weight for tokens that belong to bracket constructs.
        for index in range(labels.size(0)):
            supervised_mask = labels[index] != -100
            token_ids = labels[index][supervised_mask].tolist()
            if not token_ids:
                continue
            # Decode each supervised token to text, then join to find bracket char spans.
            token_texts = [
                self.processor.tokenizer.decode([tid], skip_special_tokens=True) for tid in token_ids
            ]
            joined = "".join(token_texts)

            # find bracket spans like [ ... ]
            start = 0
            spans = []
            while True:
                l = joined.find("[", start)
                if l == -1:
                    break
                r = joined.find("]", l + 1)
                if r == -1:
                    break
                spans.append((l, r + 1))
                start = r + 1

            if not spans:
                continue

            # map char offsets to token indices
            cum = []
            acc = 0
            for t in token_texts:
                cum.append((acc, acc + len(t)))
                acc += len(t)

            supervised_positions = torch.where(supervised_mask)[0].tolist()
            for (c0, c1) in spans:
                for tok_idx, (a, b) in enumerate(cum):
                    if not (b <= c0 or a >= c1):
                        orig_pos = supervised_positions[tok_idx]
                        loss_weights[index, orig_pos] = float(self.bracket_weight)

        output["labels"] = labels
        output["loss_weights"] = loss_weights
        return output

    @staticmethod
    def _caption_from_messages(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return "".join(item.get("text", "") for item in message.get("content", []))
        raise ValueError("example has no assistant message/caption")

    @staticmethod
    def _find_subsequence(tensor, subsequence: list[int]) -> list[int]:
        values, size = tensor.tolist(), len(subsequence)
        return [
            index
            for index in range(len(values) - size + 1)
            if values[index : index + size] == subsequence
        ]