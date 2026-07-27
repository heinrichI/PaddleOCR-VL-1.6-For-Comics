from dataclasses import dataclass, field
from typing import Any, Optional, Union

from transformers import ProcessorMixin


@dataclass
class CustomDataCollatorForVisionLanguageModeling:
    """
    Vision-language data collator with completion-only loss support.

    Masks instruction/prompt tokens so the model only learns from assistant
    responses. Works with messages format datasets.

    Args:
        processor: The model processor with tokenizer
        max_length: Maximum sequence length (image + text tokens)
        pad_to_multiple_of: Pad to multiple for GPU efficiency (e.g., 8 for A100)
        return_tensors: Format of returned tensors
        response_template: String marking start of assistant response
    """

    processor: ProcessorMixin
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"
    response_template: Union[str, list[int]] = field(default="Assistant:\n")

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        images = [example["images"] for example in examples]
        messages = [example["messages"] for example in examples]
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

        response_patterns = [
            "Assistant:\n",
            "Assistant: ",
            "Assistant:",
            "assistant:\n",
            "ASSISTANT:\n",
        ]

        for i in range(len(labels)):
            found = False

            for pattern in response_patterns:
                pattern_ids = self.processor.tokenizer.encode(
                    pattern, add_special_tokens=False
                )
                positions = self._find_subsequence(output["input_ids"][i], pattern_ids)

                if positions:
                    response_start = positions[0] + len(pattern_ids)
                    labels[i, :response_start] = -100
                    found = True
                    break

            if not found:
                assistant_ids = self.processor.tokenizer.encode(
                    "Assistant", add_special_tokens=False
                )
                positions = self._find_subsequence(output["input_ids"][i], assistant_ids)

                if positions:
                    pos_after_assistant = positions[0] + len(assistant_ids)
                    response_start = pos_after_assistant

                    for offset in range(min(3, len(output["input_ids"][i]) - pos_after_assistant)):
                        token_id = output["input_ids"][i, pos_after_assistant + offset].item()
                        token_str = self.processor.tokenizer.decode([token_id])

                        if ":" in token_str:
                            response_start = pos_after_assistant + offset + 1
                            if response_start < len(output["input_ids"][i]):
                                next_token = self.processor.tokenizer.decode(
                                    [output["input_ids"][i, response_start].item()]
                                )
                                if next_token in [" ", "\n", ""] or not next_token.strip():
                                    response_start += 1
                            break

                    labels[i, :response_start] = -100
                else:
                    labels[i, :] = -100

        output["labels"] = labels
        return output

    def _find_subsequence(self, tensor, subsequence: list[int]) -> list[int]:
        positions = []
        subseq_len = len(subsequence)

        for i in range(len(tensor) - subseq_len + 1):
            if all(tensor[i + j] == subsequence[j] for j in range(subseq_len)):
                positions.append(i)

        return positions
