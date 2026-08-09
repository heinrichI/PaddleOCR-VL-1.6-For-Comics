import unittest

import torch

from custom_collator import CustomDataCollatorForVisionLanguageModeling


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False): return [ord(char) for char in text]
    def decode(self, ids, skip_special_tokens=True): return "".join(chr(token) for token in ids if token >= 0)


class FakeProcessor:
    tokenizer = FakeTokenizer()
    def apply_chat_template(self, messages, tokenize=False):
        return ["User: OCR\nAssistant:\n" + message[-1]["content"][0]["text"] for message in messages]
    def __call__(self, *, text, images, **kwargs):
        encoded, width = [self.tokenizer.encode(item) for item in text], max(map(len, [self.tokenizer.encode(item) for item in text]))
        return {"input_ids": torch.tensor([item + [0] * (width - len(item)) for item in encoded]),
                "attention_mask": torch.tensor([[1] * len(item) + [0] * (width - len(item)) for item in encoded])}


class CustomCollatorTests(unittest.TestCase):
    def example(self, caption="[SIGH]"):
        return {"images": [object()], "caption": caption, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "OCR:"}]},
            {"role": "assistant", "content": [{"type": "text", "text": caption}]},
        ]}

    def test_masks_prompt_and_keeps_bracket_caption_supervised(self):
        collator = CustomDataCollatorForVisionLanguageModeling(FakeProcessor())
        batch = collator([self.example(), self.example("OK")])
        labels, start = batch["labels"], len("User: OCR\nAssistant:\n")
        self.assertTrue(torch.all(labels[0, :start] == -100))
        self.assertEqual(FakeTokenizer().decode(labels[0][labels[0] != -100].tolist()), "[SIGH]")
        self.assertTrue(torch.all(labels[0, len("User: OCR\nAssistant:\n[SIGH]"):] == -100))

        # Ensure loss_weights present and bracket tokens are upweighted
        self.assertIn("loss_weights", batch)
        loss_weights = batch["loss_weights"]
        # supervised token positions
        supervised_positions = torch.where(labels[0] != -100)[0]
        # for FakeTokenizer each char is a token; find bracket span indices
        decoded = FakeTokenizer().decode(labels[0][labels[0] != -100].tolist())
        l = decoded.find("[")
        r = decoded.find("]")
        self.assertNotEqual(l, -1)
        self.assertNotEqual(r, -1)
        # check weights for tokens within the bracket span are >1
        for tok_idx in range(l, r + 1):
            orig_pos = supervised_positions[tok_idx].item()
            self.assertGreater(loss_weights[0, orig_pos].item(), 1.0)

    def test_missing_assistant_boundary_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "Expected exactly one assistant boundary"):
            CustomDataCollatorForVisionLanguageModeling(FakeProcessor(), response_template="Missing:")([self.example()])


if __name__ == "__main__": unittest.main()