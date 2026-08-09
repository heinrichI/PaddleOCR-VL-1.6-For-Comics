"""General OCR evaluation aligned with eval_brackets.py decoding and CER."""
import argparse
import os

from dotenv import load_dotenv

from eval_brackets import evaluate_folder

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output-dir", default="eval_results")
    args = parser.parse_args()
    if not args.model_path:
        parser.error("--model-path or MODEL_PATH is required")
    evaluate_folder(args.data_dir, args.model_path, args.max_new_tokens, args.output_dir)


if __name__ == "__main__": main()