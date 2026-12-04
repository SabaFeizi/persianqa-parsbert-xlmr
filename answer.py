"""Extract an answer from a passage with a calibrated experiment checkpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experiment import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", choices=("parsbert", "xlmr"), required=True)
    parser.add_argument("--context-file", type=Path, required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    results = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    threshold = results[args.model]["fine_tuned"]["threshold"]
    source = args.run / args.model / "checkpoint"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(source).to(device)
    rows = [dict(context=args.context_file.read_text(encoding="utf-8-sig"), question=args.question)]
    options = SimpleNamespace(length=run["settings"]["length"], eval_batch=4)
    [(candidate, margin)] = predict(model, tokenizer, rows, options, device, torch)
    answer = candidate if margin <= threshold else ""
    print(json.dumps(dict(answer=answer, abstained=not answer, null_margin=margin,
                          threshold=threshold), ensure_ascii=False))


if __name__ == "__main__":
    main()
