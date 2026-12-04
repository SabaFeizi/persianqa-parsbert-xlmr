"""Run the PersianQA transfer experiment using the official SQuAD-style files."""
import argparse
import gc
import importlib.metadata
import math
import os
from pathlib import Path

from protocol import REV, audit, calibrate, evaluate, splits, write_json

MODELS = {
    "parsbert": "pedramyazdipoor/parsbert_question_answering_PQuAD",
    "xlmr": "pedramyazdipoor/persian_xlm_roberta_large",
}
REVISIONS = {
    "parsbert": "a8d972acee499ada7435b2f9433c9cafc4d1601d",
    "xlmr": "aec1d0acc3730fd0edf6e84c4b382e8583b47ee3",
}


def encode(tokenizer, row, max_length, training):
    # Reserve room for context even if a future example has a very long question.
    question = row["question"].strip()
    if len(tokenizer.encode(question, add_special_tokens=False, verbose=False)) > 96:
        end = tokenizer(question, add_special_tokens=False,
                        return_offsets_mapping=True)["offset_mapping"][95][1]
        question = question[:end]
    windows = tokenizer(question, row["context"], truncation="only_second",
                        max_length=max_length, stride=64, return_overflowing_tokens=True,
                        return_offsets_mapping=True)
    for i, ids in enumerate(windows["input_ids"]):
        offsets = [offset if segment == 1 and offset[1] > offset[0] else None
                   for offset, segment in zip(windows["offset_mapping"][i], windows.sequence_ids(i))]
        cls = ids.index(tokenizer.cls_token_id)
        inputs = {key: windows[key][i] for key in tokenizer.model_input_names if key in windows}
        if training:
            start = end = cls
            for answer in row["answers"]:
                text = answer["text"]
                begin = answer["answer_start"] + len(text) - len(text.lstrip())
                stop = answer["answer_start"] + len(text.rstrip())
                first = next((j for j, o in enumerate(offsets) if o and o[0] <= begin < o[1]), None)
                last = next((j for j, o in enumerate(offsets) if o and o[0] < stop <= o[1]), None)
                if first is not None and last is not None and first <= last:
                    start, end = first, last
                    break
            yield inputs, start, end
        else:
            yield inputs, offsets, cls


def decode(starts, ends, offsets, cls):
    """Find the exact best legal span within 40 tokens in one window."""
    best = (-math.inf, 0, 0)
    for i, left in enumerate(offsets):
        if left is None:
            continue
        for j in range(i, min(i + 40, len(offsets))):
            right = offsets[j]
            if right is None:
                break
            score = starts[i] + ends[j]
            if score > best[0]:
                best = (score, left[0], right[1])
    return best, starts[cls] + ends[cls]


def predict(model, tokenizer, rows, args, device, torch):
    model.eval()
    features = [(i, f) for i, row in enumerate(rows)
                for f in encode(tokenizer, row, args.length, False)]
    best = [(-math.inf, 0, 0)] * len(rows)
    null = [math.inf] * len(rows)
    with torch.inference_mode():
        for k in range(0, len(features), args.eval_batch):
            chunk = features[k:k + args.eval_batch]
            batch = tokenizer.pad([f[0] for _, f in chunk],
                                  return_tensors="pt", pad_to_multiple_of=8).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(**batch)
            for (i, (_, offsets, cls)), starts, ends in zip(
                chunk, output.start_logits.float().tolist(), output.end_logits.float().tolist()
            ):
                candidate, cls_score = decode(starts, ends, offsets, cls)
                if candidate[0] > best[i][0]:
                    best[i] = candidate
                null[i] = min(null[i], cls_score)
    return [(row["context"][a:b], n - s) if math.isfinite(s) else ("", 1e6)
            for row, (s, a, b), n in zip(rows, best, null, strict=True)]


def train(model, tokenizer, rows, args, device, torch):
    if args.layers:
        model.base_model.requires_grad_(False)
        model.base_model.encoder.layer[-args.layers:].requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, foreach=False)
    features = [f for row in rows for f in encode(tokenizer, row, args.length, True)]

    def collate(examples):
        inputs, starts, ends = zip(*examples)
        batch = tokenizer.pad(list(inputs), return_tensors="pt", pad_to_multiple_of=8)
        batch["start_positions"] = torch.tensor(starts)
        batch["end_positions"] = torch.tensor(ends)
        return batch

    loader = torch.utils.data.DataLoader(
        features, batch_size=args.batch, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed)
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    updates = math.ceil(len(loader) / args.accumulation) * args.epochs
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1,
                                                  end_factor=0.05, total_iters=updates)
    history = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for step, batch in enumerate(loader):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = model(**batch.to(device)).loss
            block = min(args.accumulation, len(loader) - step // args.accumulation * args.accumulation)
            scaler.scale(loss / block).backward()
            loss_sum += loss.detach()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
        mean_loss = loss_sum.item() / len(loader)
        if not math.isfinite(mean_loss):
            raise RuntimeError("Training loss is non-finite")
        history.append(dict(epoch=epoch + 1, mean_batch_loss=mean_loss))
        print(f"Epoch {epoch + 1}/{args.epochs} | loss {mean_loss:.4f}", flush=True)
    return dict(trainable_parameters=sum(p.numel() for p in trainable),
                total_parameters=sum(p.numel() for p in model.parameters()),
                windows=len(features), epochs=history)


def write_comparison(out, summary):
    lines = ["# PersianQA benchmark", "",
             "| Model | Stage | Test N | EM (%) | F1 (%) | HasAns F1 (%) | NoAns F1 (%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key, stages in summary.items():
        for stage, record in stages.items():
            m = record["test"]
            lines.append(f"| {key} | {stage} | {m['overall']['n']} | "
                         f"{m['overall']['exact_match']:.2f} | {m['overall']['f1']:.2f} | "
                         f"{m['answerable']['f1']:.2f} | {m['unanswerable']['f1']:.2f} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/experiment"))
    parser.add_argument("--local-models", type=Path)
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2, help="Last encoder layers; 0 trains all layers")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.length < 168 or args.length > 512 or min(args.epochs, args.batch, args.eval_batch,
                                                     args.accumulation) < 1 or args.layers < 0:
        parser.error("Use length 168–512, positive batch/epoch settings and non-negative layers.")
    args.out.mkdir(parents=True, exist_ok=args.audit_only)
    parts, hashes, cleaning = splits(args.data, args.seed)
    write_json(args.out / "data_audit.json",
               dict(source_revision=REV, split_seed=args.seed, sha256=hashes,
                    cleaning=cleaning, splits=audit(parts)))
    if args.audit_only:
        return

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, set_seed

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train_rows, validation, test = parts
    if args.smoke:
        # Keep both answerability groups in each tiny deterministic subset.
        train_rows, validation, test = [
            [r for r in rows if r["answers"]][:8] + [r for r in rows if not r["answers"]][:8]
            for rows in parts
        ]
        args.epochs = 1
    write_json(args.out / "run.json", dict(
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        versions={p: importlib.metadata.version(p) for p in ("torch", "transformers")},
        n=dict(train=len(train_rows), validation=len(validation), test=len(test))))
    summary = {}
    for key in MODELS if args.model == "both" else (args.model,):
        set_seed(args.seed)
        folder = args.out / key
        folder.mkdir()
        source = args.local_models / key if args.local_models else MODELS[key]
        revision = None if args.local_models else REVISIONS.get(key)
        tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, revision=revision)
        if not tokenizer.is_fast:
            raise RuntimeError(f"{key} requires a fast tokenizer with character offsets")
        # The upstream ParsBERT notebook applies "classifier" to every token,
        # producing start/end logits in the same order as Transformers' QA head.
        mapping = {r"^classifier\.(weight|bias)$": r"qa_outputs.\1"} if key == "parsbert" else None
        model, loading = AutoModelForQuestionAnswering.from_pretrained(
            source, revision=revision, key_mapping=mapping, output_loading_info=True
        )
        if any(name.startswith("qa_outputs.") for name in loading["missing_keys"]):
            raise RuntimeError(f"{key}: the checkpoint QA head did not load")
        model = model.to(device)
        write_json(folder / "model_source.json", dict(source=str(source),
                   revision=getattr(model.config, "_commit_hash", None) or revision))
        stages = summary[key] = {}
        for stage in ("baseline",) if args.baseline_only else ("baseline", "fine_tuned"):
            print(f"{key} | {stage}", flush=True)
            if stage == "fine_tuned":
                write_json(folder / "training.json", train(model, tokenizer, train_rows, args, device, torch))
                model.save_pretrained(folder / "checkpoint")
                tokenizer.save_pretrained(folder / "checkpoint")
            val_candidates = predict(model, tokenizer, validation, args, device, torch)
            threshold = calibrate(validation, val_candidates)
            val_metrics, _ = evaluate(validation, val_candidates, threshold)
            test_candidates = predict(model, tokenizer, test, args, device, torch)
            test_metrics, records = evaluate(test, test_candidates, threshold)
            stages[stage] = dict(threshold=threshold, validation=val_metrics, test=test_metrics)
            write_json(folder / f"{stage}_predictions.json", records)
            write_json(args.out / "metrics.json", summary)
            write_comparison(args.out, summary)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

