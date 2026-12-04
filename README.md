# PersianQA — ParsBERT and XLM-R Transfer Benchmark

**Extractive Persian question answering with abstention**

A reproducible comparison of two publicly available Persian QA checkpoints before and after transfer to PersianQA. Given a question and a Persian passage, the system extracts a span from the passage or abstains.

**Evidence available in this package** — official dataset audit, an always-abstain reference, and automated tests of scoring and decoding. See [the experiment report](REPORT.md) for execution status.

## Checkpoints

| CLI key | Starting checkpoint |
|---|---|
| `parsbert` | [ParsBERT trained on PQuAD](https://huggingface.co/pedramyazdipoor/parsbert_question_answering_PQuAD) |
| `xlmr` | [XLM-RoBERTa Large trained on PQuAD](https://huggingface.co/pedramyazdipoor/persian_xlm_roberta_large) |

PersianQA is the target dataset and PQuAD is the checkpoints’ prior QA training dataset. Sources include the [PersianQA repository](https://github.com/sajjjadayobi/PersianQA) and [PQuAD paper](https://arxiv.org/abs/2202.06219).

## Run on Kaggle

Import **PersianQA.ipynb** into a new Kaggle Notebook using the editor's notebook import command. In Session Options, enable Internet and select a GPU accelerator. The notebook writes the embedded source files into the working directory and downloads the pinned public data and checkpoints. Only the notebook file is required for import. Results and checkpoints are stored under `/kaggle/working/PersianQA/runs`.

See the [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks).

## Reproduce the study

Use Python 3.11 or 3.12 and a CUDA-enabled PyTorch installation for the main benchmark. A GPU runtime with internet access can download the public dataset and weights automatically. For a CUDA 12.6 environment, one installation route is:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --out runs/smoke --smoke
python experiment.py --out runs/benchmark
```

All commands run from the project directory. Smoke mode uses 16 examples per split, one epoch, and both answerability groups. Use a fresh output directory for each benchmark invocation. On Windows, run from an activated virtual environment. On a constrained GPU use `--eval-batch 1`; `--length 256` further reduces memory, and changes the protocol so it should be used consistently across both models. Check GPU availability with `python -c "import torch; print(torch.cuda.is_available())"`.

```bash
python experiment.py --out runs/baseline --baseline-only
python experiment.py --out runs/parsbert --model parsbert --eval-batch 1
python experiment.py --out runs/full --layers 0
python experiment.py --out runs/audit --audit-only
```

The default updates the final two encoder layers and QA head for each model with two epochs, a 384-token window, 64-token overlap, a learning rate of 2e-5, and gradient accumulation over 16 microbatches. Full-weight fine-tuning is available via `--layers 0` and needs more GPU memory. For an offline run, place official JSON files in the chosen `--data` directory and pass `--local-models` pointing at folders `parsbert` and `xlmr` containing the corresponding Hugging Face model and tokenizer files.

## Protocol

1. Clean the training pool by dropping blank questions, identical annotated QA records and rows sharing a normalized title or passage with the official test set. Hold out 10% of cleaned normalized training titles for validation using seed 42. Preserve the official test split, record SHA-256 hashes and audit normalized overlap and character offsets. Trim answer boundaries when constructing training labels.
2. Predict start and end logits over sliding context windows. Restrict decoded spans to the passage and a maximum of 40 tokens. Score abstention using minimum CLS score across windows minus the best non-null span score.
3. For each checkpoint and stage, select the threshold that maximizes token F1 on validation. Resolve equal scores toward greater abstention. Baseline therefore means **source weights with target-domain threshold calibration**.
4. Evaluate both stages on the same official test examples. Report Exact Match and whitespace-token F1 against the best available reference, overall and by answerability. Normalization harmonizes Arabic/Persian yeh and kaf, digits, diacritics, punctuation and half-spaces. This project’s Persian-specific scores can differ from other scoring scripts.
5. Export the validation threshold, split metrics and a prediction record per example. Baseline errors with a plausible candidate can be compared to fine-tuned errors using the shared question ID.

## Outputs

| File | Contents |
|---|---|
| `data_audit.json` | Source revision, file hashes, split sizes and overlap audit |
| `run.json` | Execution settings, dependency versions and device |
| `comparison.md`, `metrics.json` | Before/after comparison and complete metrics |
| `<model>/*_predictions.json` | Question ID, gold answers, candidate, prediction, score and per-example metrics |
| `<model>/checkpoint/` | Fine-tuned weights and tokenizer |
| `<model>/training.json` | Epoch losses, feature count and parameter counts |

To query a trained checkpoint with its validation-calibrated threshold:

```bash
python answer.py --run runs/benchmark --model parsbert --context-file passage.txt --question "پایتخت ایران کجاست؟"
```

## Interpretation

Compare EM and F1 changes in percentage points on the paired test set. Read answerable and unanswerable scores together, since abstaining on every question already earns 30.00 overall F1. The audit checks exact and normalized overlap within PersianQA. Estimating overlap against the models’ upstream training data requires a separate cross-dataset study. The default experiment uses one split and one seed, so it describes this run’s transfer behavior.

Suggested CV wording once you have reviewed the implementation: *Implemented a reproducible Persian extractive question-answering benchmark for ParsBERT and XLM-RoBERTa, with article-level validation splits, abstention calibration, and EM/F1 evaluation.*
