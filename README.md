# PersianQA — Extractive Question Answering with Abstention

**Start here: [View the executed notebook and its outputs on GitHub](PersianQA_Research_2026.ipynb) · [Open the original notebook in Google Colab](https://colab.research.google.com/drive/1pnhEi9puR9UUPzzVgeNekZOc_NUtc2FO)**

Given a Persian passage and question, the reader returns an answer span from the passage with character offsets, or abstains when its score falls below a validation-calibrated threshold.

## Recorded Colab results

The executed notebook trained mmBERT-small with rank-stabilized LoRA (rsLoRA) for three epochs on a Tesla T4 using seed 42. The grouped development split contained 7,658 training questions and 1,340 validation questions.

| Method | Exact match | Token F1 | Coverage |
| --- | ---: | ---: | ---: |
| Always abstain | 30.00% | 30.00% | 0.00% |
| Lexical sentence selection | 28.36% | 30.64% | 9.48% |
| mmBERT-small + rsLoRA | **41.94%** | **61.80%** | **65.30%** |

The reader gained 31.16 F1 points over the lexical baseline. Its grouped-bootstrap 95% F1 interval was 59.28–64.27. Checkpoint selection and abstention calibration used the same validation split, so these figures describe one development run. Official held-out test results and multi-seed comparisons are pending.

## Reproduce the Colab run

1. Open the notebook in Google Colab and select a GPU runtime.
2. Run the setup cell and use MODE = "public_dev", RUN_MATRIX = ("mmbert-small-rslora",), MODEL_SEEDS = (42,), and RUN_QWEN = False.
3. Run the notebook from top to bottom. The results cell prints the comparison, and the notebook writes diagnostic artifacts under runs/.

The notebook validates answer offsets, groups related articles and passages before splitting, decodes extractive spans in sliding windows, and reports normalized and raw Exact Match, token F1, coverage, and wrong-answer risk. The checkpoint demo returns a passage span with character offsets or an abstention.

## Separate ParsBERT and XLM-R transfer experiment

[experiment.py](experiment.py), [the local Jupyter notebook](PersianQA-Jupyter.ipynb), and [the transfer experiment report](REPORT.md) cover the separate comparison of two PQuAD-adapted checkpoints on PersianQA. The scripts audit the dataset and support before-and-after evaluation on the official test split. A local ParsBERT smoke test ran on 16 examples. A full before-and-after comparison for both transfer models is pending. The Colab results above apply to mmBERT-small + rsLoRA.

With a compatible PyTorch installation, install [the transfer dependencies](requirements.txt) and run the local checks from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --out runs/audit --audit-only
python experiment.py --out runs/smoke --smoke --model parsbert
python experiment.py --out runs/benchmark
```

## Sources

- [PersianQA dataset](https://github.com/sajjjadayobi/PersianQA)
- [mmBERT-small checkpoint](https://huggingface.co/jhu-clsp/mmBERT-small)
- [Rank-stabilized LoRA paper](https://arxiv.org/abs/2312.03732)
- [PQuAD dataset paper](https://arxiv.org/abs/2202.06219)
