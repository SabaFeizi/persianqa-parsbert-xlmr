# PersianQA Transfer Benchmark — Experiment Report

## Objective

Evaluate two PQuAD-adapted checkpoints on PersianQA before and after transfer learning. The task is extractive question answering with the option to abstain. The two starting checkpoints are ParsBERT and XLM-RoBERTa Large.

## Verified data corrections

| Issue | Action |
|---|---|
| Ten duplicate training-pool records with matching question, passage and answers | Kept the first record in each group |
| One question containing only punctuation after normalization | Excluded the row from the training pool |
| Ten training-pool rows under a title that matches an official test title after Persian normalization | Excluded the affected training-pool rows |
| Seven whitespace-padded answer annotations in the cleaned training split | Trimmed the annotated boundaries when constructing training labels, using the original passage coordinates |

The raw official test file and all 930 test records were preserved. Ten test answer annotations have surrounding whitespace. Evaluation normalization handles that whitespace. Both official source files are identified by their SHA-256 hashes, and the IDs of all 21 excluded training-pool records are recorded in [the audit JSON](evidence/data_audit.json).

| Split | Questions | Raw article titles | Unanswerable questions |
|---|---:|---:|---:|
| Train | 8,087 | 809 | 2,425 |
| Validation | 900 | 90 | 270 |
| Official test | 930 | 93 | 279 |

The cleaned splits have zero shared normalized article titles and zero shared normalized passages. Every gold annotation checked matched the original passage at its recorded character offset. The audit covers the structural issues listed above. It provides no manual judgment of semantic ambiguity, reference completeness, or potential overlap with upstream PQuAD training data.

## Recorded results and verification

The always-abstain reference achieved **30.00% Exact Match and 30.00% token F1** on the official test set. This reference captures the test set's unanswerable-question rate. The reference metrics are available in [always_abstain.json](evidence/always_abstain.json). Five local regression tests cover normalization, scoring, threshold calibration, span decoding, and training-pool cleaning.

The pretrained model downloads and CUDA setup did not complete locally after repeated connection interruptions. Before-and-after scores and trained model checkpoints remain pending. The standalone notebook is prepared for Kaggle import. Import and GPU training have not been verified in a signed-in Kaggle session.

## Evaluation design

Use seed 42 to group the cleaned training pool by normalized article title and reserve validation articles. Calibrate a separate abstention threshold on validation for each checkpoint and stage. Evaluate both stages on the same official test examples. Report Exact Match and token F1 overall and by answerability. The default fine-tuning run updates the final two encoder layers and QA head for each model.

## Local Jupyter verification

The public ParsBERT checkpoint labels its per-token span projection as classifier. The runner maps those weights to the Transformers QA head and stops if the head is missing. This mapping was checked against the upstream training notebook.

A 16-question ParsBERT smoke run completed, including an evaluation before and after one training epoch. It verified that the checkpoint, training loop and evaluation run locally. It is not the 930-question benchmark. No full model comparison is available yet.
