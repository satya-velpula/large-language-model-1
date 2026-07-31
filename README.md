# Fine-Tuning a BERT-Style Transformer for Multi-Class Emotion Classification

Fine-tuning DistilBERT for six-way emotion classification, benchmarked against three
reference systems with formal statistical testing and a four-part ablation study.

**Author:** Prabhu Satya Dev Velpula (23093818)
**Module:** 7PAM2015 Research Methods, Part 3 — Large Language Models
**Date:** July 2026

---

## Summary

| Model | Accuracy | Macro F1 | ROC AUC |
|---|---|---|---|
| **Fine-tuned DistilBERT** | **0.9375** | **0.9132** | **0.9971** |
| TF-IDF + Logistic Regression | 0.8753 | 0.8530 | 0.9825 |
| TF-IDF + Naive Bayes | 0.7764 | 0.6555 | 0.9553 |
| Frozen DistilBERT + Logistic Regression | 0.6441 | 0.5974 | 0.9069 |

Across three random seeds the fine-tuned model achieved **0.9139 ± 0.0007** macro F1.

The improvement over the strongest baseline is statistically significant: McNemar's test
returned a chi-squared statistic of 104.34 (p < 0.000001) from 257 documents classified
correctly by the transformer alone against 71 by the baseline alone, corresponding to a
49.9% reduction in test-set errors. No bootstrap confidence interval overlapped that of
the fine-tuned model.

---

## Dataset

The CARER emotion corpus (Saravia et al., 2018), obtained from the Hugging Face Hub as
`dair-ai/emotion`. English Twitter messages labelled by distant supervision across six
emotion categories.

| Property | Value |
|---|---|
| Records after cleaning | 19,944 |
| Partitions | 13,960 train / 2,992 validation / 2,992 test (stratified) |
| Classes | sadness, joy, love, anger, fear, surprise |
| Class distribution | joy 33.8%, sadness 29.0%, anger 13.5%, fear 11.9%, love 8.2%, surprise 3.6% |
| Imbalance ratio | 9.40 |
| Token length | mean 22.3, 95th percentile 45, maximum 75 |

Because of the imbalance, macro-averaged F1 is the primary metric throughout and
inverse-frequency class weighting was applied during training.

---

## Method

**Model.** `distilbert-base-uncased` — 6 transformer layers, 768 hidden dimensions,
12 attention heads, 67.0M parameters, with a linear classification head.

**Sequence length.** Set to 64 tokens from the 95th percentile of the measured token
length distribution, truncating 0.25% of documents and 0.07% of total token content.

**Training.** AdamW with decoupled weight decay, linear warmup over 10% of steps followed
by linear decay, gradient clipping at norm 1.0, early stopping on validation macro F1.

**Selected hyperparameters.** Learning rate 5e-05, batch size 32, 3 epochs — chosen by
grid search over six configurations on the validation partition.

**Evaluation protocol.** A three-way stratified split was used rather than the more common
two-way split. Hyperparameter search, the ablation study and early stopping all select on
the validation partition; no test prediction or test-performance outcome was produced
before every design decision was fixed. The representative run for the detailed analyses
was fixed in advance as seed 42, rather than selected by ranking runs on test performance.

---

## Ablation study

Design factors ranked by measured effect on validation macro F1:

| Factor | Range examined | Effect |
|---|---|---|
| Encoder trainability | frozen vs full fine-tuning | +0.5050 |
| Training data volume | 10% to 100% (1,396 to 13,960 records) | +0.2785 |
| Sequence length | 16 to 64 tokens | +0.1853 |
| Learning rate | 2e-05 to 5e-05 | +0.0064 |
| Architecture | DistilBERT to BERT-base | +0.0025 |
| Batch size | 16 to 32 | +0.0002 |

Seed-to-seed standard deviation was 0.0007 macro F1. Effects of that order are not
distinguishable from run-to-run variation, which applies to the architecture comparison:
BERT-base scored 0.0025 higher than DistilBERT at roughly twice the training time and 63%
more parameters, so DistilBERT is preferred on efficiency rather than DistilBERT being
better.

The encoder-trainability ablation reports two frozen conditions. One holds the learning
rate constant across arms, giving a single-variable comparison but training the randomly
initialised head at a rate selected for a pretrained encoder. The other uses a
head-appropriate rate of 1e-03, which treats the frozen arm fairly but varies two
parameters. Both are reported (+0.5050 and +0.4566 respectively) because neither is
unambiguous alone.

---

## Error analysis

187 errors from 2,992 test documents, an error rate of 6.25%. The errors concentrate on
semantically adjacent category pairs:

| Confusion | Count | Share of errors |
|---|---|---|
| joy misread as love | 56 | 29.9% |
| fear misread as surprise | 30 | 16.0% |
| sadness misread as anger | 22 | 11.8% |

Both minority classes show precision well below recall — surprise at 0.7465 precision
against 0.9907 recall, love at 0.7966 against 0.9429 — meaning the model predicts them
more readily than their frequency alone would warrant. This is consistent with the
inverse-frequency class weighting, though no weighted-versus-unweighted comparison was run
to isolate it.

Mean confidence was 0.9804 on correct predictions against 0.8002 on errors, a separation
significant under Welch's t-test (t = 16.46, p < 0.000001). No formal calibration metric
was computed, so this establishes that confidence carries information about correctness,
not how closely it matches true probability.

---

## Computational cost

| Model | Macro F1 | Training (s) | Inference (s) | Documents/second |
|---|---|---|---|---|
| Fine-tuned DistilBERT | 0.9132 | 214.7 | 4.620 | 648 |
| TF-IDF + Logistic Regression | 0.8530 | 10.3 | 0.084 | 35,478 |
| TF-IDF + Naive Bayes | 0.6555 | 1.2 | 0.080 | 37,177 |
| Frozen DistilBERT + LR | 0.5974 | 58.7 | 4.707 | 636 |

Timings are single observations from one Colab T4 session and vary between runs. The timed
regions are also not identical across model families: the classical baselines include
vectorisation inside the timed block, whereas the transformer's tokenisation occurs during
loader construction immediately beforehand. The figures indicate orders of magnitude rather
than serving as precise benchmarks.

---

## Repository contents

```
.
├── README.md
├── LLM_Assignment3_BERT_Finetuning.ipynb    Annotated notebook, all cells executed
├── figures/                                 Ten figures generated by the notebook
│   ├── fig01_class_distribution.png
│   ├── fig02_length_distributions.png
│   ├── fig03_hyperparameter_search.png
│   ├── fig04_ablation_study.png
│   ├── fig05_training_curves.png
│   ├── fig06_model_comparison.png
│   ├── fig07_confusion_matrices.png
│   ├── fig08_per_class_performance.png
│   ├── fig09_roc_curves.png
│   └── fig10_confidence_analysis.png
└── results/                                 Result tables as CSV
    ├── table1_model_comparison.csv
    ├── table2_efficiency.csv
    ├── hyperparameter_search.csv
    ├── ablation_8-1_encoder_trainability.csv
    ├── ablation_8-2_sequence_length.csv
    ├── ablation_8-3_data_volume.csv
    ├── ablation_8-4_architecture.csv
    ├── multi_seed_results.csv
    ├── per_class_performance.csv
    ├── bootstrap_confidence_intervals.csv
    ├── mcnemar_tests.csv
    └── confusion_pairs.csv
```

**Viewing the notebook.** GitHub renders `.ipynb` files directly, including stored outputs
and figures, so the notebook can be read in the browser without downloading. If rendering
fails on a large file, the notebook can also be viewed through nbviewer.

---

## Reproducing the results

1. Open the notebook in Google Colab.
2. Set the runtime to a GPU: **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**.

Total runtime is approximately 60 to 70 minutes on a T4. The dataset is downloaded
programmatically from the Hugging Face Hub, so no manual file upload is required.

All random number generators are seeded and cuDNN is placed in deterministic mode, so
predictive metrics reproduce exactly. Timing measurements will differ between sessions.

**Dependencies:** `torch`, `transformers>=4.35`, `datasets>=2.14`, `accelerate>=0.24`,
`scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`. Only the Hugging Face
stack needs installing on Colab; the notebook does this in Section 0.1 and prints all
library versions for the record.

---

## Limitations

Performance was measured on held-out data from the same distribution as the training data,
so no claim about cross-domain or cross-lingual generalisation is supported. The corpus is
short informal English from a single social media source, labelled by distant supervision,
which admits noise of exactly the kind visible in the joy/love confusion. The
hyperparameter search covered six configurations over two parameters at a reduced epoch
budget, holding weight decay, warmup ratio and scheduler shape fixed. Class weighting was
applied throughout without an unweighted control.

---

## References

- Saravia, E., Liu, H-C. T., Huang, Y-H., Wu, J. and Chen, Y-S. (2018) 'CARER:
  Contextualized affect representations for emotion recognition', *Proceedings of EMNLP*,
  pp. 3687–3697.
- Vaswani, A. et al. (2017) 'Attention is all you need', *Advances in Neural Information
  Processing Systems*, 30.
- Devlin, J., Chang, M-W., Lee, K. and Toutanova, K. (2019) 'BERT: Pre-training of deep
  bidirectional transformers for language understanding', *NAACL-HLT*, pp. 4171–4186.
- Liu, Y. et al. (2019) 'RoBERTa: A robustly optimized BERT pretraining approach',
  *arXiv:1907.11692*.
- Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019) 'DistilBERT, a distilled version of
  BERT: smaller, faster, cheaper and lighter', *arXiv:1910.01108*.
- Loshchilov, I. and Hutter, F. (2019) 'Decoupled weight decay regularization', *ICLR*.
- Dietterich, T. G. (1998) 'Approximate statistical tests for comparing supervised
  classification learning algorithms', *Neural Computation*, 10(7), pp. 1895–1923.
- Efron, B. and Tibshirani, R. J. (1994) *An Introduction to the Bootstrap*. Chapman and
  Hall.
- Wolf, T. et al. (2020) 'Transformers: State-of-the-art natural language processing',
  *EMNLP: System Demonstrations*, pp. 38–45.
