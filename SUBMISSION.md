# Submission Manifest

## Team

- Manon Guastalli (mtg5070): Reporting
- Oscar Dorantes (osd3870): Evaluation
- Shefali Maurya (sm9991): Data engineering
- Srujan Vandavasi (sv9211): Modeling

## Course level

- [x] 520 (undergraduate)
- [ ] 620 (graduate)

## Problem

We compare fraud-detection methods when analysts can review only 5% of transactions. Our main question is whether a prior-transaction history feature improves fraud recall over static transaction features.

## Dataset

- Name/source: Credit Card Transactions Fraud Detection dataset, simulated transactions
- URL: https://www.kaggle.com/datasets/kartik2112/fraud-detection
- How to obtain it: Download `fraudTrain.csv` and `fraudTest.csv` from the dataset page and place both files in `data/` with their original filenames. See `data/README.md`.
- Target column: `is_fraud` (1 = fraud, 0 = non-fraud)

## How to reproduce

```bash
make setup
make reproduce
```

The two CSV files must be downloaded separately; they are not committed to Git. No GPU is required. On Windows, `make setup` uses the Python installation available as `python`.

## Claimed results

On the held-out `fraudTest.csv`, at 5% analyst workload:

- GBDT, static features, class weighted: recall 0.9888; precision 0.0763; F1 0.1417; ROC-AUC 0.9976
- GBDT, static plus history features, class weighted: recall 0.9865; precision 0.0762; F1 0.1414; ROC-AUC 0.9975

The history feature did not improve recall in this comparison. The dataset contains simulated transactions, so these results do not establish real-world fraud-detection performance.

## AI-use acknowledgment

Manon used ChatGPT to help interpret the project instructions, troubleshoot the Windows environment and data-loading code, and review documentation and results. Each team member should confirm whether any other substantive AI use needs to be added here before submission.