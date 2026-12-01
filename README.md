# CSEC 520/620 Project 3 - Credit Card Fraud Detection

Group 11 compares fraud-detection approaches at a fixed analyst workload. The main question is whether adding a prior-transaction history feature improves fraud recall when analysts can review only the highest-risk 5% of transactions.

The project compares a rule-based baseline, logistic regression, and gradient-boosted decision trees (GBDT). The GBDT experiments compare static features with static features plus the number of prior transactions on the same card in the previous 24 hours.

## Dataset

We use the [Credit Card Transactions Fraud Detection dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection), which contains **simulated** transactions. Download `fraudTrain.csv` and `fraudTest.csv` from that page and place them in `data/` with those exact filenames. The CSV files are excluded from Git. See `data/README.md` for details.

The code uses the earlier portion of `fraudTrain.csv` for training, its later portion for validation, and the separately supplied, later `fraudTest.csv` for the final test. Rows are ordered by transaction time. The history feature counts only earlier transactions on the same card. Scaling is fitted on training rows.

## Reproduce

Requires Python 3.10+ and `make`. From the repository root:

```bash
make setup
make reproduce
```

`make reproduce` runs the five experiments configured in `config.yaml`. It writes combined metrics to `results/metrics.json`, a comparison table to `results/comparison_summary.csv`, and individual metrics and figures under `results/<experiment_name>/`.

On Windows, you can also run the training command directly in PowerShell after setup:

```powershell
.\.venv\Scripts\python.exe -m src.train --config config.yaml
```

Run the test with `make test` or `.\.venv\Scripts\python.exe -m pytest -q` in PowerShell.

## Current results and limits

On the held-out `fraudTest.csv`, GBDT with static features achieved **0.9888 recall at 5% analyst workload**. GBDT with the added history feature and class weighting achieved **0.9865**. In this experiment, the history feature did **not** improve recall over the static-feature model.

These results describe this simulated dataset and this split. They do not establish performance on real payment systems or on independently collected fraud data. The results can be regenerated with `make reproduce`.

## Team

- Manon Guastalli (mtg5070): Reporting
- Oscar Dorantes (osd3870): Evaluation
- Shefali Maurya (sm9991): Data engineering
- Srujan Vandavasi (sv9211): Modeling

## Submission

See `SUBMISSION.md` for the submission manifest and the course AI-use acknowledgment.