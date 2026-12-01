# Data

This project uses the **Credit Card Transactions Fraud Detection Dataset** by
Kartik Shenoy on Kaggle: https://www.kaggle.com/datasets/kartik2112/fraud-detection
Accessed November 30, 2026. The transactions were generated with Sparkov;
they are simulated, not real bank transactions.

## Obtain the files

1. Open the Kaggle link above and download the dataset.
2. Extract `fraudTrain.csv` and `fraudTest.csv`.
3. Place both files in this `data/` directory with those exact names.
4. From the repository root, run `make setup` and then `make reproduce`.

Do not commit the CSV files to Git. `config.yaml` points to them using
`data.train_path` and `data.test_path`.

## Dataset and split

- `fraudTrain.csv`: 1,296,675 transactions, including 7,506 labeled fraud.
  The first 85% in time order is used for training; the last 15% is validation.
- `fraudTest.csv`: 555,719 later transactions, including 2,145 labeled fraud.
  This file is used for test evaluation.
- Target: `is_fraud` (`1` means fraud; `0` means legitimate).

The loader creates transaction amount, hour, merchant category, cardholder age,
and a count of earlier transactions on the same card within the previous
24 hours. Card numbers are used to calculate history, not as model features.
Scaling is fitted on the training split only.

Because these are simulated transactions, results do not establish performance
on real banking data.