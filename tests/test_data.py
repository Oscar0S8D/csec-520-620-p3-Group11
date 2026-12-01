import pandas as pd

from src.data import load_data


def test_history_uses_earlier_transactions_only(tmp_path):
    times = pd.to_datetime([
        "2020-01-01 00:00:00",
        "2020-01-01 01:00:00",
        "2020-01-02 02:00:00",
        "2020-01-02 03:00:00",
        "2020-01-02 04:00:00",
        "2020-01-02 05:00:00",
    ])
    rows = pd.DataFrame({
        "trans_date_trans_time": times,
        "dob": ["1990-01-01"] * 6,
        "cc_num": ["123"] * 6,
        "amt": [10, 20, 30, 40, 50, 60],
        "category": ["grocery"] * 6,
        "is_fraud": [0, 1, 0, 1, 0, 1],
    })
    train_path = tmp_path / "fraudTrain.csv"
    test_path = tmp_path / "fraudTest.csv"
    rows.iloc[:4].to_csv(train_path, index=False)
    rows.iloc[4:].to_csv(test_path, index=False)

    cfg = {"data": {
        "train_path": str(train_path),
        "test_path": str(test_path),
        "target": "is_fraud",
        "train_ratio": 0.5,
    }}
    result = load_data(cfg, feature_set="all")

    assert result["df_tr"]["velocity_last_24h"].tolist() == [0, 1]
    assert result["df_va"]["velocity_last_24h"].tolist() == [0, 1]
    assert result["df_te"]["velocity_last_24h"].tolist() == [2, 3]
    assert [len(result["y_tr"]), len(result["y_va"]), len(result["y_te"])] == [2, 2, 2]