"""Load the provided fraud CSVs with chronological training, validation, and test splits."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

STATIC_COLS = [
    "amount",
    "transaction_hour",
    "merchant_category",
    "cardholder_age",
]

HISTORY_COLS = [
    "velocity_last_24h",
]


def load_data(cfg: dict, feature_set: str | None = None) -> dict:
    data_cfg = cfg["data"]
    train_df = pd.read_csv(
        data_cfg["train_path"],
        dtype={"cc_num": "string"},
        parse_dates=["trans_date_trans_time", "dob"],
    )
    test_df = pd.read_csv(
        data_cfg["test_path"],
        dtype={"cc_num": "string"},
        parse_dates=["trans_date_trans_time", "dob"],
    )

    train_df["_split"] = "development"
    test_df["_split"] = "test"
    df = pd.concat([train_df, test_df], ignore_index=True)
    df = df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    target_col = data_cfg["target"]

    df["amount"] = df["amt"]
    df["transaction_hour"] = df["trans_date_trans_time"].dt.hour
    df["merchant_category"] = df["category"]
    df["cardholder_age"] = (
        (df["trans_date_trans_time"] - df["dob"]).dt.days / 365.25
    )

    # Count earlier transactions on this card within the preceding 24 hours.
    velocity = np.zeros(len(df), dtype=np.int32)
    times = df["trans_date_trans_time"].to_numpy()
    for positions in df.groupby("cc_num", sort=False).indices.values():
        card_times = times[positions]
        window_starts = np.searchsorted(
            card_times, card_times - np.timedelta64(24, "h"), side="left"
        )
        velocity[positions] = np.arange(len(positions)) - window_starts
    df["velocity_last_24h"] = velocity

    y = df[target_col].values.astype(np.int64)

    f_set = feature_set or data_cfg.get("feature_set", "all")
    if f_set == "static":
        selected_cols = [c for c in STATIC_COLS if c in df.columns]
    elif f_set == "all":
        selected_cols = [c for c in (STATIC_COLS + HISTORY_COLS) if c in df.columns]
    else:
        raise ValueError(f"Unknown feature_set: {f_set}")

# Keep the provided test file separate and split development data by time.
    train_end = int(len(train_df) * data_cfg["train_ratio"])
    val_end = len(train_df)

    assert (df["_split"].iloc[:val_end] == "development").all()
    assert (df["_split"].iloc[val_end:] == "test").all()

    raw = df[selected_cols]
    X_tr_df = pd.get_dummies(raw.iloc[:train_end], dtype=float)
    X_va_df = pd.get_dummies(raw.iloc[train_end:val_end], dtype=float)
    X_te_df = pd.get_dummies(raw.iloc[val_end:], dtype=float)

# Validation and test use only columns established by training.
    X_va_df = X_va_df.reindex(columns=X_tr_df.columns, fill_value=0.0)
    X_te_df = X_te_df.reindex(columns=X_tr_df.columns, fill_value=0.0)

    X_tr, y_tr = X_tr_df.to_numpy(), y[:train_end]
    X_va, y_va = X_va_df.to_numpy(), y[train_end:val_end]
    X_te, y_te = X_te_df.to_numpy(), y[val_end:]

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_scaled = scaler.transform(X_va).astype(np.float32)
    X_te_scaled = scaler.transform(X_te).astype(np.float32)

    return {
        "X_tr": X_tr_scaled,
        "y_tr": y_tr,
        "X_va": X_va_scaled,
        "y_va": y_va,
        "X_te": X_te_scaled,
        "y_te": y_te,
        "df_tr": X_tr_df,
        "df_va": X_va_df,
        "df_te": X_te_df,
    }