import numpy as np
import pandas as pd


def build_ohe_share_features(df, encoded_features=None, is_train=True):
    df = df.copy()

    feature_columns = [
        c for c in df.columns
        if c not in ["id", "rn"]
    ]

    dummies = pd.get_dummies(
        df[feature_columns],
        columns=feature_columns,
        dtype=np.uint8,
    )

    current_dummy_features = dummies.columns.astype(str).tolist()

    ohe = pd.concat(
        [
            df[["id"]].reset_index(drop=True),
            dummies.reset_index(drop=True),
        ],
        axis=1,
    )

    features = (
        ohe
        .groupby("id")[current_dummy_features]
        .sum()
        .reset_index()
    )

    history_len = (
        df
        .groupby("id")["rn"]
        .count()
        .reset_index()
        .rename(columns={"rn": "credit_history_len"})
    )

    features = features.merge(
        history_len,
        on="id",
        how="left",
    )

    if is_train:
        encoded_features = current_dummy_features

    else:
        if encoded_features is None:
            raise ValueError(
                "Для test/inference нужно передать encoded_features из train."
            )

        missing_cols = [
            col for col in encoded_features
            if col not in features.columns
        ]

        if missing_cols:
            missing_df = pd.DataFrame(
                0,
                index=features.index,
                columns=missing_cols,
                dtype=np.uint8,
            )

            features = pd.concat(
                [features, missing_df],
                axis=1,
            )

        features = features[
            ["id"] + encoded_features + ["credit_history_len"]
        ].copy()

    features[encoded_features] = features[encoded_features].div(
        features["credit_history_len"],
        axis=0,
    )

    return features, encoded_features


def build_last_credit_features(df):
    last_rows = (
        df
        .sort_values(["id", "rn"])
        .groupby("id")
        .tail(1)
        .copy()
    )

    last_rows = last_rows.drop(columns=["rn"])

    feature_columns = [
        c for c in last_rows.columns
        if c != "id"
    ]

    last_ohe = pd.get_dummies(
        last_rows[feature_columns],
        columns=feature_columns,
        dtype=np.uint8,
    )

    last_ohe.columns = [
        "last_" + str(c)
        for c in last_ohe.columns
    ]

    last_features = pd.concat(
        [
            last_rows[["id"]].reset_index(drop=True),
            last_ohe.reset_index(drop=True),
        ],
        axis=1,
    )

    return last_features


def build_features(df, encoded_features=None, is_train=True):
    share_features, encoded_features = build_ohe_share_features(
        df,
        encoded_features=encoded_features,
        is_train=is_train,
    )

    last_features = build_last_credit_features(df)

    features = share_features.merge(
        last_features,
        on="id",
        how="left",
    )

    features = features.fillna(0)

    return features, encoded_features


def prepare_train_test_features(
    train_history,
    test_history,
    train_target,
):
    train_data, encoded_features = build_features(
        train_history,
        encoded_features=None,
        is_train=True,
    )

    test_data, _ = build_features(
        test_history,
        encoded_features=encoded_features,
        is_train=False,
    )

    train_data_target = train_target.merge(
        train_data,
        on="id",
        how="inner",
    )

    feature_cols = [
        c for c in train_data_target.columns
        if c not in ["id", "flag"]
    ]

    missing_in_test = [
        c for c in feature_cols
        if c not in test_data.columns
    ]

    if missing_in_test:
        missing_df = pd.DataFrame(
            0,
            index=test_data.index,
            columns=missing_in_test,
            dtype=np.uint8,
        )

        test_data = pd.concat(
            [test_data, missing_df],
            axis=1,
        )

    test_data = test_data[
        ["id"] + feature_cols
    ].copy()

    return train_data_target, test_data, feature_cols, encoded_features