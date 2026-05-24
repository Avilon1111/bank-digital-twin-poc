from dataclasses import dataclass
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

try:
    from sklearn.frozen import FrozenEstimator
except Exception:
    FrozenEstimator = None

from .utils import make_risk_bucket


@dataclass
class PDModelResult:
    model: object
    calibrated_model: object
    pd_output: pd.DataFrame
    metrics: pd.DataFrame
    brier_baseline: pd.DataFrame
    calibration_table: pd.DataFrame
    feature_cols: list


def split_train_calib_holdout(X, y, random_state=42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=random_state
    )

    X_calib, X_holdout, y_calib, y_holdout = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )

    return X_train, X_calib, X_holdout, y_train, y_calib, y_holdout


def train_lightgbm(X_train, y_train, X_calib, y_calib, random_state=42):
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_calib, y_calib)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )

    return model


def calibrate_isotonic(model, X_calib, y_calib):
    if FrozenEstimator is not None:
        calibrated_model = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="isotonic")
    else:
        calibrated_model = CalibratedClassifierCV(estimator=model, method="isotonic", cv="prefit")

    calibrated_model.fit(X_calib, y_calib)
    return calibrated_model


def build_pd_output(raw_pred, calibrated_pred, y_holdout, client_ids=None):
    n = len(calibrated_pred)

    if client_ids is None:
        client_ids = [f"CL_{i:07d}" for i in range(1, n + 1)]

    out = pd.DataFrame({
        "client_id": client_ids,
        "pd_raw": np.asarray(raw_pred, dtype=float),
        "pd_calibrated": np.asarray(calibrated_pred, dtype=float),
        "target_default": np.asarray(y_holdout, dtype=int),
    })

    out["risk_bucket"] = make_risk_bucket(out["pd_calibrated"].values, q=10)
    out["risk_segment"] = pd.cut(
        out["risk_bucket"],
        bins=[0, 3, 6, 8, 10],
        labels=["low", "medium", "high", "critical"],
        include_lowest=True,
    ).astype(str)

    return out


def build_calibration_table(pd_output, n_buckets=10):
    df = pd_output.copy()
    df["bucket"] = pd.qcut(df["pd_calibrated"].rank(method="first"), q=n_buckets, labels=False) + 1

    table = (
        df.groupby("bucket")
        .agg(
            avg_pd=("pd_calibrated", "mean"),
            real_dr=("target_default", "mean"),
            count=("target_default", "count"),
            defaults=("target_default", "sum"),
        )
        .reset_index()
    )

    table["abs_error"] = (table["avg_pd"] - table["real_dr"]).abs()
    return table


def build_metrics_table(y_holdout, raw_pred, calibrated_pred):
    return pd.DataFrame([
        ["Количество наблюдений", len(y_holdout), len(y_holdout), "Holdout-выборка"],
        ["Default rate", float(np.mean(y_holdout)), float(np.mean(y_holdout)), "Фактическая доля дефолтов"],
        ["ROC-AUC", roc_auc_score(y_holdout, raw_pred), roc_auc_score(y_holdout, calibrated_pred), "Качество ранжирования"],
        ["PR-AUC", average_precision_score(y_holdout, raw_pred), average_precision_score(y_holdout, calibrated_pred), "Качество ранжирования при редком событии"],
        ["Brier Score", brier_score_loss(y_holdout, raw_pred), brier_score_loss(y_holdout, calibrated_pred), "Качество вероятностных оценок"],
    ], columns=["metric", "raw_model", "calibrated_model", "comment"])


def build_brier_baseline_table(y_holdout, raw_pred, calibrated_pred):
    y = np.asarray(y_holdout)
    default_rate = y.mean()
    default_pred = np.full(len(y), default_rate)

    default_brier = brier_score_loss(y, default_pred)

    out = pd.DataFrame([
        ["Zero probability baseline", "Всегда прогнозирует PD = 0", brier_score_loss(y, np.zeros(len(y))), "Наивный baseline"],
        ["Default-rate baseline", f"Всегда прогнозирует PD = default rate ({default_rate:.4f})", default_brier, "Ключевой baseline"],
        ["Raw LightGBM", "Некалиброванные вероятности LightGBM", brier_score_loss(y, raw_pred), "Вероятности до калибровки"],
        ["Calibrated LightGBM", "LightGBM + isotonic calibration", brier_score_loss(y, calibrated_pred), "Используется в downstream PoC"],
    ], columns=["model", "prediction_logic", "brier_score", "interpretation"])

    out["delta_vs_default_rate_baseline"] = out["brier_score"] - default_brier
    return out


def train_calibrated_pd_model(train_data_target, feature_cols, random_state=42):
    X = train_data_target[feature_cols]
    y = train_data_target["flag"]

    X_train, X_calib, X_holdout, y_train, y_calib, y_holdout = split_train_calib_holdout(X, y, random_state)

    model = train_lightgbm(X_train, y_train, X_calib, y_calib, random_state)
    calibrated_model = calibrate_isotonic(model, X_calib, y_calib)

    raw_pred = model.predict_proba(X_holdout)[:, 1]
    calibrated_pred = calibrated_model.predict_proba(X_holdout)[:, 1]

    pd_output = build_pd_output(raw_pred, calibrated_pred, y_holdout.values)

    metrics = build_metrics_table(y_holdout, raw_pred, calibrated_pred)
    brier_baseline = build_brier_baseline_table(y_holdout, raw_pred, calibrated_pred)
    calibration_table = build_calibration_table(pd_output)

    return PDModelResult(
        model=model,
        calibrated_model=calibrated_model,
        pd_output=pd_output,
        metrics=metrics,
        brier_baseline=brier_baseline,
        calibration_table=calibration_table,
        feature_cols=feature_cols,
    )
