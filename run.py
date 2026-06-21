from pathlib import Path
import json
import numpy as np
import pandas as pd

from src.preprocessing import build_features
from src.models import (
    StandardScalerScratch,
    LinearRegressionScratch,
    LogisticRegressionScratch,
)
from src.metrics import classification_metrics, regression_metrics
from src.utils import (
    stratified_train_valid_split,
    stratified_kfold_indices,
    kfold_indices,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


def tune_logistic_regression(X, y, alphas, thresholds, n_splits=5, seed=42):
    """Tuning alpha và classification threshold bằng stratified K-fold CV."""
    X_values = X.values.astype(float)
    y = np.asarray(y, dtype=int)

    best = None
    all_results = []

    for alpha in alphas:
        fold_probabilities = []
        fold_targets = []

        for train_idx, valid_idx in stratified_kfold_indices(y, n_splits=n_splits, seed=seed):
            scaler = StandardScalerScratch()
            X_train = scaler.fit_transform(X_values[train_idx])
            X_valid = scaler.transform(X_values[valid_idx])

            model = LogisticRegressionScratch(alpha=alpha, max_iter=50)
            model.fit(X_train, y[train_idx])

            proba = model.predict_proba(X_valid)
            fold_probabilities.append(proba)
            fold_targets.append(y[valid_idx])

        proba_all = np.concatenate(fold_probabilities)
        y_all = np.concatenate(fold_targets)

        for threshold in thresholds:
            pred_all = (proba_all >= threshold).astype(int)
            metric = classification_metrics(y_all, pred_all, proba_all)

            row = {
                "alpha": float(alpha),
                "threshold": float(threshold),
                **metric,
            }
            all_results.append(row)

            score = (metric["accuracy"], metric["f1"], -metric["log_loss"])
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "alpha": float(alpha),
                    "threshold": float(threshold),
                    "cv_metrics": metric,
                }

    return best, all_results


def evaluate_logistic_holdout(X, y, alpha, threshold, seed=42):
    """Đánh giá holdout 80/20 để có báo cáo dễ đọc."""
    X_values = X.values.astype(float)
    y = np.asarray(y, dtype=int)

    train_idx, valid_idx = stratified_train_valid_split(y, valid_size=0.2, seed=seed)

    scaler = StandardScalerScratch()
    X_train = scaler.fit_transform(X_values[train_idx])
    X_valid = scaler.transform(X_values[valid_idx])

    model = LogisticRegressionScratch(alpha=alpha, max_iter=50)
    model.fit(X_train, y[train_idx])

    proba_valid = model.predict_proba(X_valid)
    pred_valid = (proba_valid >= threshold).astype(int)

    return classification_metrics(y[valid_idx], pred_valid, proba_valid)


def train_final_logistic_and_predict(X_train, y, X_test, alpha, threshold):
    """Train trên toàn bộ train.csv rồi dự đoán test.csv."""
    scaler = StandardScalerScratch()
    X_train_scaled = scaler.fit_transform(X_train.values.astype(float))
    X_test_scaled = scaler.transform(X_test.values.astype(float))

    model = LogisticRegressionScratch(alpha=alpha, max_iter=50)
    model.fit(X_train_scaled, np.asarray(y, dtype=int))

    proba = model.predict_proba(X_test_scaled)
    pred = (proba >= threshold).astype(int)

    return pred, proba


def tune_linear_regression(X, y, alphas, n_splits=5, seed=42, log_target=True):
    """
    Tuning alpha cho Linear/Ridge Regression bằng K-fold CV.

    Với Fare, phân phối bị lệch phải nên mặc định train trên log1p(Fare),
    sau đó inverse về Fare để tính RMSE/MAE/R2.
    """
    X_values = X.values.astype(float)
    y_raw = np.asarray(y, dtype=float)
    y_model = np.log1p(y_raw) if log_target else y_raw

    best = None
    all_results = []

    for alpha in alphas:
        fold_y_true = []
        fold_y_pred = []

        for train_idx, valid_idx in kfold_indices(len(y_model), n_splits=n_splits, seed=seed):
            scaler = StandardScalerScratch()
            X_train = scaler.fit_transform(X_values[train_idx])
            X_valid = scaler.transform(X_values[valid_idx])

            model = LinearRegressionScratch(alpha=alpha)
            model.fit(X_train, y_model[train_idx])

            pred_model = model.predict(X_valid)
            pred_raw = np.expm1(pred_model) if log_target else pred_model
            pred_raw = np.clip(pred_raw, 0.0, None)

            fold_y_true.append(y_raw[valid_idx])
            fold_y_pred.append(pred_raw)

        y_true_all = np.concatenate(fold_y_true)
        y_pred_all = np.concatenate(fold_y_pred)
        metric = regression_metrics(y_true_all, y_pred_all)

        row = {
            "alpha": float(alpha),
            **metric,
        }
        all_results.append(row)

        score = (-metric["RMSE"], metric["R2"])
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "alpha": float(alpha),
                "cv_metrics": metric,
            }

    return best, all_results


def evaluate_linear_holdout(X, y, alpha, seed=42, log_target=True):
    X_values = X.values.astype(float)
    y_raw = np.asarray(y, dtype=float)
    y_model = np.log1p(y_raw) if log_target else y_raw

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_raw))
    rng.shuffle(idx)

    valid_size = int(round(0.2 * len(idx)))
    valid_idx = np.array(sorted(idx[:valid_size]))
    train_idx = np.array(sorted(idx[valid_size:]))

    scaler = StandardScalerScratch()
    X_train = scaler.fit_transform(X_values[train_idx])
    X_valid = scaler.transform(X_values[valid_idx])

    model = LinearRegressionScratch(alpha=alpha)
    model.fit(X_train, y_model[train_idx])

    pred_model = model.predict(X_valid)
    pred_raw = np.expm1(pred_model) if log_target else pred_model
    pred_raw = np.clip(pred_raw, 0.0, None)

    return regression_metrics(y_raw[valid_idx], pred_raw)


def train_final_linear_and_predict(X_train, y, X_test, alpha, log_target=True):
    y_raw = np.asarray(y, dtype=float)
    y_model = np.log1p(y_raw) if log_target else y_raw

    scaler = StandardScalerScratch()
    X_train_scaled = scaler.fit_transform(X_train.values.astype(float))
    X_test_scaled = scaler.transform(X_test.values.astype(float))

    model = LinearRegressionScratch(alpha=alpha)
    model.fit(X_train_scaled, y_model)

    pred_model = model.predict(X_test_scaled)
    pred_raw = np.expm1(pred_model) if log_target else pred_model
    pred_raw = np.clip(pred_raw, 0.0, None)

    return pred_raw


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # =========================
    # Classification: Logistic Regression
    # =========================
    X_cls_train, y_cls, X_cls_test = build_features(
        train_df,
        test_df,
        target_col="Survived",
        include_fare_features=True,
        include_identity_features=True,
    )
    y_cls = y_cls.astype(int).values

    logistic_alphas = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    logistic_thresholds = [0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60]

    best_logistic, logistic_grid = tune_logistic_regression(
        X_cls_train,
        y_cls,
        alphas=logistic_alphas,
        thresholds=logistic_thresholds,
        n_splits=5,
        seed=42,
    )

    logistic_holdout = evaluate_logistic_holdout(
        X_cls_train,
        y_cls,
        alpha=best_logistic["alpha"],
        threshold=best_logistic["threshold"],
        seed=42,
    )

    logistic_pred, logistic_proba = train_final_logistic_and_predict(
        X_cls_train,
        y_cls,
        X_cls_test,
        alpha=best_logistic["alpha"],
        threshold=best_logistic["threshold"],
    )

    logistic_output = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": logistic_pred,
        "Survived_Probability": logistic_proba,
    })
    logistic_output.to_csv(OUTPUT_DIR / "logistic_test_predictions.csv", index=False)

    # =========================
    # Regression: Linear/Ridge Regression dự đoán Fare
    # =========================
    X_reg_train, y_reg, X_reg_test = build_features(
        train_df,
        test_df,
        target_col="Fare",
        include_fare_features=False,
        include_identity_features=False,
    )

    y_reg = y_reg.astype(float).values
    valid_fare_mask = ~np.isnan(y_reg)
    X_reg_train = X_reg_train.loc[valid_fare_mask].reset_index(drop=True)
    y_reg = y_reg[valid_fare_mask]

    linear_alphas = [0.0, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]

    best_linear, linear_grid = tune_linear_regression(
        X_reg_train,
        y_reg,
        alphas=linear_alphas,
        n_splits=5,
        seed=42,
        log_target=True,
    )

    linear_holdout = evaluate_linear_holdout(
        X_reg_train,
        y_reg,
        alpha=best_linear["alpha"],
        seed=42,
        log_target=True,
    )

    fare_pred = train_final_linear_and_predict(
        X_reg_train,
        y_reg,
        X_reg_test,
        alpha=best_linear["alpha"],
        log_target=True,
    )

    linear_output = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Predicted_Fare": fare_pred,
    })
    linear_output.to_csv(OUTPUT_DIR / "linear_test_fare_predictions.csv", index=False)

    # =========================
    # Báo cáo
    # =========================
    report = {
        "classification_logistic_regression": {
            "task": "Predict Survived",
            "model": "LogisticRegressionScratch with Newton/IRLS + L2 regularization",
            "best_alpha": best_logistic["alpha"],
            "best_threshold": best_logistic["threshold"],
            "cv_metrics": best_logistic["cv_metrics"],
            "holdout_metrics": logistic_holdout,
            "n_features": int(X_cls_train.shape[1]),
        },
        "regression_linear_regression": {
            "task": "Predict Fare",
            "model": "LinearRegressionScratch/Ridge closed-form solution",
            "target_transform": "log1p(Fare), inverse with expm1",
            "best_alpha": best_linear["alpha"],
            "cv_metrics": best_linear["cv_metrics"],
            "holdout_metrics": linear_holdout,
            "n_features": int(X_reg_train.shape[1]),
        },
        "notes": [
            "Không dùng sklearn cho model, scaler, split hoặc metrics.",
            "Feature engineering gồm Title, FamilySize, Deck, TicketPrefix, TicketGroupSize, FamilyID, Age/Fare bins và interaction categorical.",
            "Classification threshold được tuning thay vì mặc định 0.5 để tăng accuracy validation.",
        ],
    }

    with open(OUTPUT_DIR / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    pd.DataFrame(logistic_grid).to_csv(OUTPUT_DIR / "logistic_tuning_grid.csv", index=False)
    pd.DataFrame(linear_grid).to_csv(OUTPUT_DIR / "linear_tuning_grid.csv", index=False)

    print("DONE")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
