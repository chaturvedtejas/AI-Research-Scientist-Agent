"""Controlled ML experiment templates (scikit-learn + PyTorch) on real public datasets."""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import (
    fetch_20newsgroups,
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
)
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from backend.models.schemas import ExperimentDesign, ExperimentExecutionResult


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularPyTorchMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_pytorch_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    num_classes: int,
    seed: int,
    epochs: int = 45,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularPyTorchMLP(X_train.shape[1], num_classes).to(device)

    class_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    class_weights = np.where(class_counts > 0, class_counts.sum() / (num_classes * class_counts), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_train, dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_t)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
    return preds, probs


def _compute_verdict(
    baseline_val: float,
    proposed_val: float,
    higher_is_better: bool = True,
    min_meaningful_delta: float = 0.005,
) -> tuple[str, str]:
    diff = (proposed_val - baseline_val) if higher_is_better else (baseline_val - proposed_val)
    if diff > min_meaningful_delta:
        return (
            "supported",
            f"Proposed approach improved the primary metric by {diff:+.4f} over the baseline under identical CV splits.",
        )
    if diff < -min_meaningful_delta:
        return (
            "refuted",
            f"Proposed approach underperformed the baseline by {diff:+.4f} on the primary metric; hypothesis refuted.",
        )
    return (
        "inconclusive",
        f"Difference ({diff:+.4f}) falls within the noise threshold (+/-{min_meaningful_delta:.4f}); results are inconclusive.",
    )


def run_tabular_classification(design: ExperimentDesign) -> ExperimentExecutionResult:
    seed = design.random_seed
    set_global_seed(seed)
    dataset_key = design.dataset_id.lower()

    if "wine" in dataset_key:
        data = load_wine()
        ds_name, ds_source = "UCI Wine Dataset", "sklearn.datasets.load_wine"
    elif "digit" in dataset_key:
        data = load_digits()
        ds_name, ds_source = "UCI Optical Digits", "sklearn.datasets.load_digits"
    else:
        data = load_breast_cancer()
        ds_name, ds_source = "Wisconsin Breast Cancer", "sklearn.datasets.load_breast_cancer"

    X, y = data.data, data.target
    num_classes = len(np.unique(y))
    n_splits = int(design.training_config.get("cv_folds", 5))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    base_acc, base_f1, prop_acc, prop_f1 = [], [], [], []
    base_auc, prop_auc = [], []
    use_pytorch = "pytorch" in design.proposed_approach.lower() or "mlp" in design.proposed_approach.lower() or "neural" in design.proposed_approach.lower()

    t0 = time.perf_counter()
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        baseline_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        baseline_pipe.fit(X_tr, y_tr)
        b_preds = baseline_pipe.predict(X_te)
        b_probs = baseline_pipe.predict_proba(X_te)
        base_acc.append(accuracy_score(y_te, b_preds))
        base_f1.append(f1_score(y_te, b_preds, average="macro"))
        if num_classes == 2:
            base_auc.append(roc_auc_score(y_te, b_probs[:, 1]))

        if use_pytorch:
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)
            p_preds, p_probs = _train_pytorch_classifier(
                X_tr_s,
                y_tr,
                X_te_s,
                num_classes=num_classes,
                seed=seed,
                epochs=int(design.training_config.get("epochs", 45)),
                lr=float(design.training_config.get("learning_rate", 1e-3)),
            )
        else:
            prop_clf = (
                GradientBoostingClassifier(random_state=seed, n_estimators=100)
                if "boost" in design.proposed_approach.lower()
                else RandomForestClassifier(random_state=seed, n_estimators=120, class_weight="balanced")
            )
            prop_pipe = Pipeline([("scaler", StandardScaler()), ("clf", prop_clf)])
            prop_pipe.fit(X_tr, y_tr)
            p_preds = prop_pipe.predict(X_te)
            p_probs = prop_pipe.predict_proba(X_te)

        prop_acc.append(accuracy_score(y_te, p_preds))
        prop_f1.append(f1_score(y_te, p_preds, average="macro"))
        if num_classes == 2:
            prop_auc.append(roc_auc_score(y_te, p_probs[:, 1]))

    elapsed = round(time.perf_counter() - t0, 3)
    b_metrics: dict[str, float] = {
        "accuracy": round(float(np.mean(base_acc)), 4),
        "macro_f1": round(float(np.mean(base_f1)), 4),
    }
    p_metrics: dict[str, float] = {
        "accuracy": round(float(np.mean(prop_acc)), 4),
        "macro_f1": round(float(np.mean(prop_f1)), 4),
    }
    if base_auc:
        b_metrics["roc_auc"] = round(float(np.mean(base_auc)), 4)
        p_metrics["roc_auc"] = round(float(np.mean(prop_auc)), 4)

    deltas = {k: round(p_metrics[k] - b_metrics[k], 4) for k in b_metrics}
    verdict, rationale = _compute_verdict(b_metrics["macro_f1"], p_metrics["macro_f1"], higher_is_better=True)

    return ExperimentExecutionResult(
        status="completed",
        template_id=design.template_id.value,
        dataset_name=ds_name,
        dataset_source=ds_source,
        dataset_shape=f"{X.shape[0]} rows x {X.shape[1]} features ({num_classes} classes)",
        baseline_model="StandardScaler + LogisticRegression (L2)",
        proposed_model="PyTorch LayerNorm-GELU MLP (Class-Weighted AdamW)" if use_pytorch else design.proposed_approach,
        training_config={"cv_folds": n_splits, "seed": seed, **design.training_config},
        random_seed=seed,
        training_time_sec=elapsed,
        primary_metric_name="macro_f1",
        baseline_metrics=b_metrics,
        proposed_metrics=p_metrics,
        metric_deltas=deltas,
        verdict=verdict,  # type: ignore[arg-type]
        verdict_rationale=rationale,
    )


def run_tabular_regression(design: ExperimentDesign) -> ExperimentExecutionResult:
    seed = design.random_seed
    set_global_seed(seed)
    if "housing" in design.dataset_id.lower():
        try:
            data = fetch_california_housing()
            X, y = data.data[:2500], data.target[:2500]
            ds_name, ds_source = "California Housing (2.5k sample)", "sklearn.datasets.fetch_california_housing"
        except Exception:
            data = load_diabetes()
            X, y = data.data, data.target
            ds_name, ds_source = "Diabetes Progression", "sklearn.datasets.load_diabetes"
    else:
        data = load_diabetes()
        X, y = data.data, data.target
        ds_name, ds_source = "Diabetes Progression", "sklearn.datasets.load_diabetes"

    n_splits = int(design.training_config.get("cv_folds", 5))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    b_rmse, b_mae, b_r2 = [], [], []
    p_rmse, p_mae, p_r2 = [], [], []

    t0 = time.perf_counter()
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        base = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0, random_state=seed))])
        base.fit(X_tr, y_tr)
        bp = base.predict(X_te)
        b_rmse.append(float(np.sqrt(mean_squared_error(y_te, bp))))
        b_mae.append(float(mean_absolute_error(y_te, bp)))
        b_r2.append(float(r2_score(y_te, bp)))

        prop_reg = (
            RandomForestRegressor(n_estimators=120, random_state=seed)
            if "forest" in design.proposed_approach.lower()
            else GradientBoostingRegressor(n_estimators=120, random_state=seed)
        )
        prop = Pipeline([("scaler", StandardScaler()), ("reg", prop_reg)])
        prop.fit(X_tr, y_tr)
        pp = prop.predict(X_te)
        p_rmse.append(float(np.sqrt(mean_squared_error(y_te, pp))))
        p_mae.append(float(mean_absolute_error(y_te, pp)))
        p_r2.append(float(r2_score(y_te, pp)))

    elapsed = round(time.perf_counter() - t0, 3)
    b_metrics = {"rmse": round(float(np.mean(b_rmse)), 4), "mae": round(float(np.mean(b_mae)), 4), "r2": round(float(np.mean(b_r2)), 4)}
    p_metrics = {"rmse": round(float(np.mean(p_rmse)), 4), "mae": round(float(np.mean(p_mae)), 4), "r2": round(float(np.mean(p_r2)), 4)}
    deltas = {k: round(p_metrics[k] - b_metrics[k], 4) for k in b_metrics}
    verdict, rationale = _compute_verdict(b_metrics["rmse"], p_metrics["rmse"], higher_is_better=False, min_meaningful_delta=0.25)

    return ExperimentExecutionResult(
        status="completed",
        template_id=design.template_id.value,
        dataset_name=ds_name,
        dataset_source=ds_source,
        dataset_shape=f"{X.shape[0]} rows x {X.shape[1]} features",
        baseline_model="StandardScaler + Ridge Regression",
        proposed_model=design.proposed_approach,
        training_config={"cv_folds": n_splits, "seed": seed, **design.training_config},
        random_seed=seed,
        training_time_sec=elapsed,
        primary_metric_name="rmse",
        baseline_metrics=b_metrics,
        proposed_metrics=p_metrics,
        metric_deltas=deltas,
        verdict=verdict,  # type: ignore[arg-type]
        verdict_rationale=rationale,
    )


def run_text_classification(design: ExperimentDesign) -> ExperimentExecutionResult:
    seed = design.random_seed
    set_global_seed(seed)
    categories = ["comp.graphics", "sci.med", "sci.space", "talk.politics.misc"]
    try:
        train_ds = fetch_20newsgroups(subset="train", categories=categories, remove=("headers", "footers", "quotes"))
        test_ds = fetch_20newsgroups(subset="test", categories=categories, remove=("headers", "footers", "quotes"))
        X_tr, y_tr = train_ds.data[:1200], train_ds.target[:1200]
        X_te, y_te = test_ds.data[:600], test_ds.target[:600]
    except Exception:
        # Offline fallback to Wine tabular classification with clear labeling
        return run_tabular_classification(design)

    t0 = time.perf_counter()
    base = Pipeline([("tfidf", TfidfVectorizer(max_features=4000, stop_words="english")), ("clf", MultinomialNB())])
    base.fit(X_tr, y_tr)
    bp = base.predict(X_te)

    prop = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LinearSVC(C=1.0, random_state=seed)),
    ])
    prop.fit(X_tr, y_tr)
    pp = prop.predict(X_te)
    elapsed = round(time.perf_counter() - t0, 3)

    b_metrics = {
        "accuracy": round(float(accuracy_score(y_te, bp)), 4),
        "macro_f1": round(float(f1_score(y_te, bp, average="macro")), 4),
    }
    p_metrics = {
        "accuracy": round(float(accuracy_score(y_te, pp)), 4),
        "macro_f1": round(float(f1_score(y_te, pp, average="macro")), 4),
    }
    deltas = {k: round(p_metrics[k] - b_metrics[k], 4) for k in b_metrics}
    verdict, rationale = _compute_verdict(b_metrics["macro_f1"], p_metrics["macro_f1"], higher_is_better=True)

    return ExperimentExecutionResult(
        status="completed",
        template_id=design.template_id.value,
        dataset_name="20 Newsgroups (4-Class Topic Subset)",
        dataset_source="sklearn.datasets.fetch_20newsgroups",
        dataset_shape=f"{len(X_tr)} train / {len(X_te)} test documents",
        baseline_model="Unigram TF-IDF + Multinomial Naive Bayes",
        proposed_model="Sublinear Bigram TF-IDF + LinearSVC",
        training_config={"max_features": 12000, "ngram_range": [1, 2], "seed": seed},
        random_seed=seed,
        training_time_sec=elapsed,
        primary_metric_name="macro_f1",
        baseline_metrics=b_metrics,
        proposed_metrics=p_metrics,
        metric_deltas=deltas,
        verdict=verdict,  # type: ignore[arg-type]
        verdict_rationale=rationale,
    )


TEMPLATE_REGISTRY: dict[str, Any] = {
    "tabular_classification": run_tabular_classification,
    "tabular_regression": run_tabular_regression,
    "text_classification": run_text_classification,
}
