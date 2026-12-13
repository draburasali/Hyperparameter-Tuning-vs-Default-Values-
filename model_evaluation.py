"""Hyperparameter tuning and cross-validated model evaluation routines.

This module implements:
1. Automated hyperparameter optimization via Grid Search, Randomized Search,
   and Bayesian Optimization using 3-fold stratified cross-validation.
2. Out-of-sample model evaluation using 5-fold stratified cross-validation across
   standard classification metrics (Accuracy, Precision, Recall, F1).
"""

import logging
import time
from typing import Any, Dict

import numpy as np
from sklearn.metrics import confusion_matrix, make_scorer, matthews_corrcoef
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    LeaveOneOut,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from skopt import BayesSearchCV

from config import CV, SEARCH, colors
from search_spaces import get_bayesian_space, get_grid_space, get_random_space


def get_cv_splitter(cv_strategy: str = CV):
    """Return a cross-validation splitter based on the configured strategy.

    Args:
        cv_strategy: Cross-validation scheme identifier ('10SCV', '10', 'LOO', '5x2', '10x10').

    Returns:
        A scikit-learn cross-validation splitter instance.
    """
    splitters = {
        "10SCV": StratifiedKFold(n_splits=10, shuffle=True, random_state=42),
        "10": KFold(n_splits=5, shuffle=True, random_state=42),
        "LOO": LeaveOneOut(),
        "5x2": RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=42),
        "10x10": RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=42),
    }
    # Default to 5-fold stratified CV if an unrecognized key is provided
    return splitters.get(cv_strategy, StratifiedKFold(n_splits=5, shuffle=True, random_state=42))


def tune_hyperparameters(
    clf: Any,
    clf_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    logger: logging.Logger,
    n_iter: int = 10,
    random_state: int = 42,
) -> Any:
    """Optimize classifier hyperparameters using the configured search strategy.

    Uses 3-fold stratified cross-validation on the training partition to balance
    computational efficiency with reliable hyperparameter selection.

    Args:
        clf: Unfitted scikit-learn or SciKeras estimator instance.
        clf_name: Short identifier for the classifier ('RF', 'SVM', 'XGB', 'LR', 'ANN').
        X_train: Training feature matrix.
        y_train: Training binary target vector.
        logger: Configured file logger for recording best parameters and runtime.
        n_iter: Number of parameter settings sampled for Randomized and Bayesian search.
        random_state: Random seed for reproducible fold splits and sampling.

    Returns:
        The best estimator fitted on the full training set with optimal hyperparameters.
    """
    # Use 3-fold stratified CV during hyperparameter search to prevent data leakage
    tuning_folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    # Restrict multi-process parallelism for ANN and XGB to avoid thread contention
    job_count = 1 if clf_name in ("ANN", "XGB") else -1
    start_time = time.time()

    banner = f"Hyperparameter Tuning ({SEARCH}) for Classifier ({clf_name})"
    print(f"{colors.BOLD}{colors.RED}====================== {banner} ======================{colors.ENDC}")
    logger.info(banner)

    # Instantiate the selected hyperparameter optimization strategy
    if SEARCH == "Randomized":
        search_cv = RandomizedSearchCV(
            estimator=clf,
            param_distributions=get_random_space(clf_name),
            n_iter=n_iter,
            cv=tuning_folds,
            scoring="accuracy",
            random_state=random_state,
            n_jobs=job_count,
            verbose=1,
        )
    elif SEARCH == "GridSearch":
        search_cv = GridSearchCV(
            estimator=clf,
            param_grid=get_grid_space(clf_name),
            cv=tuning_folds,
            scoring="accuracy",
            n_jobs=job_count,
            verbose=1,
        )
    elif SEARCH == "Bayesian":
        search_cv = BayesSearchCV(
            estimator=clf,
            search_spaces=get_bayesian_space(clf_name),
            n_iter=n_iter,
            cv=tuning_folds,
            scoring="accuracy",
            random_state=random_state,
            n_jobs=1,
            verbose=1,
        )
    else:
        raise ValueError(f"Unsupported SEARCH strategy: {SEARCH}")

    # Execute hyperparameter search on training data only
    search_cv.fit(X_train, y_train)
    tune_time = time.time() - start_time

    # Log optimal configuration and search execution duration
    logger.info("Best parameters for %s: %s", clf_name, search_cv.best_params_)
    logger.info("HyperTuning time for %s (%s): %.3f seconds", clf_name, SEARCH, tune_time)

    return search_cv.best_estimator_


def evaluate_model(
    model: Any,
    algorithm_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    refactoring_level: str,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Evaluate a trained classifier using 5-fold stratified cross-validation.

    Args:
        model: Trained classifier (either default baseline or tuned best estimator).
        algorithm_name: Short identifier for the classifier.
        X_test: Held-out test feature matrix.
        y_test: Held-out test binary target vector.
        dataset_name: Clean name of the refactoring dataset (e.g., 'EC', 'PDM').
        refactoring_level: Granularity category ('CLASS', 'METHOD', or 'VARIABLE').
        logger: Configured file logger for recording mean and per-fold metrics.

    Returns:
        Dictionary containing mean evaluation scores across the 5 test folds.
    """
    # Use 5-fold stratified CV on the held-out test set for final performance assessment
    eval_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Define comprehensive classification evaluation metrics
    scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1",
        "F1-micro": "f1_micro",
        "F1-weight": "f1_weighted",
        "Brier": "neg_brier_score",
        "AUC": "roc_auc",
        "MCC": make_scorer(matthews_corrcoef),
        "Confusion": make_scorer(
            confusion_matrix,
            greater_is_better=False,
            algorithm_name=algorithm_name,
            fname=dataset_name,
            type=refactoring_level,
        ),
    }

    # Run cross-validated evaluation on the test partition
    scores = cross_validate(model, X_test, y_test, cv=eval_folds, scoring=scoring, n_jobs=-1)

    # Extract per-fold score arrays
    acc = scores["test_Accuracy"]
    pre = scores["test_Precision"]
    rec = scores["test_Recall"]
    f1s = scores["test_F1-score"]
    f1m = scores["test_F1-micro"]
    f1w = scores["test_F1-weight"]
    bre = np.abs(scores["test_Brier"])  # Convert negative Brier loss to positive probability error
    auc = scores["test_AUC"]
    mcc = scores["test_MCC"]

    # Aggregate mean performance metrics (percentages rounded to 2 decimal places)
    summary = {
        "Classifier": algorithm_name,
        "Accuracy": np.round(acc.mean() * 100, 2),
        "Precision": np.round(pre.mean() * 100, 2),
        "Recall": np.round(rec.mean() * 100, 2),
        "F1-score": np.round(f1s.mean() * 100, 2),
        "F1-micro": np.round(f1m.mean() * 100, 2),
        "F1-weight": np.round(f1w.mean() * 100, 2),
        "Brier": np.round(bre.mean(), 4),
        "AUC": np.round(auc.mean(), 4),
        "MCC": np.round(mcc.mean(), 4),
        "Level": refactoring_level,
        "Dataset": dataset_name,
    }

    # Log aggregated summary metrics
    logger.info("--------------------- %s__results ---------------------", dataset_name)
    logger.info(summary)
    logger.info("--------------------- %s__details ---------------------", dataset_name)

    # Log individual fold results for statistical dispersion analysis
    for fold_idx in range(len(acc)):
        fold_metrics = {
            "Fold": fold_idx + 1,
            "Classifier": algorithm_name,
            "Accuracy": np.round(acc[fold_idx] * 100, 2),
            "Precision": np.round(pre[fold_idx] * 100, 2),
            "Recall": np.round(rec[fold_idx] * 100, 2),
            "F1-score": np.round(f1s[fold_idx] * 100, 2),
            "F1-micro": np.round(f1m[fold_idx] * 100, 2),
            "F1-weight": np.round(f1w[fold_idx] * 100, 2),
            "Brier": np.round(bre[fold_idx], 4),
            "AUC": np.round(auc[fold_idx], 4),
            "MCC": np.round(mcc[fold_idx], 4),
            "Level": refactoring_level,
            "Dataset": dataset_name,
        }
        logger.info(fold_metrics)

    logger.info("--------------------- %s Done! ---------------------", dataset_name)
    return summary


def compare_models_within_dataset(
    classifiers: Dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    refactoring_level: str,
    logger: logging.Logger,
) -> None:
    """Train, optionally tune, and evaluate all classifiers on a single dataset.

    Args:
        classifiers: Dictionary mapping model names to unfitted estimator objects.
        X_train: Training feature matrix.
        X_test: Held-out test feature matrix.
        y_train: Training target labels.
        y_test: Held-out test target labels.
        dataset_name: Clean identifier of the refactoring dataset.
        refactoring_level: Refactoring granularity level name.
        logger: Active logger instance.
    """
    for name, clf in classifiers.items():
        start_time = time.time()

        # Train using default hyperparameters ('None') or execute hyperparameter search
        if SEARCH == "None":
            fitted_model = clf.fit(X_train, y_train)
        else:
            fitted_model = tune_hyperparameters(clf, name, X_train, y_train, logger)

        # Evaluate fitted model on the isolated test partition
        evaluate_model(
            model=fitted_model,
            algorithm_name=name,
            X_test=X_test,
            y_test=y_test,
            dataset_name=dataset_name,
            refactoring_level=refactoring_level,
            logger=logger,
        )

        # Record end-to-end execution time (tuning + 5-fold evaluation)
        elapsed = time.time() - start_time
        logger.info("Total training and evaluation time for %s: %.3f seconds", name, elapsed)
