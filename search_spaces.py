"""Hyperparameter search space definitions for Grid, Random, and Bayesian search.

This module centralizes all bounded hyperparameter domains across the five evaluated
supervised learning classifiers (RF, SVM, XGB, LR, ANN) to ensure reproducibility
and clean separation between experimental configuration and execution logic.
"""

from scipy.stats import loguniform
from skopt.space import Integer, Real


def get_bayesian_space(clf_name: str) -> dict:
    """Return continuous and integer search spaces for BayesSearchCV.

    Args:
        clf_name: Short identifier for the classifier ('RF', 'SVM', 'XGB', 'LR', 'ANN').

    Returns:
        Dictionary mapping hyperparameter names to skopt search space objects.
    """
    spaces = {
        # Random Forest: tree complexity, feature subsampling, and split criterion
        "RF": {
            "criterion": ["gini", "entropy"],
            "max_features": ["sqrt", "log2", None],
            "n_estimators": Integer(100, 500),
            "max_depth": Integer(3, 20),
        },
        # Support Vector Machine: log-uniform margin penalty (C) and RBF kernel scale (gamma)
        "SVM": {
            "C": Real(0.01, 10.0, prior="log-uniform"),
            "gamma": Real(0.01, 10.0, prior="log-uniform"),
            "kernel": ["rbf", "linear"],
        },
        # XGBoost: boosting iterations, shrinkage rate, tree depth, and row/column subsampling
        "XGB": {
            "n_estimators": Integer(100, 300),
            "learning_rate": Real(0.01, 0.1, prior="log-uniform"),
            "max_depth": Integer(3, 7),
            "min_child_weight": Integer(1, 5),
            "subsample": Real(0.7, 1.0, prior="uniform"),
            "colsample_bytree": Real(0.7, 1.0, prior="uniform"),
        },
        # Logistic Regression: L1/L2 sparsity penalty and inverse regularization strength
        "LR": {
            "penalty": ["l1", "l2"],
            "C": Real(1e-4, 1e2, prior="log-uniform"),
            "solver": ("liblinear",),
        },
        # Artificial Neural Network: SciKeras-routed architecture and training hyperparameters
        "ANN": {
            "model__optimizer": ["adam", "rmsprop", "sgd"],
            "model__activation": ["relu", "tanh"],
            "batch_size": [16, 32, 64],
            "model__neurons": Integer(10, 100),
            "epochs": Integer(20, 50),
        },
    }
    return spaces.get(clf_name, {})


def get_grid_space(clf_name: str) -> dict:
    """Return discrete parameter grids for exhaustive GridSearchCV.

    Args:
        clf_name: Short identifier for the classifier ('RF', 'SVM', 'XGB', 'LR', 'ANN').

    Returns:
        Dictionary mapping hyperparameter names to discrete candidate tuples.
    """
    spaces = {
        # Random Forest discrete grid
        "RF": {
            "n_estimators": (100, 200),
            "max_depth": (15, 30, None),
            "criterion": ("gini", "entropy"),
        },
        # Support Vector Machine discrete grid
        "SVM": {
            "C": (1.0, 10.0),
            "gamma": ("scale", 0.01, 0.1, 1.0),
            "kernel": ("rbf", "linear"),
        },
        # XGBoost discrete grid
        "XGB": {
            "n_estimators": (100, 500),
            "learning_rate": (0.01, 0.1, 0.2),
            "max_depth": (3, 9),
            "subsample": (0.7, 1.0),
            "colsample_bytree": (0.6, 1.0),
        },
        # Logistic Regression discrete grid
        "LR": {
            "C": (0.1, 1.0, 10.0),
            "penalty": ("l1", "l2"),
            "solver": ("liblinear",),
        },
        # Artificial Neural Network discrete grid
        "ANN": {
            "model__neurons": (32, 128),
            "model__optimizer": ("adam", "rmsprop"),
            "model__activation": ("relu", "tanh"),
            "batch_size": (32, 128),
            "epochs": (30, 50),
        },
    }
    return spaces.get(clf_name, {})


def get_random_space(clf_name: str) -> dict:
    """Return parameter distributions and discrete choices for RandomizedSearchCV.

    Args:
        clf_name: Short identifier for the classifier ('RF', 'SVM', 'XGB', 'LR', 'ANN').

    Returns:
        Dictionary mapping hyperparameter names to scipy distributions or candidate tuples.
    """
    spaces = {
        # Random Forest random search space
        "RF": {
            "n_estimators": (100, 200, 400, 600),
            "max_depth": (10, 20, 30, None),
            "min_samples_split": (2, 5, 10),
            "criterion": ("gini", "entropy"),
        },
        # Support Vector Machine continuous log-uniform distributions for C and gamma
        "SVM": {
            "C": loguniform(0.01, 10),
            "gamma": loguniform(0.01, 10),
            "kernel": ("rbf", "linear"),
        },
        # XGBoost random search space
        "XGB": {
            "n_estimators": (100, 200, 300, 500),
            "learning_rate": (0.01, 0.05, 0.1, 0.2),
            "max_depth": (3, 5, 7, 9),
            "subsample": (0.7, 0.8, 1.0),
            "colsample_bytree": (0.6, 0.8, 1.0),
        },
        # Logistic Regression log-uniform regularization strength
        "LR": {
            "C": loguniform(0.01, 10),
            "penalty": ("l1", "l2"),
            "solver": ("liblinear",),
        },
        # Artificial Neural Network random search space
        "ANN": {
            "model__neurons": (32, 64, 128),
            "model__optimizer": ("adam", "rmsprop", "sgd"),
            "model__activation": ("relu", "tanh"),
            "batch_size": (32, 64, 128),
            "epochs": (30, 50),
        },
    }
    return spaces.get(clf_name, {})
