"""Main execution pipeline for refactoring prediction hyperparameter experiments.

This script orchestrates the end-to-end empirical evaluation:
1. Initializes timestamped logging and output directories.
2. Loads and preprocesses each refactoring dataset (scaling & class balancing).
3. Performs an 80/20 stratified train/test split to prevent data leakage.
4. Initializes five supervised classifiers (RF, XGB, LR, ANN, SVM).
5. Executes baseline training or hyperparameter tuning and logs all metrics.
"""

from datetime import datetime
import logging
import os
import time
from typing import Dict, Tuple
import warnings

from keras.callbacks import EarlyStopping
from keras.layers import Dense
from keras.models import Sequential
import numpy as np
import pandas as pd
from scikeras.wrappers import KerasClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier

from CleanData import Dataset_Preprocess
from config import (
    CLASS_LEVEL_REFACTORINGS,
    CLASS_LEVEL_REFACTORINGS2,
    METHOD_LEVEL_REFACTORINGS,
    SEARCH,
    VARIABLE_LEVEL_REFACTORINGS,
    colors,
)
from model_evaluation import compare_models_within_dataset

# Suppress non-critical convergence and deprecation warnings during batch runs
warnings.filterwarnings("ignore")

# Experiment configuration: select target refactoring granularity and global seed
REFACTORING_LEVEL_NAME = "METHOD_LEVEL_REFACTORINGS"
DATASET_FILES = METHOD_LEVEL_REFACTORINGS
RANDOM_SEED = 42


def setup_logger(log_path: str) -> logging.Logger:
    """Configure an isolated file logger for experimental results.

    Args:
        log_path: Destination file path without the '.log' extension.

    Returns:
        Configured Python Logger instance writing UTF-8 formatted logs.
    """
    logger = logging.getLogger("refactoring_hpo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # Prevent duplicate log entries across repeated runs

    file_handler = logging.FileHandler(f"{log_path}.log", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def log_banner(message: str, logger: logging.Logger | None = None) -> None:
    """Print and optionally log a formatted section banner for console readability."""
    divider = "=" * 72
    print(f"{colors.BOLD}{colors.BLUE}{divider}\n\t\t{message}\n{divider}{colors.ENDC}")
    if logger:
        logger.info("%s | %s", divider, message)


def create_output_directories(level_name: str) -> str:
    """Create timestamped directories for experiment logs and results.

    Args:
        level_name: Name of the refactoring level (e.g., 'CLASS_LEVEL_REFACTORINGS').

    Returns:
        Path to the newly created timestamped output directory.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", level_name, timestamp)

    # Ensure preprocessing and result subdirectories exist
    subfolders = [
        "Datasets/Preprocess",
        os.path.join(output_dir, "IndivResults"),
        os.path.join(output_dir, "CompareResults"),
    ]
    for folder in subfolders:
        os.makedirs(folder, exist_ok=True)

    return output_dir


def extract_dataset_name(filepath: str, output_dir: str) -> str:
    """Strip directory prefixes and suffixes to obtain a clean dataset identifier."""
    clean_name = filepath
    tokens_to_strip = [
        "Datasets/",
        "Preprocess/",
        "IndivResults/",
        "CompareResults/",
        output_dir,
        "_IndxTune",
        "_Clean",
        "_results",
        "_",
        ".csv",
    ]
    for token in tokens_to_strip:
        clean_name = clean_name.replace(token, "")
    return clean_name


def split_train_test(
    dataset: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split preprocessed dataset into 80% train and 20% hold-out test partitions.

    Args:
        dataset: Preprocessed DataFrame where the last column is the binary label.
        test_size: Proportion of samples reserved for testing (default 0.20).
        random_state: Random seed for reproducible stratified splitting.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) with reset indices.
    """
    X = dataset.iloc[:, :-1]  # Software metric features
    y = dataset.iloc[:, -1]   # Binary refactoring target label

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_ann(
    input_dim: int, optimizer: str = "adam", neurons: int = 64, activation: str = "relu"
) -> Sequential:
    """Construct a two-hidden-layer funnel Artificial Neural Network.

    Args:
        input_dim: Number of input software metric features.
        optimizer: Gradient descent optimization algorithm ('adam', 'rmsprop', 'sgd').
        neurons: Number of units in the first hidden layer (second layer uses neurons // 2).
        activation: Hidden-layer activation function ('relu' or 'tanh').

    Returns:
        Compiled Keras Sequential binary classification model.
    """
    model = Sequential([
        Dense(neurons, input_shape=(input_dim,), activation=activation),
        Dense(neurons // 2, activation=activation),
        Dense(1, activation="sigmoid"),  # Binary probability output for refactoring prediction
    ])
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_classifiers(input_dim: int, random_state: int = RANDOM_SEED) -> Dict[str, object]:
    """Initialize the suite of five supervised learning classifiers.

    Args:
        input_dim: Feature dimensionality passed to the ANN input layer.
        random_state: Random seed for deterministic model initialization.

    Returns:
        Dictionary mapping classifier acronyms to unfitted estimator instances.
    """
    # Halt ANN training early if validation loss stops improving for 3 consecutive epochs
    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    return {
        "RF": RandomForestClassifier(random_state=random_state),
        "XGB": XGBClassifier(random_state=random_state, n_jobs=-1),
        "LR": LogisticRegression(max_iter=1000, random_state=random_state),
        "ANN": KerasClassifier(
            model=build_ann,
            input_dim=input_dim,
            loss="binary_crossentropy",
            callbacks=[early_stopping],
            verbose=0,
        ),
        "SVM": SVC(probability=True, cache_size=1000, max_iter=5000, random_state=random_state),
    }


def main() -> None:
    """Execute the end-to-end hyperparameter tuning and evaluation workflow."""
    start_time = time.time()

    # Set up timestamped output folder and experiment logger
    output_dir = create_output_directories(REFACTORING_LEVEL_NAME)
    log_path = os.path.join(output_dir, f"{REFACTORING_LEVEL_NAME}_{SEARCH}")
    logger = setup_logger(log_path)

    log_banner("EXPERIMENT START", logger)

    # Iterate through all refactoring datasets in the selected granularity level
    for filepath in DATASET_FILES:
        dataset_name = extract_dataset_name(filepath, output_dir)
        log_banner(f"Processing Dataset: {dataset_name}", logger)

        # Load, clean, scale, and balance the dataset
        dataset = Dataset_Preprocess(filepath, logger)

        # Create stratified 80/20 train-test split
        X_train, X_test, y_train, y_test = split_train_test(dataset)

        # Initialize all five classifiers for the current dataset's feature count
        classifiers = build_classifiers(input_dim=X_train.shape[1])

        # Train/tune and evaluate each classifier
        compare_models_within_dataset(
            classifiers=classifiers,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            dataset_name=dataset_name,
            refactoring_level=REFACTORING_LEVEL_NAME,
            logger=logger,
        )

    # Log total wall-clock runtime across all datasets
    elapsed_minutes = round((time.time() - start_time) / 60, 2)
    log_banner(f"EXPERIMENT COMPLETE | Total Time: {elapsed_minutes} min", logger)


if __name__ == "__main__":
    main()
