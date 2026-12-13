"""Central configuration file for refactoring prediction experiments.

Defines dataset file paths across class-, method-, and variable-level granularities,
cross-validation schemes, hyperparameter search strategies, and terminal formatting.
"""

# ---------------------------------------------------------------------------
# Hyperparameter Optimization Strategy
# Options:
#   "None"       -> Train classifiers using default library hyperparameters
#   "GridSearch" -> Exhaustive grid search over discrete candidate values
#   "Randomized" -> Random sampling from bounded distributions (n_iter=10)
#   "Bayesian"   -> Sequential model-based Bayesian optimization (n_iter=10)
# ---------------------------------------------------------------------------
SEARCH = "Bayesian"

# ---------------------------------------------------------------------------
# Cross-Validation Strategy
# Options: "10SCV", "10", "LOO", "5x2", "10x10"
# ---------------------------------------------------------------------------
CV = "10SCV"

# ---------------------------------------------------------------------------
# Dataset Paths Grouped by Refactoring Granularity
# ---------------------------------------------------------------------------

# Class-level refactoring datasets (7 operations)
CLASS_LEVEL_REFACTORINGS = [
    "Datasets/Extract Class_Clean.csv",
    "Datasets/Extract Interface_Clean.csv",
    "Datasets/Extract Subclass_Clean.csv",
    "Datasets/Extract Superclass_Clean.csv",
    "Datasets/Move and Rename Class_Clean.csv",
    "Datasets/Move Class_Clean.csv",
    "Datasets/Rename Class_Clean.csv",
]

# Optional subset of class-level refactoring datasets
CLASS_LEVEL_REFACTORINGS2 = [
    "Datasets/Extract Class_Clean.csv",
    "Datasets/Move Class_Clean.csv",
]

# Method-level refactoring datasets (3 operations)
METHOD_LEVEL_REFACTORINGS = [
    "Datasets/Extract and Move Method_Clean.csv",
    "Datasets/Pull Down Method_Clean.csv",
    "Datasets/Inline Method_Clean.csv",
]

# Variable-level refactoring datasets (4 operations)
VARIABLE_LEVEL_REFACTORINGS = [
    "Datasets/Extract Variable_Clean.csv",
    "Datasets/Inline Variable_Clean.csv",
    "Datasets/Parameterize Variable_Clean.csv",
    "Datasets/Replace Variable with Attribute_Clean.csv",
]


# ---------------------------------------------------------------------------
# Console Output ANSI Formatting Codes
# ---------------------------------------------------------------------------
class colors:
    """ANSI escape sequences for formatted terminal status banners."""

    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    RED = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
