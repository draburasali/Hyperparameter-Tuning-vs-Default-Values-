# Hyperparameter Optimization for Software Refactoring Prediction
Replication package for the empirical evaluation of hyperparameter optimization strategies (**Default Baseline**, **Grid Search**, **Randomized Search**, and **Bayesian Optimization**) across five supervised learning classifiers (**Random Forest**, **XGBoost**, **SVM**, **Logistic Regression**, and **Artificial Neural Networks**) on class-, method-, and variable-level code refactoring datasets.

## 📁 Repository Structure and Content
## Code

```text
├── config.py                # Experiment settings, dataset paths, and search mode
├── search_spaces.py         # Hyperparameter grids, distributions, and Bayesian spaces
├── model_evaluation.py      # Tuning execution, stratified CV, and metric logging
├── run_experiment.py        # Main entry point for end-to-end execution
├── requirements.txt         # Python dependencies
└── README.md                # Replication instructions
```

## Setup & Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure experiment settings** in `config.py` (set `SEARCH` to `'None'`, `'GridSearch'`, `'Randomized'`, or `'Bayesian'`, and select the target dataset list).

3. **Run the pipeline:**
   ```bash
   python run_experiment.py
   ```

4. **Outputs:** Timestamped execution logs and per-fold evaluation metrics (`Accuracy`, `Precision`, `Recall`, and `F1`) are automatically saved under `results/<REFACTORING_LEVEL>/<TIMESTAMP>/`.


# 2. Detailed Results

| File | Description |
|------|-------------|
| `CLASS_LEVEL_REFACTORINGS_Bayesian.log` | Evaluation metrics (e.g., accuracy, F1) at the class level after applying Bayesian Optimization. |
| `CLASS_LEVEL_REFACTORINGS_GridSearch.log` | Evaluation metrics (e.g., accuracy, F1) at the class level after applying Grid Search. |
| `CLASS_LEVEL_REFACTORINGS_None.log` | Evaluation metrics (e.g., accuracy, F1) at the class level applying default setting values. |
| `CLASS_LEVEL_REFACTORINGS_Randomized.log` | Evaluation metrics (e.g., accuracy, F1) at the class level after applying Randomized Search. |
| `METHOD_LEVEL_REFACTORINGS_Bayesian.log` | Evaluation metrics (e.g., accuracy, F1) at the method level after applying Bayesian Optimization. |
| `METHOD_LEVEL_REFACTORINGS_GridSearch.log` | Evaluation metrics (e.g., accuracy, F1) at the method level after applying Grid Search.|
| `METHOD_LEVEL_REFACTORINGS_None.log` | Evaluation metrics (e.g., accuracy, F1) at the method level applying default setting values. |
| `METHOD_LEVEL_REFACTORINGS_Randomized.log` | Evaluation metrics (e.g., accuracy, F1) at the method level after applying Randomized Search.|
| `VARIABLE_LEVEL_REFACTORINGS_Bayesian.log` | Evaluation metrics (e.g., accuracy, F1) at the variable level after applying Bayesian Optimization. |
| `VARIABLE_LEVEL_REFACTORINGS_GridSearch.log` | Evaluation metrics (e.g., accuracy, F1) at the variable level after applying Grid Search. |
| `VARIABLE_LEVEL_REFACTORINGS_None.log` |  Evaluation metrics (e.g., accuracy, F1) at the variable level applying default setting values. |
| `VARIABLE_LEVEL_REFACTORINGS_Randomized.log` | Evaluation metrics (e.g., accuracy, F1) at the variable level after applying Randomized Search.|
