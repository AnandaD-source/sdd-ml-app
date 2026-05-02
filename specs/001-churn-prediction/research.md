# Research: Churn Prediction Model

**Date**: 2026-04-30  
**Scope**: Best practices, design patterns, and technology validation for churn prediction pipeline  
**Audience**: Design decisions supporting implementation plan

---

## R1: Data Validation Pipeline Design

### Decision
Implement data validation as a reusable pipeline stage using Pandas Schema or custom validators that execute BEFORE train-test split, enforcing the project constitution's non-negotiable validation requirement.

### Rationale
- **Constitution Compliance**: Project constitution requires validation before training begins (no exceptions)
- **Best Practice**: Data validation as first pipeline step prevents training on corrupted data
- **Early Feedback**: Validation failures are caught immediately before expensive operations (training, serialization)
- **Auditability**: All validation steps are logged for reproducibility and debugging

### Alternatives Considered
- **Late Validation** (validate after training): Rejected — violates constitution mandate; allows bad models to be trained
- **Manual Validation** (user responsibility): Rejected — violates automation requirement and creates human error risk
- **No Validation**: Rejected — violates constitutional requirement FR-010

### Implementation Approach
1. Load CSV → Schema validation (columns exist, types match)
2. Null checks → Remove rows with nulls in critical columns; log removed count
3. Range validation → Verify numeric columns are non-negative (if domain appropriate)
4. Output cleaned data → Dataset ready for train-test split

---

## R2: Train-Test Split Strategy

### Decision
Use Scikit-learn's `train_test_split()` with `random_state` parameter (e.g., `random_state=42`) to achieve exact 80/20 split with reproducibility.

### Rationale
- **Framework Mandate**: Scikit-learn is constitutionally mandated
- **Reproducibility**: Fixed random_state ensures same split across runs (aids debugging)
- **No Data Leakage**: `train_test_split()` ensures no record appears in both sets
- **Standard Practice**: 80/20 split is industry standard for ML model evaluation

### Alternatives Considered
- **Manual split** (custom indexing): Rejected — error-prone, non-standard approach
- **Stratified split** (maintain class distribution): May add in v2 if imbalance is detected; v1 uses basic split per spec assumptions
- **Time-based split** (temporal data): Out of scope; spec does not indicate temporal dimension

### Implementation Detail
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

## R3: Scikit-learn Model Selection

### Decision
Use **Logistic Regression** as v1 model; support easy swapping to Decision Tree/Random Forest in future versions.

### Rationale
- **Constitution Mandate**: Scikit-learn is required
- **Simplicity & Interpretability**: Logistic Regression provides clear feature coefficients for business stakeholders
- **Performance**: Suitable for binary classification on tabular data
- **Specification Alignment**: Spec assumes "simple, interpretable Scikit-learn model" (Assumptions)
- **Training Speed**: Fast training (< 10 sec target per spec)

### Alternatives Considered
- **Random Forest**: Powerful but requires tuning; saves for v2 if accuracy demands improve
- **SVM**: Good for tabular data but slower training; saves for v2
- **Neural Networks**: Out of scope; spec explicitly mentions Scikit-learn library models

### Implementation Detail
```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)
```

---

## R4: Model Serialization (.joblib)

### Decision
Use Scikit-learn's native `joblib.dump()` for serialization; joblib is automatically installed with Scikit-learn.

### Rationale
- **Framework Native**: .joblib is Scikit-learn's recommended serialization format (official docs)
- **No External Deps**: Joblib is part of Scikit-learn ecosystem
- **Specification Match**: Spec explicitly requests .joblib format output
- **Compatibility**: Serialized models load correctly with `joblib.load()` in future inference pipelines

### Alternatives Considered
- **Pickle**: Works but less safe; joblib preferred for ML models
- **ONNX**: Adds complexity; saves for v2 if model interoperability needed
- **Cloud storage** (S3, GCS): Out of scope; v1 saves to local files

### Implementation Detail
```python
from joblib import dump, load
dump(model, 'churn_model.joblib')
loaded_model = load('churn_model.joblib')
```

---

## R5: Classification Metrics & Reporting

### Decision
Generate classification report using Scikit-learn's `classification_report()` to compute precision, recall, F1-score, and support for both classes, with output formats supporting both human-readable (console) and structured (JSON).

### Rationale
- **Framework Native**: Scikit-learn provides built-in classification metrics
- **Standard Metrics**: Precision/Recall/F1 are industry-standard evaluation metrics for binary classification
- **Per-Class Analysis**: Supports understanding model behavior per churn/no-churn class
- **Spec Compliance**: FR-008 explicitly requires "precision, recall, F1-score metrics"

### Alternatives Considered
- **Confusion Matrix Only**: Rejected — less interpretable than derived metrics
- **Custom metrics** (e.g., AUC-ROC): Adds scope; saves for v2 if threshold tuning needed
- **No evaluation**: Rejected — violates spec requirement FR-008

### Implementation Detail
```python
from sklearn.metrics import classification_report
report = classification_report(y_test, y_pred, output_dict=True)
# Console: print(report)
# JSON: import json; json.dump(report, file)
```

---

## R6: Data Pipeline Architecture

### Decision
Build a single-module pipeline with functions for load → validate → clean → split → train → serialize → report, enabling testability at each stage.

### Rationale
- **Simplicity**: Single module suits v1 scope (no complex orchestration)
- **Testability**: Each function is independently testable per spec requirement (US per-stage acceptance criteria)
- **Constitutional Alignment**: Validation gate as explicit function before training
- **Maintainability**: Clear function separation aids future feature additions (e.g., hyperparameter tuning)

### Proposed Structure
```
src/
├── churn_model/
│   ├── __init__.py
│   ├── data.py              # load_csv, validate_schema, clean_data
│   ├── model.py             # train_model, predict
│   ├── serialization.py     # save_model, load_model
│   ├── evaluation.py        # generate_report, compute_metrics
│   └── pipeline.py          # Main orchestration
└── tests/
    ├── test_data.py
    ├── test_model.py
    ├── test_serialization.py
    └── test_evaluation.py
```

---

## R7: Error Handling & Logging Strategy

### Decision
Use Python's standard `logging` module with clear, actionable error messages at each pipeline stage; validation failures log BEFORE aborting (not silently).

### Rationale
- **Auditability**: Logs enable debugging data/model issues post-training
- **Transparency**: Clear error messages help users identify input/config problems
- **Constitution Alignment**: Constitution requires "log validation failures" as part of data quality gates
- **Spec Compliance**: SC-008 requires "clear, actionable error messages"

### Examples
```python
logger.info(f"Loaded {len(df)} rows from {csv_file}")
logger.warning(f"Removed {rows_removed} rows with null values")
logger.error(f"CSV missing required columns: {missing_cols}")
```

---

## R8: Testing Strategy

### Decision
Implement unit tests for each pipeline stage (load, validate, clean, train, serialize, report) with fixtures providing sample CSV data and expected outputs.

### Rationale
- **Specification Alignment**: Each user story has "Independent Test" acceptance criteria
- **Constitution Compliance**: Development workflow requires "unit tests required for all models and data transforms"
- **Quick Feedback**: Unit tests enable fast validation before integration tests
- **Maintainability**: Tests document expected behavior; aid future changes

### Test Layers
1. **Unit Tests**: Individual functions (e.g., `test_load_csv_valid`, `test_clean_nulls`, `test_split_ratio`)
2. **Integration Tests**: Full pipeline end-to-end (e.g., `test_pipeline_csv_to_model`)
3. **Edge Cases**: Boundary conditions (empty CSV, all-null column, insufficient rows)

---

## Resolved Unknowns

| Question | Answer | Source |
|----------|--------|--------|
| Which model should we train? | Logistic Regression (v1); swappable design for future | R3 Decision |
| How to validate data? | Pandas-based pipeline with per-stage validation gates | R1 Decision |
| How to serialize model? | Scikit-learn `joblib.dump()` | R4 Decision |
| What metrics to report? | Precision, Recall, F1-score per class (Scikit-learn `classification_report()`) | R5 Decision |
| How to ensure 80/20 split? | Scikit-learn `train_test_split()` with `random_state=42` | R2 Decision |
| How to structure code? | Single module with testable functions per stage | R6 Decision |
| How to handle errors? | Python logging with actionable messages | R7 Decision |
| How to test? | Unit tests + integration tests per pipeline stage | R8 Decision |

---

**Status**: ✅ All research questions resolved. Phase 0 complete. Ready for Phase 1 design (data-model.md, contracts/, quickstart.md).
