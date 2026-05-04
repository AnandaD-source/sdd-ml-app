# Data Model: Churn Prediction

**Date**: 2026-04-30  
**Scope**: Entity definitions, relationships, and validation rules for churn prediction pipeline  
**Output**: Entities from spec.md with design decisions from research.md

---

## Entities

### 1. CustomerDataset

**Purpose**: Raw input CSV file containing customer records  
**Source**: User-provided CSV file with standard schema  
**Schema**:
- `Tenure` (int, required): Customer tenure in months; non-negative
- `MonthlyCharges` (float, required): Monthly service charges; non-negative
- `TotalCharges` (float, required): Total cumulative charges; non-negative
- `Churn` (boolean/int, required): Target variable; 0=no churn, 1=churn

**Validation Rules**:
- All four columns MUST be present; missing columns raise SchemaError
- Data types: Tenure=int, MonthlyCharges=float, TotalCharges=float, Churn=binary
- Range: Tenure ≥ 0, MonthlyCharges ≥ 0, TotalCharges ≥ 0
- No null values allowed; rows with nulls are dropped during cleaning

**Acceptance Scenarios** (from Spec US1):
1. Valid CSV with all columns → Dataset accepted
2. CSV missing required columns → SchemaError raised with column names listed
3. CSV with wrong data types → Type coercion attempted or TypeError raised

**Example**:
```csv
Tenure,MonthlyCharges,TotalCharges,Churn
24,65.5,1572.0,0
10,45.2,452.0,1
36,89.9,3236.4,0
```

---

### 2. CleanedDataset

**Purpose**: Pre-processed version of CustomerDataset with validation applied and null values removed  
**Derivation**: CustomerDataset → remove null rows → CleanedDataset  
**Properties**:
- Row count ≤ original (rows with nulls removed)
- All validation rules from CustomerDataset satisfied
- All rows have non-null values in all four columns
- Ready for train-test splitting

**Transformation Rules** (from Spec US2):
1. Remove any row where ANY of [Tenure, MonthlyCharges, TotalCharges, Churn] is null
2. Log count of removed rows and reason
3. If all rows removed → raise error "Insufficient data after cleaning"
4. If no rows removed → proceed without warning

**Example** (before):
```
Tenure, MonthlyCharges, TotalCharges, Churn
24, 65.5, 1572.0, 0
10, null, 452.0, 1    ← will be dropped
null, 89.9, 3236.4, 0 ← will be dropped
```

**Example** (after cleaning):
```
Tenure, MonthlyCharges, TotalCharges, Churn
24, 65.5, 1572.0, 0
Log: "Removed 2 rows with null values"
```

**Acceptance Scenarios** (from Spec US2):
1. Dataset with nulls → nulls removed, count logged
2. Dataset with no nulls → unchanged, completes successfully
3. Dataset all-nulls in column → affected records removed, user notified

---

### 3. TrainTestSplit

**Purpose**: Partition CleanedDataset into training (80%) and test (20%) sets for unbiased evaluation  
**Properties**:
- Training set: exactly 80% of CleanedDataset rows
- Test set: exactly 20% of CleanedDataset rows
- No data leakage: 0 rows appear in both sets
- Random seed: Fixed at `random_state=42` for reproducibility

**Specification** (from Spec US3):
- For N=1000 rows: Train=800, Test=200
- For N=500 rows: Train=400, Test=100
- No row appears in both Train and Test sets

**Rationale**: Standard ML practice; deterministic split enables reproducible evaluations

**Split Method**:
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42  # Ensures reproducibility
)
```

**Acceptance Scenarios** (from Spec US3):
1. Exact ratio maintained (800/200 for 1000 rows)
2. No data leakage (disjoint sets)
3. Model predictions on test set have correct format and count

---

### 4. ClassificationModel

**Purpose**: Trained binary classification model for churn prediction  
**Model Type**: Scikit-learn LogisticRegression (v1; replaceable)  
**Training Data**: TrainTestSplit.train_set (X_train, y_train)  
**Target**: Binary classification (0=no churn, 1=churn)

**Model Hyperparameters**:
- Algorithm: LogisticRegression (Scikit-learn)
- max_iter: 1000 (ensures convergence)
- random_state: 42 (reproducibility)
- No feature scaling applied (LogisticRegression handles scaling internally)

**Output**: Predictions on TrainTestSplit.test_set
- Format: numpy array of [0, 1] values
- Count: Exactly |X_test| predictions

**Specification** (from Spec FR-006, US3):
- Trained on training set only
- Predictions on test set for evaluation
- Scikit-learn mandatory (constitutional requirement)

**Acceptance Scenarios** (from Spec US3):
1. Model trains successfully on training set
2. Predictions on test set: format correct, count matches test set size
3. Model is serializable to .joblib format

---

### 5. ModelArtifact

**Purpose**: Serialized, persistent form of ClassificationModel for reuse without retraining  
**Format**: .joblib file (Scikit-learn native serialization)  
**Storage**: File system (default: `churn_model.joblib` in output directory)  
**Properties**:
- File size > 0 bytes
- Deserializable: `joblib.load()` successfully reconstructs model
- Predictions match original model exactly

**Serialization** (from Spec US4):
```python
from joblib import dump, load
dump(model, 'churn_model.joblib')
loaded_model = load('churn_model.joblib')  # Identical to original
```

**Acceptance Scenarios** (from Spec US4):
1. Serialization creates file with expected name and size > 0
2. Loaded model produces identical predictions as original
3. Clear error if write permissions missing

---

### 6. ClassificationReport

**Purpose**: Evaluation metrics document containing precision, recall, F1-score, and support for churn prediction model  
**Source Data**: ClassificationModel predictions on TrainTestSplit.test_set (y_test)  
**Format**: Human-readable (console) and structured (JSON)

**Metrics Computed**:
- **Precision**: True Positives / (True Positives + False Positives) per class
- **Recall**: True Positives / (True Positives + False Negatives) per class
- **F1-Score**: Harmonic mean of Precision and Recall per class
- **Support**: Count of test samples per class
- **Accuracy**: Overall (True Positives + True Negatives) / Total

**Structure**:
```json
{
  "0": {
    "precision": 0.91,
    "recall": 0.88,
    "f1-score": 0.89,
    "support": 180
  },
  "1": {
    "precision": 0.72,
    "recall": 0.75,
    "f1-score": 0.73,
    "support": 20
  },
  "weighted avg": {
    "precision": 0.88,
    "recall": 0.87,
    "f1-score": 0.87,
    "support": 200
  }
}
```

**Generation** (from Spec US5):
```python
from sklearn.metrics import classification_report
report_dict = classification_report(
    y_test, y_pred,
    output_dict=True  # JSON-friendly
)
```

**Acceptance Scenarios** (from Spec US5):
1. Report includes all required metrics (precision, recall, F1-score per class)
2. Metrics are human-readable and support JSON export
3. Weighted averages calculated for imbalanced data

---

## Relationships

```
CustomerDataset
    ↓ (Validation + Null Removal)
CleanedDataset
    ↓ (80/20 Split, random_state=42)
TrainTestSplit
    ├─ Training Set (80%)
    │   ↓ (Train LogisticRegression)
    │   ClassificationModel
    │       ↓ (Serialize)
    │       ModelArtifact (.joblib)
    │
    └─ Test Set (20%)
        ↓ (Generate Predictions)
        ↓ (Compute Metrics)
        ClassificationReport
```

---

## Validation Rules Summary

| Entity | Field | Validation Rule |
|--------|-------|-----------------|
| CustomerDataset | Tenure | int, non-null, ≥ 0 |
| CustomerDataset | MonthlyCharges | float, non-null, ≥ 0 |
| CustomerDataset | TotalCharges | float, non-null, ≥ 0 |
| CustomerDataset | Churn | binary (0/1), non-null |
| CleanedDataset | All | No null values; all rows satisfy CustomerDataset rules |
| TrainTestSplit | train_size | Exactly 80% of CleanedDataset |
| TrainTestSplit | test_size | Exactly 20% of CleanedDataset |
| ClassificationModel | predictions | Array of 0/1 values, length = |X_test| |
| ModelArtifact | file_size | > 0 bytes |
| ClassificationReport | metrics | Precision, Recall, F1-score ∈ [0, 1] |

---

**Status**: ✅ Data model complete. Ready for contract definition and quickstart.
