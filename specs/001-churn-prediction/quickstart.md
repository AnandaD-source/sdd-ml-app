# Quickstart: Churn Prediction Model

**Date**: 2026-04-30  
**Target**: Developers implementing the churn prediction pipeline

---

## 30-Second Overview

Build a churn prediction pipeline that:
1. Loads customer data from CSV (Tenure, MonthlyCharges, TotalCharges, Churn)
2. Validates and cleans data (removes nulls)
3. Splits into 80/20 train/test sets
4. Trains a Logistic Regression classifier (Scikit-learn)
5. Serializes model to .joblib
6. Generates classification metrics report

**Estimated dev time**: 4-6 hours  
**Key constraints**: Python 3.11+, Scikit-learn, Pandas, constitutional data validation gate

---

## Prerequisites

- Python 3.11+ installed
- Package manager: pip or conda
- Code editor or IDE (VS Code recommended)

## Installation

```bash
# Clone repository and navigate to project root
cd c:\Users\ANADESHM\sdd-ml-app

# Create Python 3.11+ virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install scikit-learn pandas joblib pytest

# Verify installation
python -c "import sklearn; import pandas; print('✓ Ready to start')"
```

---

## Project Structure

```
src/
├── churn_model/
│   ├── __init__.py
│   ├── data.py              # load_csv, validate, clean
│   ├── model.py             # train, predict
│   ├── serialization.py     # save/load .joblib
│   ├── evaluation.py        # generate report
│   └── pipeline.py          # main orchestration
└── tests/
    ├── test_data.py
    ├── test_model.py
    ├── test_serialization.py
    └── test_evaluation.py

docs/
├── sample_data.csv          # Example input
└── expected_output/
    ├── churn_model.joblib
    ├── classification_report.json
    └── classification_report.txt
```

---

## Implementation Guide

### Phase 1: Data Loading & Validation

**File**: `src/churn_model/data.py`

```python
import pandas as pd
from typing import Tuple

def load_csv(filepath: str) -> pd.DataFrame:
    """Load CSV and validate schema."""
    df = pd.read_csv(filepath)
    required_cols = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df

def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove rows with nulls. Return cleaned df and removal count."""
    initial_len = len(df)
    df_clean = df.dropna()
    removed = initial_len - len(df_clean)
    if removed > 0:
        print(f"Removed {removed} rows with null values")
    return df_clean, removed
```

**Acceptance Test**:
```python
def test_load_csv():
    df = load_csv("docs/sample_data.csv")
    assert len(df) > 0
    assert all(col in df.columns for col in ['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn'])
```

---

### Phase 2: Data Splitting

**File**: `src/churn_model/model.py`

```python
from sklearn.model_selection import train_test_split

def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into 80/20 train/test with fixed random seed."""
    X = df[['Tenure', 'MonthlyCharges', 'TotalCharges']]
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test
```

**Acceptance Test**:
```python
def test_split_ratio():
    df = load_csv("docs/sample_data.csv")
    X_train, X_test, _, _ = split_data(df)
    total = len(X_train) + len(X_test)
    assert len(X_train) == int(total * 0.8)
    assert len(X_test) == int(total * 0.2)
```

---

### Phase 3: Model Training

**File**: `src/churn_model/model.py`

```python
from sklearn.linear_model import LogisticRegression

def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Train LogisticRegression classifier."""
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    print(f"✓ Model trained on {len(X_train)} samples")
    return model
```

**Acceptance Test**:
```python
def test_model_trains():
    # ... load and split data ...
    model = train_model(X_train, y_train)
    assert hasattr(model, 'predict')
    assert hasattr(model, 'coef_')
```

---

### Phase 4: Model Serialization

**File**: `src/churn_model/serialization.py`

```python
from joblib import dump, load

def save_model(model, output_path: str = "churn_model.joblib") -> str:
    """Serialize model to .joblib file."""
    dump(model, output_path)
    print(f"✓ Model saved to {output_path}")
    return output_path

def load_model(filepath: str):
    """Deserialize model from .joblib file."""
    model = load(filepath)
    print(f"✓ Model loaded from {filepath}")
    return model
```

**Acceptance Test**:
```python
def test_serialization():
    model = train_model(X_train, y_train)
    save_model(model, "test_model.joblib")
    loaded = load_model("test_model.joblib")
    
    # Verify predictions match
    pred1 = model.predict(X_test)
    pred2 = loaded.predict(X_test)
    assert (pred1 == pred2).all()
```

---

### Phase 5: Evaluation & Reporting

**File**: `src/churn_model/evaluation.py`

```python
from sklearn.metrics import classification_report
import json

def generate_report(y_test, y_pred, output_dir: str = ".") -> dict:
    """Generate classification report in JSON and text formats."""
    report = classification_report(
        y_test, y_pred,
        target_names=['No Churn', 'Churn'],
        output_dict=True
    )
    
    # Save JSON
    with open(f"{output_dir}/classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    # Save text
    with open(f"{output_dir}/classification_report.txt", "w") as f:
        f.write(classification_report(
            y_test, y_pred,
            target_names=['No Churn', 'Churn']
        ))
    
    print(f"✓ Report saved to {output_dir}/")
    return report
```

**Acceptance Test**:
```python
def test_report_generation():
    y_pred = model.predict(X_test)
    report = generate_report(y_test, y_pred)
    
    assert '0' in report  # No Churn class
    assert '1' in report  # Churn class
    assert all(k in report['0'] for k in ['precision', 'recall', 'f1-score'])
```

---

### Phase 6: Main Pipeline

**File**: `src/churn_model/pipeline.py`

```python
from .data import load_csv, clean_data
from .model import train_model, split_data, predict
from .serialization import save_model
from .evaluation import generate_report

def run_pipeline(csv_path: str, output_dir: str = ".") -> dict:
    """Execute full pipeline: load → clean → split → train → save → report."""
    
    # 1. Load and validate
    print("[1/6] Loading data...")
    df = load_csv(csv_path)
    print(f"✓ Loaded {len(df)} rows")
    
    # 2. Clean (DATA VALIDATION GATE - Constitutional requirement)
    print("[2/6] Validating and cleaning data...")
    df_clean, removed = clean_data(df)
    if len(df_clean) == 0:
        raise ValueError("No data remaining after cleaning; check input file")
    print(f"✓ Cleaned data: {len(df_clean)} rows remaining")
    
    # 3. Split
    print("[3/6] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = split_data(df_clean)
    
    # 4. Train
    print("[4/6] Training model...")
    model = train_model(X_train, y_train)
    
    # 5. Serialize
    print("[5/6] Serializing model...")
    model_path = save_model(model, f"{output_dir}/churn_model.joblib")
    
    # 6. Evaluate
    print("[6/6] Generating evaluation report...")
    y_pred = model.predict(X_test)
    report = generate_report(y_test, y_pred, output_dir)
    
    print("\n✅ Pipeline complete!")
    print(f"   Model: {model_path}")
    print(f"   Report: {output_dir}/classification_report.json")
    
    return {
        "model_path": model_path,
        "report": report,
        "test_size": len(X_test),
        "train_size": len(X_train)
    }

# CLI entry point
if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "docs/sample_data.csv"
    run_pipeline(csv_file)
```

---

## Running the Pipeline

```bash
# Run with default sample data
python -m src.churn_model.pipeline docs/sample_data.csv

# Expected output:
# [1/6] Loading data...
# ✓ Loaded 1000 rows
# [2/6] Validating and cleaning data...
# ✓ Cleaned data: 950 rows remaining
# [3/6] Splitting data (80/20)...
# Train size: 760, Test size: 190
# [4/6] Training model...
# ✓ Model trained on 760 samples
# [5/6] Serializing model...
# ✓ Model saved to churn_model.joblib
# [6/6] Generating evaluation report...
# ✓ Report saved to ./
# ✅ Pipeline complete!
```

---

## Running Tests

```bash
# Install test runner
pip install pytest

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_data.py -v

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=src
```

---

## Constitutional Compliance Checklist

- [ ] All code runs on Python 3.11+
- [ ] Scikit-learn used for modeling (no TensorFlow, PyTorch, etc.)
- [ ] Pandas used for data handling
- [ ] Data validation gate enforced before training (pipeline.py step [2/6])
- [ ] Null values removed before training
- [ ] 80/20 train-test split with `random_state=42`
- [ ] Model serialized to .joblib format
- [ ] Classification metrics generated
- [ ] All errors logged with actionable messages
- [ ] All steps tested independently

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: sklearn` | Run `pip install scikit-learn` |
| `Python version < 3.11` | Upgrade: `python --version && python -m pip install --upgrade python` |
| CSV load fails | Check column names: `Tenure`, `MonthlyCharges`, `TotalCharges`, `Churn` (exact case) |
| All data cleaned (0 rows remain) | Check input CSV for excessive nulls; provide cleaner sample data |
| Model file not created | Verify output directory write permissions: `ls -la output_dir/` |
| Report metrics out of range | Verify y_test and y_pred are binary (0/1); check no label leakage |

---

## Next Steps

1. ✅ **Setup** (this quickstart)
2. → Generate tasks via `/speckit.tasks` command
3. → Implement user story increments (US1 → US2 → US3 → US4 → US5)
4. → Submit PRs with test coverage
5. → Deploy to production after constitutional review

---

**Ready to code?** Start with `src/churn_model/data.py` and implement Phase 1 (data loading).
