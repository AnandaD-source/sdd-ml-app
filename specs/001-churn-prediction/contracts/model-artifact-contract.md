# Output Contract: Model Artifact (.joblib)

**Format**: Joblib serialized Scikit-learn model  
**Charset**: Binary  
**Date**: 2026-04-30

## Output Specification

### File

- **Name**: `churn_model.joblib` (configurable)
- **Location**: Output directory (specified at runtime)
- **Size**: > 0 bytes (typically 1-100 KB for simple models)
- **Permissions**: User read/write

### Content

Serialized `sklearn.linear_model.LogisticRegression` object containing:
- Learned coefficients
- Model hyperparameters (max_iter=1000, random_state=42)
- Feature scaling information (if applied)
- Training metadata

### Usage

```python
from joblib import load
model = load('churn_model.joblib')

# Predictions on new data (same schema as training)
import pandas as pd
new_data = pd.read_csv('new_customers.csv')
predictions = model.predict(new_data)  # Returns array of [0, 1]
```

## Valid Example

**File existence and size**:
```bash
ls -lh churn_model.joblib
-rw-r--r-- user user 2.5K churn_model.joblib
```

**Deserialization test**:
```python
from joblib import load
model = load('churn_model.joblib')
print(model)
# Output: LogisticRegression(max_iter=1000, random_state=42)
predictions = model.predict([[24, 65.5, 1572.0]])
# Output: array([0])  # Prediction format correct
```

## Invalid Examples

**File missing**:
```
FileNotFoundError: Cannot find churn_model.joblib
```

**Corrupted file**:
```python
EOFError: Failed to interpret file churn_model.joblib as a pickle
```

**Wrong object type** (if wrong model class saved):
```python
TypeError: Expected LogisticRegression, got RandomForest
```

## Validation Procedure

1. File `churn_model.joblib` exists in output directory
2. File size > 0 bytes
3. File is deserializable via `joblib.load()`
4. Deserialized object is Scikit-learn `LogisticRegression` instance
5. Predictions on sample data return expected format (array of 0/1)

## Error Handling

| Error Scenario | Handler | Output |
|---|---|---|
| Output dir not writable | OSError check | "Cannot write to output directory: [path]" |
| Serialization fails | joblib.dump exception | "Failed to serialize model: [reason]" |
| File corrupted | joblib.load exception | "Failed to deserialize model file" |
| Wrong model type | Type check | "Expected LogisticRegression, got [type]" |
| Predictions fail | Inference error | "Model prediction failed: [reason]" |

## Acceptance Criteria

- ✅ File `churn_model.joblib` created with size > 0
- ✅ File deserializable and returns LogisticRegression object
- ✅ Predictions on test data identical to original model
- ✅ Clear error message if serialization fails
