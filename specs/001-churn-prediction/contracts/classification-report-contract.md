# Output Contract: Classification Report

**Format**: JSON + Human-Readable Text  
**Charset**: UTF-8  
**Date**: 2026-04-30

## Output Specification

### File Locations

- **JSON**: `classification_report.json` (machine-readable)
- **Text**: `classification_report.txt` (human-readable)

### JSON Structure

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
  "accuracy": 0.87,
  "macro avg": {
    "precision": 0.815,
    "recall": 0.815,
    "f1-score": 0.81,
    "support": 200
  },
  "weighted avg": {
    "precision": 0.88,
    "recall": 0.87,
    "f1-score": 0.87,
    "support": 200
  }
}
```

### Text Format

```
Classification Report
====================

                  precision    recall  f1-score   support

           0       0.91      0.88      0.89       180
           1       0.72      0.75      0.73        20

    accuracy                           0.87       200
   macro avg       0.81      0.82      0.81       200
weighted avg       0.88      0.87      0.87       200

Legend:
- 0 = No Churn
- 1 = Churn
- precision: TP / (TP + FP)
- recall: TP / (TP + FN)
- f1-score: 2 * (precision * recall) / (precision + recall)
- support: Number of test samples in this class
```

## Metrics Definition

| Metric | Formula | Interpretation |
|--------|---------|-----------------|
| Precision | TP / (TP + FP) | Of predicted positives, how many were correct? |
| Recall | TP / (TP + FN) | Of actual positives, how many were found? |
| F1-Score | 2 * (P * R) / (P + R) | Harmonic mean of precision and recall |
| Support | Count | Number of test samples in each class |
| Accuracy | (TP + TN) / Total | Overall correctness of all predictions |

## Valid Example

**JSON file** (`classification_report.json`):
```bash
cat classification_report.json | head -20
```

**Text file** (`classification_report.txt`):
```bash
cat classification_report.txt
```

Both contain identical metric values in different formats.

## Invalid Examples

**Missing metrics**:
```json
{
  "0": {
    "precision": 0.91
  }
}
```
→ Error: Missing 'recall', 'f1-score', 'support'

**Wrong value ranges**:
```json
{
  "0": {
    "precision": 1.5,  ← Out of range [0, 1]
    ...
  }
}
```

**Missing class 0 or 1**:
```json
{
  "1": { ... }
  // Missing class 0
}
```

## Validation Procedure

1. Both JSON and text files exist
2. JSON is valid JSON syntax
3. All metric keys present for both classes (0, 1)
4. All metric values ∈ [0, 1] (except support, which is ≥ 0)
5. Support values sum to total test set size

## Generation

```python
from sklearn.metrics import classification_report
import json

# Generate report
report = classification_report(
    y_test, y_pred,
    target_names=['No Churn', 'Churn'],
    output_dict=True
)

# Save JSON
with open('classification_report.json', 'w') as f:
    json.dump(report, f, indent=2)

# Save text
with open('classification_report.txt', 'w') as f:
    f.write(classification_report(
        y_test, y_pred,
        target_names=['No Churn', 'Churn']
    ))
```

## Error Handling

| Error Scenario | Handler | Output |
|---|---|---|
| Report generation fails | sklearn exception | "Failed to generate metrics: [reason]" |
| JSON serialization fails | json.dump exception | "Failed to write JSON report" |
| File not writable | OSError | "Cannot write to output directory" |
| Invalid metric values | Validation check | "Metric X out of expected range" |

## Acceptance Criteria

- ✅ Both JSON and text files created
- ✅ All metrics (precision, recall, F1-score) present for both classes
- ✅ Metrics human-readable and machine-parseable
- ✅ Support values correct and sum to |test_set|
- ✅ Weighted averages account for class imbalance
