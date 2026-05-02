# Input Contract: Customer Dataset CSV

**Format**: Comma-Separated Values (CSV)  
**Charset**: UTF-8  
**Date**: 2026-04-30

## Schema

Required columns (exact names and types):

| Column Name | Data Type | Required | Range | Example |
|-------------|-----------|----------|-------|---------|
| Tenure | integer | Yes | ≥ 0 | 24 |
| MonthlyCharges | float | Yes | ≥ 0.0 | 65.5 |
| TotalCharges | float | Yes | ≥ 0.0 | 1572.0 |
| Churn | integer | Yes | 0 or 1 | 0 |

## Valid Example

```csv
Tenure,MonthlyCharges,TotalCharges,Churn
24,65.5,1572.0,0
10,45.2,452.0,1
36,89.9,3236.4,0
18,52.1,937.8,1
48,95.0,4560.0,0
```

## Invalid Examples

**Missing column**:
```csv
Tenure,MonthlyCharges,Churn
24,65.5,0
```
→ Error: Missing required column 'TotalCharges'

**Null values**:
```csv
Tenure,MonthlyCharges,TotalCharges,Churn
24,65.5,1572.0,0
10,,452.0,1
null,89.9,3236.4,0
```
→ These rows will be removed during cleaning

**Wrong data type**:
```csv
Tenure,MonthlyCharges,TotalCharges,Churn
24,sixty-five,1572.0,0
```
→ Error: MonthlyCharges cannot be converted to float

## Validation Procedure

1. File must be valid CSV (RFC 4180 compliant)
2. Header row must match schema column names exactly
3. All columns present
4. Data types must be coercible to specified types (or raise error)
5. Null/empty cells: Rows with any null are removed during cleaning step

## Processing Pipeline

```
Input CSV
  ↓
Load via pd.read_csv()
  ↓
Schema Validation (column names, types)
  ↓ SchemaError if validation fails
Null Handling (drop rows with nulls)
  ↓
CleanedDataset
```

## Error Handling

| Error Scenario | Handler | Output |
|---|---|---|
| File not found | File exception | "Cannot open file: [path]" |
| Invalid CSV | pd.read_csv exception | "CSV parsing error at row X: [details]" |
| Missing column | Custom validator | "Missing required columns: [list]" |
| Wrong dtype | Type coercion attempt | If coercion fails: "Column Y cannot be converted to [type]" |
| All rows null | Validation gate | "All rows removed during cleaning; insufficient data" |
