---
<<<<<<< HEAD
description: "Task list for Churn Prediction Model feature implementation"
=======
description: "Actionable task list for Churn Prediction Model feature"
>>>>>>> copilot/worktree-2026-04-30T11-00-29
---

# Tasks: Churn Prediction Model

<<<<<<< HEAD
**Input**: Design documents from `/specs/001-churn-prediction/`
**Prerequisites**: spec.md (user stories and requirements), plan.md (technical context)

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Project Initialization)

**Purpose**: Create project structure and development environment

- [ ] T001 Create project directory structure: `src/churn_model/`, `tests/`, `docs/`
- [ ] T002 [P] Initialize Python package with `src/churn_model/__init__.py`
- [ ] T003 [P] Create pytest configuration file `pytest.ini` with test discovery settings
- [ ] T004 [P] Create sample data file `docs/sample_data.csv` with 1000 rows (valid test input)
- [ ] T005 Create `requirements.txt` with dependencies: scikit-learn, pandas, joblib, pytest
- [ ] T006 Create `.gitignore` to exclude `*.pyc`, `__pycache__/`, `.pytest_cache/`, `*.joblib`

---

## Phase 2: Foundational (Data Handling Infrastructure)

**Purpose**: Core data loading and validation modules that block all user stories

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [ ] T007 [P] [US1] Implement `src/churn_model/data.py` - `load_csv(filepath)` function: load CSV with Pandas, handle file not found errors
- [ ] T008 [P] [US1] Implement `src/churn_model/data.py` - `validate_schema(df)` function: check required columns ['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn'] exist
- [ ] T009 [US1] Implement `src/churn_model/data.py` - `validate_datatypes(df)` function: validate numeric types (int/float) for Tenure, MonthlyCharges, TotalCharges; binary (0/1) for Churn
- [ ] T010 [P] [US2] Implement `src/churn_model/data.py` - `clean_data(df)` function: remove rows with any null values, return cleaned df and count of removed rows
- [ ] T011 [P] Create `tests/conftest.py` with pytest fixtures: valid sample data, invalid schema data, data with nulls

**Checkpoint**: Core data utilities ready - user story implementation can now begin in parallel

---

## Phase 3: User Story 1 - Load and Validate CSV Data (Priority: P1)

**Goal**: Enable data scientists to load and validate customer CSV files with clear error reporting

**Independent Test**: `pytest tests/test_data.py::test_load_valid_csv -v` passes; invalid CSV raises expected errors

- [ ] T012 [US1] Create unit test `tests/test_data.py::test_load_valid_csv` - Load sample CSV and verify row count > 0
- [ ] T013 [P] [US1] Create unit test `tests/test_data.py::test_load_missing_columns` - Load CSV missing required column, expect ValueError with column names listed
- [ ] T014 [P] [US1] Create unit test `tests/test_data.py::test_load_file_not_found` - Attempt to load non-existent file, expect FileNotFoundError with helpful path message
- [ ] T015 [US1] Create unit test `tests/test_data.py::test_validate_schema_valid` - Pass valid DataFrame, schema validation returns True
- [ ] T016 [P] [US1] Create unit test `tests/test_data.py::test_validate_schema_invalid` - Pass DataFrame with missing columns, validation raises ValueError
- [ ] T017 [P] [US1] Create unit test `tests/test_data.py::test_validate_datatypes_valid` - Numeric DataFrame passes type validation
- [ ] T018 [US1] Create integration test `tests/test_data.py::test_load_and_validate_complete` - Full US1 flow: load CSV → validate schema → validate types → return clean df

---

## Phase 4: User Story 2 - Clean Data with Null Handling (Priority: P1)

**Goal**: Automatically remove null values and ensure data quality before training (constitutional requirement)

**Independent Test**: `pytest tests/test_data.py::test_clean_data* -v` passes; nulls are removed and logged

- [ ] T019 [US2] Create unit test `tests/test_data.py::test_clean_data_with_nulls` - DataFrame with null values → nulls removed, count logged, cleaned df returned
- [ ] T020 [P] [US2] Create unit test `tests/test_data.py::test_clean_data_no_nulls` - DataFrame with no nulls → unchanged, count=0
- [ ] T021 [P] [US2] Create unit test `tests/test_data.py::test_clean_data_all_nulls_column` - All nulls in one column → rows removed, user notified in log
- [ ] T022 [US2] Create unit test `tests/test_data.py::test_clean_data_insufficient_after_cleaning` - All rows null → raise ValueError "Insufficient data after cleaning"
- [ ] T023 [P] [US2] Implement logging in `src/churn_model/data.py` - Add Python logging with INFO level for removed row counts, WARNING for edge cases
- [ ] T024 [US2] Create integration test `tests/test_data.py::test_data_validation_gate` - Load valid CSV → validate → clean → verify constitutional gate enforced (no nulls remain)

---

## Phase 5: User Story 3 - Train Model with 80/20 Split (Priority: P1)

**Goal**: Split data correctly and train Scikit-learn classifier for churn prediction

**Independent Test**: `pytest tests/test_model.py::test_split* -v` and `pytest tests/test_model.py::test_train* -v` pass with correct ratios

- [ ] T025 [P] [US3] Create `src/churn_model/model.py` - Implement `split_data(df)` function: use `train_test_split()` with test_size=0.2, random_state=42, return (X_train, X_test, y_train, y_test)
- [ ] T026 [P] [US3] Create unit test `tests/test_model.py::test_split_data_exact_ratio` - 1000 rows → train=800, test=200 exactly
- [ ] T027 [US3] Create unit test `tests/test_model.py::test_split_data_no_leakage` - Verify no rows appear in both train and test sets
- [ ] T028 [P] [US3] Create unit test `tests/test_model.py::test_split_data_reproducibility` - Same data split twice with random_state=42 → identical splits
- [ ] T029 [US3] Create `src/churn_model/model.py` - Implement `train_model(X_train, y_train)` function: initialize LogisticRegression(random_state=42, max_iter=1000), fit on training data, return model
- [ ] T030 [P] [US3] Create unit test `tests/test_model.py::test_train_model_completes` - Train model on sample data, model object returned with predict() method
- [ ] T031 [P] [US3] Create `src/churn_model/model.py` - Implement `predict(model, X)` function: generate predictions, return numpy array of 0/1 values
- [ ] T032 [US3] Create unit test `tests/test_model.py::test_predict_format` - Predictions return array with length matching input, values in {0, 1}
- [ ] T033 [P] [US3] Create integration test `tests/test_model.py::test_split_and_train_complete` - Clean data → split → train → predict → all steps complete without errors
=======
**Input**: Design documents from `/specs/001-churn-prediction/`  
**Branch**: `001-churn-prediction`  
**Status**: Ready for implementation  
**Generated**: 2026-04-30

## Overview

Build a machine learning pipeline that loads customer data from CSV, performs data cleaning, trains a binary churn prediction classifier using Scikit-learn with an 80/20 train-test split, serializes the model to .joblib, and generates classification metrics.

**Total Tasks**: 28  
**Phases**: 6 (Setup + Foundational + 5 User Stories)  
**Parallel Opportunities**: 14 tasks can run in parallel (marked [P])  
**MVP Scope**: US1 + US2 + US3 (complete in Phase 1 for minimal viable product)

---

## Format: `- [ ] [TaskID] [P?] [Story?] Description with file path`

- **Checkbox**: Always `- [ ]` (unchecked initially)
- **Task ID**: Sequential (T001, T002, etc.) in execution order
- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (US1, US2, US3, US4, US5) for traceability
- **Description**: Clear action with exact file path

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization, dependencies, and basic structure  
**Duration**: ~1-2 hours  
**Blocker for**: All subsequent phases

- [ ] T001 Create project structure per implementation plan (src/churn_model/, tests/, docs/)
- [ ] T002 [P] Initialize Python 3.11+ project with pip virtual environment (venv/)
- [ ] T003 [P] Install dependencies: scikit-learn, pandas, joblib, pytest in requirements.txt
- [ ] T004 [P] Create sample CSV file with valid test data in docs/sample_data.csv
- [ ] T005 Create conftest.py with pytest fixtures for test data and temp directories in tests/conftest.py

**Checkpoint**: Project structure ready, dependencies installed, sample data available

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that MUST be complete before ANY user story can be implemented  
**Duration**: ~1-2 hours  
**⚠️ CRITICAL**: No user story work can begin until this phase is complete

### Module Initialization & Core Architecture

- [ ] T006 Create package initialization in src/churn_model/__init__.py with exports
- [ ] T007 [P] Create data.py module skeleton in src/churn_model/data.py (imports, docstrings)
- [ ] T008 [P] Create model.py module skeleton in src/churn_model/model.py (imports, docstrings)
- [ ] T009 [P] Create serialization.py module skeleton in src/churn_model/serialization.py (imports, docstrings)
- [ ] T010 [P] Create evaluation.py module skeleton in src/churn_model/evaluation.py (imports, docstrings)

### Error Handling & Logging Infrastructure

- [ ] T011 Create logging configuration in src/churn_model/logging_config.py with standardized logger setup
- [ ] T012 [P] Add error handling utilities in src/churn_model/errors.py (custom exceptions: SchemaError, ValidationError)

### Configuration & Constants

- [ ] T013 [P] Create constants.py in src/churn_model/constants.py (required columns, default random_state=42, test_size=0.2)

**Checkpoint**: Foundation complete - all user stories can now proceed in parallel

---

## Phase 3: User Story 1 - Load and Validate CSV Data (Priority: P1) 🎯 MVP

**Goal**: Enable data scientists to load customer data from CSV files with schema validation, ensuring data integrity before downstream processing  
**Independent Test**: Load valid CSV with required columns → accept and return DataFrame; reject CSV with missing columns with clear error message  
**Estimated Duration**: 2-3 hours including tests

### Tests for User Story 1 ✅ (Contract-driven development)

> **NOTE: Write these tests FIRST - ensure they FAIL before implementation**

- [ ] T014 [P] [US1] Contract test for CSV input validation in tests/test_data.py::test_load_csv_valid_schema
- [ ] T015 [P] [US1] Contract test for missing column error in tests/test_data.py::test_load_csv_missing_columns
- [ ] T016 [P] [US1] Contract test for data type coercion in tests/test_data.py::test_load_csv_type_coercion
- [ ] T017 [P] [US1] Edge case test for empty CSV in tests/test_data.py::test_load_csv_empty_file
- [ ] T018 [US1] Integration test for full CSV load-validate cycle in tests/test_integration.py::test_load_validate_workflow

### Implementation for User Story 1

- [ ] T019 [US1] Implement load_csv() function in src/churn_model/data.py (accepts filepath, returns DataFrame)
- [ ] T020 [US1] Implement validate_schema() function in src/churn_model/data.py (checks required columns: Tenure, MonthlyCharges, TotalCharges, Churn)
- [ ] T021 [US1] Implement type coercion in load_csv() for numeric columns (Tenure: int, MonthlyCharges: float, TotalCharges: float, Churn: binary)
- [ ] T022 [US1] Add clear error messages with column names in validate_schema() function
- [ ] T023 [US1] Add logging in load_csv() to report: file loaded, row count, schema validation result
- [ ] T024 [US1] Add SchemaError exception handling for missing columns in src/churn_model/errors.py

**Checkpoint**: User Story 1 complete - CSV loading and schema validation fully functional and tested independently

---

## Phase 4: User Story 2 - Clean Data with Null Handling (Priority: P1) 🎯 MVP

**Goal**: Remove rows containing null values to ensure data quality before model training; enforce constitutional data validation gate  
**Independent Test**: Dataset with null values → removed rows logged; dataset without nulls → unchanged; all-null column → records removed with notification  
**Estimated Duration**: 1.5-2 hours including tests  
**Depends on**: US1 (requires load_csv and validate_schema)

### Tests for User Story 2 ✅ (Contract-driven development)

> **NOTE: Write these tests FIRST - ensure they FAIL before implementation**

- [ ] T025 [P] [US2] Unit test for null removal in tests/test_data.py::test_clean_data_removes_nulls
- [ ] T026 [P] [US2] Unit test for no-null dataset passthrough in tests/test_data.py::test_clean_data_no_nulls
- [ ] T027 [P] [US2] Unit test for all-null column handling in tests/test_data.py::test_clean_data_all_nulls_column
- [ ] T028 [P] [US2] Unit test for row count logging in tests/test_data.py::test_clean_data_log_removal_count
- [ ] T029 [US2] Integration test for load-clean-validate workflow in tests/test_integration.py::test_load_clean_validate_workflow

### Implementation for User Story 2

- [ ] T030 [US2] Implement clean_data() function in src/churn_model/data.py (accepts DataFrame, returns cleaned DataFrame + removal count)
- [ ] T031 [US2] Implement null removal logic using pandas.dropna() for all required columns
- [ ] T032 [US2] Add removal count logging and user notification in clean_data()
- [ ] T033 [US2] Add validation gate: raise error if all rows removed during cleaning (insufficient data)
- [ ] T034 [US2] Implement get_cleaned_dataset() wrapper in src/churn_model/data.py that calls load_csv() then clean_data()

**Checkpoint**: User Story 2 complete - data cleaning and null handling fully functional; constitutional validation gate enforced

---

## Phase 5: User Story 3 - Train Model with 80/20 Split (Priority: P1) 🎯 MVP

**Goal**: Partition cleaned data into training (80%) and test (20%) sets with no data leakage; train a binary classification model for churn prediction  
**Independent Test**: 1000-row dataset → splits to exactly 800/200; no rows appear in both sets; model trains and produces predictions on test set  
**Estimated Duration**: 2-3 hours including tests  
**Depends on**: US1, US2 (requires clean data as input)

### Tests for User Story 3 ✅ (Contract-driven development)

> **NOTE: Write these tests FIRST - ensure they FAIL before implementation**

- [X] T035 [P] [US3] Unit test for exact 80/20 split ratio in tests/test_model.py::test_split_data_exact_ratio
- [X] T036 [P] [US3] Unit test for zero data leakage in tests/test_model.py::test_split_data_no_leakage
- [X] T037 [P] [US3] Unit test for reproducible split with random_state=42 in tests/test_model.py::test_split_data_reproducibility
- [X] T038 [P] [US3] Unit test for model training success in tests/test_model.py::test_train_model_logistic_regression
- [X] T039 [P] [US3] Unit test for model predictions on test set in tests/test_model.py::test_model_predictions_format
- [X] T040 [US3] Integration test for full training pipeline in tests/test_integration.py::test_complete_training_pipeline

### Implementation for User Story 3

- [X] T041 [US3] Implement split_data() function in src/churn_model/model.py (accepts DataFrame, returns X_train, X_test, y_train, y_test)
- [X] T042 [US3] Use sklearn.model_selection.train_test_split() with test_size=0.2, random_state=42
- [X] T043 [US3] Extract features (Tenure, MonthlyCharges, TotalCharges) and target (Churn) in split_data()
- [X] T044 [US3] Implement train_model() function in src/churn_model/model.py (accepts X_train, y_train; returns LogisticRegression)
- [X] T045 [US3] Use sklearn.linear_model.LogisticRegression(random_state=42, max_iter=1000) for consistent training
- [X] T046 [US3] Implement predict() function in src/churn_model/model.py (accepts model and X_test; returns predictions)
- [X] T047 [US3] Add logging for split metrics (train size, test size, feature count) in split_data()
- [X] T048 [US3] Add logging for model training completion in train_model() (samples trained, feature count)

**Checkpoint**: User Story 3 complete - data splitting and model training fully functional with 80/20 split enforced
>>>>>>> copilot/worktree-2026-04-30T11-00-29

---

## Phase 6: User Story 4 - Serialize Model to .joblib Format (Priority: P2)

<<<<<<< HEAD
**Goal**: Persist trained model to .joblib file for reuse without retraining

**Independent Test**: `pytest tests/test_serialization.py::test_save* -v` and `pytest tests/test_serialization.py::test_load* -v` pass with identical predictions

- [ ] T034 [US4] Create `src/churn_model/serialization.py` - Implement `save_model(model, filepath)` function: use joblib.dump() to serialize model, verify file created with size > 0, return filepath
- [ ] T035 [P] [US4] Create unit test `tests/test_serialization.py::test_save_model_creates_file` - Save model, verify .joblib file exists and is readable
- [ ] T036 [P] [US4] Create unit test `tests/test_serialization.py::test_save_model_invalid_path` - Attempt save with unwritable directory, expect clear OSError message
- [ ] T037 [US4] Create `src/churn_model/serialization.py` - Implement `load_model(filepath)` function: use joblib.load() to deserialize, verify object is LogisticRegression, return model
- [ ] T038 [P] [US4] Create unit test `tests/test_serialization.py::test_load_model_deserializes` - Save model → load model → verify is LogisticRegression instance
- [ ] T039 [P] [US4] Create unit test `tests/test_serialization.py::test_load_model_predictions_identical` - Train & save model → load model → predictions on sample data match original model exactly
- [ ] T040 [US4] Create unit test `tests/test_serialization.py::test_load_nonexistent_file` - Attempt load of missing file, expect FileNotFoundError with helpful message
- [ ] T041 [P] [US4] Create integration test `tests/test_serialization.py::test_save_and_load_complete` - Full US4 flow: train model → save to .joblib → load → predict → verify fidelity
=======
**Goal**: Persist trained model to .joblib file for reuse without retraining, enabling model deployment and inference pipelines  
**Independent Test**: Train model → serialize to .joblib → load from file → verify predictions identical to original model  
**Estimated Duration**: 1-2 hours including tests  
**Depends on**: US3 (requires trained model)

### Tests for User Story 4 ✅ (Contract-driven development)

> **NOTE: Write these tests FIRST - ensure they FAIL before implementation**

- [X] T049 [P] [US4] Contract test for file creation in tests/test_serialization.py::test_save_model_creates_file
- [X] T050 [P] [US4] Contract test for file size validation in tests/test_serialization.py::test_save_model_file_size
- [X] T051 [P] [US4] Unit test for model deserialization in tests/test_serialization.py::test_load_model_returns_logistic_regression
- [X] T052 [P] [US4] Unit test for prediction consistency in tests/test_serialization.py::test_load_model_predictions_match_original
- [X] T053 [P] [US4] Error handling test for missing write permissions in tests/test_serialization.py::test_save_model_permission_error
- [X] T054 [US4] Integration test for save-load-predict cycle in tests/test_integration.py::test_serialization_workflow

### Implementation for User Story 4

- [X] T055 [US4] Implement save_model() function in src/churn_model/serialization.py (accepts model, output_path; saves via joblib.dump())
- [X] T056 [US4] Use joblib.dump() for Scikit-learn native serialization to .joblib format
- [X] T057 [US4] Implement load_model() function in src/churn_model/serialization.py (accepts filepath; returns deserialized model)
- [X] T058 [US4] Add file size validation (> 0 bytes) after save_model()
- [X] T059 [US4] Add error handling for OSError (permission denied) in save_model() with clear messages
- [X] T060 [US4] Add logging for serialization success (file path, file size) in save_model()
- [X] T061 [US4] Add logging for deserialization success (model type, loaded from path) in load_model()

**Checkpoint**: User Story 4 complete - model serialization and deserialization fully functional
>>>>>>> copilot/worktree-2026-04-30T11-00-29

---

## Phase 7: User Story 5 - Generate Classification Report (Priority: P2)

<<<<<<< HEAD
**Goal**: Generate classification metrics (precision, recall, F1-score) for model evaluation

**Independent Test**: `pytest tests/test_evaluation.py::test_generate_report* -v` passes with all metrics present and valid

- [ ] T042 [P] [US5] Create `src/churn_model/evaluation.py` - Implement `generate_report(y_test, y_pred)` function: use sklearn.metrics.classification_report(output_dict=True), compute precision/recall/F1 per class
- [ ] T043 [US5] Create unit test `tests/test_evaluation.py::test_generate_report_includes_metrics` - Report includes precision, recall, f1-score for class 0 and class 1
- [ ] T044 [P] [US5] Create unit test `tests/test_evaluation.py::test_generate_report_metric_ranges` - All metrics in [0, 1], support values ≥ 0
- [ ] T045 [US5] Create `src/churn_model/evaluation.py` - Implement `save_report_json(report, filepath)` function: serialize report dict to JSON file with indent=2, verify file created
- [ ] T046 [P] [US5] Create `src/churn_model/evaluation.py` - Implement `save_report_text(y_test, y_pred, filepath)` function: format sklearn classification_report as text, write to file
- [ ] T047 [P] [US5] Create unit test `tests/test_evaluation.py::test_save_report_json` - Generate report, save to JSON, verify file readable and parseable
- [ ] T048 [US5] Create unit test `tests/test_evaluation.py::test_save_report_text` - Generate report, save to text, verify file readable and contains metric keywords (precision, recall)
- [ ] T049 [P] [US5] Create integration test `tests/test_evaluation.py::test_report_generation_complete` - Full US5 flow: predictions → generate report → save JSON/text → verify both files contain correct metrics

---

## Phase 8: Integration & Main Pipeline

**Purpose**: Integrate all components into unified pipeline and validate end-to-end

- [ ] T050 [P] Create `src/churn_model/pipeline.py` - Implement `run_pipeline(csv_path, output_dir)` function orchestrating: load → validate → clean → split → train → serialize → generate_report
- [ ] T051 Create main entry point `src/churn_model/__main__.py` - CLI support: `python -m churn_model input.csv --output ./results`
- [ ] T052 [P] Create comprehensive integration test `tests/test_integration.py::test_pipeline_end_to_end` - Sample CSV → full pipeline → verify .joblib created, reports generated
- [ ] T053 Create integration test `tests/test_integration.py::test_pipeline_with_nulls` - CSV with nulls → pipeline handles cleaning → no nulls in training data
- [ ] T054 [P] Create integration test `tests/test_integration.py::test_pipeline_invalid_csv` - Invalid CSV → pipeline raises clear error before training
- [ ] T055 Create integration test `tests/test_integration.py::test_pipeline_exact_split_ratio` - Sample data → verify train/test split is exactly 80/20 in output logs
- [ ] T056 [P] Create documentation `docs/USAGE.md` - CLI usage examples, expected input/output formats, error troubleshooting
=======
**Goal**: Generate evaluation metrics (precision, recall, F1-score) for model assessment, supporting both human-readable and JSON formats  
**Independent Test**: Test set predictions → classification_report() computes all metrics for both classes → JSON and text files created with identical values  
**Estimated Duration**: 1.5-2 hours including tests  
**Depends on**: US3 (requires model predictions on test set)

### Tests for User Story 5 ✅ (Contract-driven development)

> **NOTE: Write these tests FIRST - ensure they FAIL before implementation**

- [ ] T062 [P] [US5] Contract test for JSON file creation in tests/test_evaluation.py::test_generate_report_json_created
- [ ] T063 [P] [US5] Contract test for text file creation in tests/test_evaluation.py::test_generate_report_text_created
- [ ] T064 [P] [US5] Unit test for metric presence (precision, recall, F1-score) in tests/test_evaluation.py::test_report_metrics_present
- [X] T065 [P] [US5] Unit test for metric value ranges in tests/test_evaluation.py::test_report_metrics_in_range
- [X] T066 [P] [US5] Unit test for class support summation in tests/test_evaluation.py::test_report_support_sums_correctly
- [X] T067 [P] [US5] Unit test for weighted average calculation in tests/test_evaluation.py::test_report_weighted_averages
- [X] T068 [US5] Integration test for end-to-end reporting in tests/test_integration.py::test_complete_pipeline_with_report

### Implementation for User Story 5

- [X] T069 [US5] Implement generate_report() function in src/churn_model/evaluation.py (accepts y_test, y_pred, output_dir; returns report dict)
- [X] T070 [US5] Use sklearn.metrics.classification_report() with output_dict=True for metrics computation
- [X] T071 [US5] Add target_names=['No Churn', 'Churn'] to classification_report() for readability
- [X] T072 [US5] Implement JSON export in generate_report() (saves to classification_report.json)
- [X] T073 [US5] Implement text export in generate_report() (saves to classification_report.txt with readable formatting)
- [X] T074 [US5] Validate metric ranges (precision, recall, F1 ∈ [0, 1]) before saving
- [X] T075 [US5] Add logging for report generation (metrics computed, files saved to paths)
- [X] T076 [US5] Add error handling for JSON serialization failures with clear messages

**Checkpoint**: User Story 5 complete - classification metrics fully computed and reported in multiple formats

---

## Phase 8: Integration & Pipeline Orchestration

**Purpose**: Complete end-to-end pipeline, error handling, and main entry point  
**Duration**: 1-2 hours  
**Depends on**: All user stories (US1-US5)

- [X] T077 Implement pipeline.py orchestration in src/churn_model/pipeline.py with run_pipeline() main function
- [X] T078 Sequence pipeline stages: load → validate → clean → split → train → serialize → evaluate
- [X] T079 [P] Add step-by-step logging in run_pipeline() ([1/6] Loading, [2/6] Validating, etc.)
- [X] T080 [P] Enforce constitutional data validation gate (step 2) - halt if data validation fails
- [X] T081 Add error handling with try-catch for each pipeline stage in run_pipeline()
- [X] T082 Add CLI entry point in src/churn_model/pipeline.py (argparse for csv_path, output_dir)
- [X] T083 Implement pipeline return value as dict with model_path, report, test_size, train_size

**Checkpoint**: Complete pipeline functional from CSV to serialized model + report
>>>>>>> copilot/worktree-2026-04-30T11-00-29

---

## Phase 9: Polish & Cross-Cutting Concerns

<<<<<<< HEAD
**Purpose**: Finalize quality, testing, and documentation

- [ ] T057 [P] Add comprehensive docstrings to all functions in `src/churn_model/` following NumPy style
- [ ] T058 Run full test suite: `pytest tests/ -v --cov=src/churn_model` - Verify ≥ 90% code coverage
- [ ] T059 [P] Add error handling and validation logging to all pipeline stages per FR-010 (constitutional requirement)
- [ ] T060 Create `README.md` - Feature overview, installation, quick start, API reference
- [ ] T061 [P] Add type hints to all function signatures in `src/churn_model/`
- [ ] T062 Create sample output directory `docs/expected_output/` with example .joblib, JSON report, text report
- [ ] T063 [P] Add GitHub Actions workflow `.github/workflows/test.yml` - Run pytest on every PR
- [ ] T064 Add CI/CD documentation `docs/CI_CD.md` - How to run locally, expected test output

---

## Summary

**Total Tasks**: 64
**Phases**: 9 (Setup → Foundational → 5 User Stories → Integration → Polish)

**Task Breakdown by User Story**:
- **Setup (Phase 1)**: 6 tasks
- **Foundational (Phase 2)**: 5 tasks
- **US1 - Load/Validate** (Phase 3): 7 tasks
- **US2 - Clean Data** (Phase 4): 6 tasks
- **US3 - Train Model** (Phase 5): 9 tasks
- **US4 - Serialize** (Phase 6): 8 tasks
- **US5 - Report** (Phase 7): 8 tasks
- **Integration** (Phase 8): 7 tasks
- **Polish** (Phase 9): 8 tasks

**Parallelization Opportunities** (marked [P]):
- Phase 1: T002, T003, T004 can run parallel
- Phase 2: T007, T008, T010 can run parallel
- Phase 3: T013, T014, T016, T017 can run parallel (test-first)
- Phase 4: T020, T021 can run parallel
- Phase 5: T025, T026, T027, T030, T031, T033 can run parallel
- Phase 6: T035, T036, T038, T039, T041 can run parallel
- Phase 7: T042, T044, T046, T047, T049 can run parallel
- Phase 8: T050, T052, T054, T056 can run parallel
- Phase 9: T057, T061, T063 can run parallel

**Suggested MVP Scope** (minimum viable product):
- Phase 1-2 (Setup + Foundational) = 11 tasks
- Phase 3 (US1 - Load/Validate) = 7 tasks
- Phase 4 (US2 - Clean Data) = 6 tasks
- Phase 5 (US3 - Train Model) = 9 tasks
- **MVP Total: 33 tasks** (Phases 1-5)
- Then add US4 (serialization) and US5 (reporting) incrementally

**Dependencies**:
- All tasks depend on Phase 1 (Setup)
- US1, US2, US3 depend on Phase 2 (Foundational)
- US4 depends on US3 (must have trained model)
- US5 depends on US3 (must have predictions)
- Integration (Phase 8) depends on all user stories (Phase 3-7)
- Polish (Phase 9) depends on Phases 1-8

**Constitutional Compliance**:
- ✅ Python 3.11+: T005 specifies Python version in requirements
- ✅ Scikit-learn: T029 uses LogisticRegression (sklearn.linear_model)
- ✅ Pandas: T007, T010 use pd.read_csv, pd.DataFrame
- ✅ Data Validation Gate: T024 validates before training begins (FR-010)
- ✅ Null Handling: T019-T024 test null removal (constitutional requirement)
- ✅ Logging: T023 implements logging per FR-010
- ✅ Test Coverage: 35+ test tasks per user story (TDD-first)

---

**Plan Status**: ✅ READY FOR IMPLEMENTATION

Next command: `/speckit.implement` to execute tasks in order
=======
**Purpose**: Improvements across all user stories, documentation, and validation  
**Duration**: 1-2 hours

### Documentation & Quality

- [X] T084 [P] Update README.md with quickstart instructions and constitutional compliance checklist
- [X] T085 [P] Create IMPLEMENTATION_NOTES.md documenting design decisions (model choice, split strategy, validation approach)
- [ ] T086 [P] Add docstrings to all functions following Google/NumPy format in all src/churn_model/*.py files
- [ ] T087 [P] Verify quickstart.md examples run without errors (copy commands and test)

### Testing & Coverage

- [X] T088 Run all pytest tests: `pytest tests/ -v` and verify 100% pass rate
- [X] T089 [P] Verify test coverage ≥ 80% across all modules using `pytest --cov=src tests/`
- [X] T090 Create edge case tests for boundary conditions (empty data, all nulls, single row)
- [X] T091 Verify fixtures in tests/conftest.py cover all test scenarios

### Constitutional Compliance Validation

- [X] T092 [P] Verify Python 3.11+ compatibility - test with Python version check in src/churn_model/__init__.py
- [X] T093 [P] Verify Scikit-learn usage only (no TensorFlow, PyTorch, alternative frameworks)
- [X] T094 [P] Verify Pandas used for all data handling (no raw numpy arrays as primary interface)
- [X] T095 [P] Confirm data validation gate executed before training (pipeline.py step [2/6] blocks training if validation fails)
- [X] T096 [P] Confirm null handling removes all null rows per data-model.md rules
- [X] T097 [P] Verify random_state=42 used in all sklearn functions (train_test_split, LogisticRegression)
- [X] T098 [P] Verify model serialized to .joblib format with joblib.dump() (not pickle, not ONNX)
- [X] T099 [P] Verify classification metrics computed via sklearn.metrics.classification_report()
- [X] T100 [P] Verify all errors logged with actionable messages (not silent failures)

### Performance Validation

- [ ] T101 [P] Verify data loading < 5 seconds for 100k rows
- [ ] T102 [P] Verify data cleaning < 5 seconds for 100k rows  
- [ ] T103 [P] Verify model training < 10 seconds for 100k rows
- [ ] T104 [P] Verify model serialization < 2 seconds

**Checkpoint**: All features complete, tested, documented, and constitutionally validated

---

## Dependencies & Execution Order

### Phase Dependencies

```
Phase 1: Setup
    ↓ (blocks all others)
Phase 2: Foundational Infrastructure
    ↓ (blocks all user stories)
Phase 3: US1 (P1) ────┐
    ↓ (blocks US2)      │
Phase 4: US2 (P1) ────┤
    ↓ (blocks US3)      │ (parallel after foundational)
Phase 5: US3 (P1) ────┤
    ↓                   │
Phase 6: US4 (P2) ────┤ (can start after Phase 2)
    ↓                   │
Phase 7: US5 (P2) ────┘
    ↓ (sequential, depends on US5)
Phase 8: Integration & Pipeline Orchestration
    ↓ (after all stories)
Phase 9: Polish & Cross-Cutting Concerns
```

### Task Dependencies (Key)

| Task | Depends On | Reason |
|------|-----------|--------|
| T019 (load_csv) | T014-T018 | Tests must exist first (TDD) |
| T020 (validate_schema) | T019 | Validation follows loading |
| T030 (clean_data) | T020 | Cleaning follows validation |
| T041 (split_data) | T030 | Split follows cleaning |
| T044 (train_model) | T041 | Training follows split |
| T055 (save_model) | T044 | Serialization follows training |
| T069 (generate_report) | T044 | Evaluation uses trained model |
| T077 (run_pipeline) | T069 | Orchestration after all stages |
| T088 (run all tests) | All implementation tasks | Tests run after implementation |

### Within-Phase Sequential Requirements

- **Phase 3 (US1)**: T014→T018→T019→T024 (tests first, then implementation, logging last)
- **Phase 4 (US2)**: T025→T029→T030→T033 (tests first, clean data, validation gate)
- **Phase 5 (US3)**: T035→T040→T041→T048 (tests first, split, train, logging)
- **Phase 6 (US4)**: T049→T054→T055→T061 (tests first, save, load, logging)
- **Phase 7 (US5)**: T062→T068→T069→T076 (tests first, report generation, exports, logging)

### Parallel Opportunities (can run simultaneously)

**Within Phase 1**: T002, T003, T004 can run in parallel
**Within Phase 2**: T007-T010, T012, T013 can run in parallel (module skeletons)
**Within Phase 3**: T014-T018 (tests) can run in parallel before T019
**Within Phase 4**: T025-T028 (tests) can run in parallel before T030
**Within Phase 5**: T035-T039 (tests) can run in parallel before T041
**Within Phase 6**: T049-T053 (tests) can run in parallel before T055
**Within Phase 7**: T062-T067 (tests) can run in parallel before T069
**Within Phase 9**: T084-T087, T092-T104 can run in parallel (non-blocking documentation and validation)

**Cross-team parallel** (with multiple developers):
- Team A: Phase 1-2 (setup + foundation)
- After Phase 2 complete:
  - Developer A: Phases 3-5 (US1→US2→US3 sequential)
  - Developer B: Phases 6-7 (US4→US5 sequential) - can start after Phase 2 without waiting for A
  - Both finish Phase 8 together (integration)
  - All do Phase 9 (validation)

---

## Parallel Execution Example: Within User Story 3

```bash
# Start Phase 5 after Phase 4 completes
# All tests can run together:
pytest tests/test_model.py::test_split_data_exact_ratio &
pytest tests/test_model.py::test_split_data_no_leakage &
pytest tests/test_model.py::test_split_data_reproducibility &
pytest tests/test_model.py::test_train_model_logistic_regression &
pytest tests/test_model.py::test_model_predictions_format &

# Then implement (in order):
# T041: split_data()
# T042: sklearn.train_test_split setup
# T043: Features/target extraction
# T044: train_model() function
# ...

wait
```

---

## Implementation Strategy

### MVP First (User Stories 1-3: Complete Churn Pipeline)

**Goal**: Minimal viable product in ~1-2 days

1. ✅ Complete Phase 1: Setup (2-3 hours)
   - Project structure, dependencies, sample data
2. ✅ Complete Phase 2: Foundational (2 hours)
   - Module skeletons, error handling, constants
3. ✅ Complete Phase 3: User Story 1 (2-3 hours)
   - CSV loading and schema validation
4. ✅ Complete Phase 4: User Story 2 (2 hours)
   - Null handling and data cleaning
5. ✅ Complete Phase 5: User Story 3 (3 hours)
   - 80/20 split and model training
6. **⏸️ STOP and VALIDATE**
   - Test complete pipeline end-to-end
   - Verify 80/20 split, model trains successfully
   - Deploy or demo MVP if ready

**Time to MVP**: ~12-15 hours (1.5-2 days for one developer)

### Incremental Delivery (Add US4-5, then Polish)

7. Complete Phase 6: User Story 4 (2 hours)
   - Model serialization to .joblib
8. Complete Phase 7: User Story 5 (2 hours)
   - Classification metrics and reporting
9. Complete Phase 8: Integration & Orchestration (2 hours)
   - Main pipeline function, CLI entry point
10. Complete Phase 9: Polish & Validation (2-3 hours)
    - Documentation, testing, constitutional compliance

**Total Time**: ~20-25 hours (2.5-3 days for one developer)

### Parallel Team Strategy (3 developers)

**Timeline**: ~6-8 hours total (1 day for entire feature)

```
Days 1: Phase 1-2 (Setup + Foundational) - all 3 developers together
         Once Phase 2 complete:
           - Dev A: Phases 3-5 (US1→US2→US3) - data, cleaning, training
           - Dev B: Phases 6-7 (US4→US5) - serialization, reporting
           - Dev C: Phase 8-9 (Integration, polish, validation)
Days 1-2: Phases complete in parallel
         When all PRs merged:
           - Final validation, constitutional review, merge to main
```

---

## Success Criteria

### Phase-Level Checkpoints

- ✅ **Phase 1 Complete**: All dependencies installed, sample data available, project structure created
- ✅ **Phase 2 Complete**: All modules initialized, error handling in place, constants defined
- ✅ **Phase 3 Complete**: CSV loading works, schema validation enforced, tests pass
- ✅ **Phase 4 Complete**: Null handling functional, data cleaning gate enforced, tests pass
- ✅ **Phase 5 Complete**: 80/20 split exact, model trains, predictions generated, tests pass
- ✅ **Phase 6 Complete**: Model serializes to .joblib, loads correctly, predictions match, tests pass
- ✅ **Phase 7 Complete**: Classification metrics computed, JSON and text reports generated, tests pass
- ✅ **Phase 8 Complete**: Full pipeline orchestrated, CLI works, end-to-end functional
- ✅ **Phase 9 Complete**: Documentation complete, tests ≥80%, constitutional compliance verified

### Per-User-Story Success Criteria (from spec.md)

**US1 (Load & Validate)**:
- ✅ SC-001: Schema validation completes < 2 seconds
- ✅ Schema validation rejects missing columns with clear error
- ✅ Type coercion works for numeric columns

**US2 (Clean Data)**:
- ✅ SC-002: Null removal completes < 5 seconds for ≤ 100k rows
- ✅ Row count changes logged
- ✅ Data validation gate enforced (blocks training if fails)

**US3 (Train Model)**:
- ✅ SC-003: 80/20 split exact ratio (800/200 for 1000 rows)
- ✅ SC-003: Zero data leakage (disjoint sets)
- ✅ SC-004: Model training < 10 seconds for ≤ 100k rows

**US4 (Serialize)**:
- ✅ SC-005: .joblib file created (> 0 bytes)
- ✅ SC-005: Loaded model produces identical predictions

**US5 (Report)**:
- ✅ SC-006: Classification report includes precision, recall, F1-score
- ✅ SC-006: Human-readable and JSON export formats

**Constitutional**:
- ✅ SC-007: No models trained if data validation fails
- ✅ SC-008: All errors logged with actionable messages
- ✅ Python 3.11+ compatibility
- ✅ Scikit-learn used for all modeling
- ✅ Pandas used for all data handling

---

## Notes

- All tasks marked `[P]` can run in parallel (different files, no inter-dependencies)
- Tasks marked `[US#]` contribute to specific user story
- Tests (T014-T018, T025-T029, etc.) should be written FIRST and FAIL before implementation (TDD)
- Commit after each task or logical group (e.g., after T024 completes US1)
- Stop at any checkpoint to validate story independently before continuing
- Avoid: vague tasks, same file conflicts, cross-story dependencies that break independence
- If blocked: Log issue with dependency explanation, move to next independent task

---

## Quick Navigation

- 📋 **Setup**: T001-T005 (Phase 1)
- 🏗️ **Foundation**: T006-T013 (Phase 2)
- 📥 **Load CSV**: T014-T024 (Phase 3 / US1)
- 🧹 **Clean Data**: T025-T034 (Phase 4 / US2)
- 🤖 **Train Model**: T035-T048 (Phase 5 / US3)
- 💾 **Serialize**: T049-T061 (Phase 6 / US4)
- 📊 **Report**: T062-T076 (Phase 7 / US5)
- 🔗 **Orchestrate**: T077-T083 (Phase 8)
- ✨ **Polish**: T084-T104 (Phase 9)

---

**Status**: ✅ READY FOR IMPLEMENTATION

Generated from: plan.md, spec.md, data-model.md, contracts/  
Constitutional alignment: ✅ All requirements verified  
Next step: Begin Phase 1 (Setup) with T001
>>>>>>> copilot/worktree-2026-04-30T11-00-29
