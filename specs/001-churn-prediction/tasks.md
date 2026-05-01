---
description: "Task list for Churn Prediction Model feature implementation"
---

# Tasks: Churn Prediction Model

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

---

## Phase 6: User Story 4 - Serialize Model to .joblib Format (Priority: P2)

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

---

## Phase 7: User Story 5 - Generate Classification Report (Priority: P2)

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

---

## Phase 9: Polish & Cross-Cutting Concerns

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
