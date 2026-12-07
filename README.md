# 🛠️ Production MLOps Pipeline with Kedro & LightGBM

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Kedro](https://img.shields.io/badge/Framework-Kedro%201.2.0-ffc900.svg)](https://kedro.org/)
[![Model: LightGBM](https://img.shields.io/badge/Model-LightGBM-blue.svg)](https://lightgbm.readthedocs.io/)
[![Hyperopt](https://img.shields.io/badge/Tuning-Hyperopt%20(TPE)-red.svg)](https://hyperopt.github.io/hyperopt/)
[![Code Quality: Ruff](https://img.shields.io/badge/Linter-Ruff-black.svg)](https://docs.astral.sh/ruff/)
[![Tests: Pytest](https://img.shields.io/badge/Testing-Pytest-brightgreen.svg)](https://pytest.org/)

> **Industrialized, reproducible Machine Learning pipeline** built according to modern software engineering standards: modular Kedro pipeline architecture, Bayesian hyperparameter optimization (Hyperopt TPE), automated cross-validation, and strict CI/CD linting.

---

## 📌 Architecture & Design Principles

Transitioning from experimental Jupyter notebooks to production requires strict engineering rigor:
- **Separation of Concerns:** Distinct decoupled pipeline layers (`loading`, `processing`, `training`).
- **Data Catalog Management:** Deterministic data versioning and schema validation via Kedro Catalog (`conf/base/catalog.yml`).
- **Bayesian Hyperparameter Tuning:** Tree-structured Parzen Estimators (TPE via Hyperopt) with 4-fold stratified cross-validation on the training set only.
- **Code Quality & CI:** `Ruff`, `pre-commit` and `pytest` (data loading, feature engineering, training).

```mermaid
flowchart TD
    subgraph RawData["Raw Ingestion Tier"]
        Raw["Raw E-Commerce Sessions<br>(Parquet / CSV)"]
    end

    subgraph LoadingPipeline["Pipeline: Loading"]
        Ingest["ingest_data()<br>Schema validation & Null checks"]
    end

    subgraph ProcessingPipeline["Pipeline: Feature Engineering"]
        Encode["encode_features()<br>Categorical LabelEncoding & Missing imputation"]
        Split["split_dataset()<br>Train/Test split (70/30)"]
    end

    subgraph TrainingPipeline["Pipeline: Training & Optimization"]
        HParam["Hyperopt TPE Optimization<br>(learning_rate, num_leaves, subsample)"]
        CV["Stratified 4-fold CV on the training set<br>(F1-score)"]
        Fit["Fit Best LightGBM Model"]
        Eval["Model Evaluation & Metric Artifacts"]
    end

    Raw --> Ingest
    Ingest --> Encode
    Encode --> Split
    Split --> HParam
    HParam --> CV
    CV --> Fit
    Fit --> Eval
```

---

## 📂 Repository Layout

```text
├── conf/
│   ├── base/
│   │   ├── catalog.yml          # Dataset catalog specifications & data layers
│   │   ├── parameters.yml       # Model hyperparameters & training configs
│   │   └── logging.yml          # Structured production logging configs
├── src/purchase_predict/
│   ├── pipeline_registry.py     # Registry binding all modular Kedro pipelines
│   └── pipelines/
│       ├── loading/             # Data ingestion and source validation
│       │   ├── nodes.py
│       │   └── pipeline.py
│       ├── processing/          # Feature engineering, encoding, train/test split
│       │   ├── nodes.py
│       │   └── pipeline.py
│       └── training/            # LightGBM Bayesian tuning, fitting, metric reports
│           ├── nodes.py
│           └── pipeline.py
├── tests/
│   └── test_run.py              # Unit tests for pipeline execution and nodes
├── pyproject.toml               # Poetry/UV dependency specifications & test configs
├── ruff.toml                    # Strict code quality, formatting, and linting rules
├── .pre-commit-config.yaml      # Git hook automation for lint checks
└── README.md                    # Project documentation
```

---

## 🚀 Quickstart & Pipeline Execution

### 1. Installation
```bash
git clone https://github.com/quentin-jean-pro/mlops-purchase-pipeline.git
cd mlops-purchase-pipeline

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run the Entire Pipeline
Execute the complete end-to-end Kedro graph:
```bash
kedro run
```

### 3. Run a Specific Pipeline Module
```bash
# Run only feature engineering:
kedro run --pipeline=processing

# Run model training and Bayesian tuning:
kedro run --pipeline=training
```

### 4. Code Quality & Automated Tests
```bash
# Run unit tests
pytest tests/ -v

# Run Ruff linter and formatter
ruff check .
ruff format --check .
```

### 5. Docker Containerization
```bash
# Build production image
docker build -t mlops-purchase-pipeline:latest .

# Run containerized pipeline
docker run --rm mlops-purchase-pipeline:latest
```

---

## 🔄 CI/CD & Automated Quality Gates
A GitHub Actions workflow (`.github/workflows/ci.yml`) runs automatically on push and pull requests:
- **Linting & Formatting:** Enforces PEP 8 and clean architecture standards via Ruff.
- **Unit Testing:** Runs all pytest test cases across data loading, transformations, and model registries.

---

## 📊 Scope & Limits

- **Context:** MLOps course project at CY Tech (purchase prediction from e-commerce sessions, LightGBM binary classification).
- **Data:** the course dataset lives in a private Google Cloud Storage bucket and is not redistributed, so the full `kedro run` needs your own GCS credentials and data. The unit tests run on synthetic data and need no cloud access.
- **Evaluation fix:** an earlier version tuned the hyper-parameters on train + test and then scored on the same test set, which inflates the score. Tuning now uses cross-validation on the training set only; the test set is used once, for the final F1-score.
- No headline metric is reported here because the dataset cannot be shared to reproduce it.

---

## 👤 Author

**Quentin JEAN**  
- AI Engineer & MLOps Researcher (CY Tech / Reykjavik University)  
- Specialization: MLOps R&D, Agentic Systems, Predictive Control (MPC)  
- LinkedIn: [linkedin.com/in/quentin-jean-9279a82a8](https://www.linkedin.com/in/quentin-jean-9279a82a8)  
- Email: `quent.jr@free.fr`

