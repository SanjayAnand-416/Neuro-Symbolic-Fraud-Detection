# HYDRA-MuleNet: Heterogeneous Yielding Detection with Robust Adaptation

**HYDRA-MuleNet** is a state-of-the-art machine learning pipeline designed for detecting mule accounts in financial transaction networks. It focuses on high AUC-ROC performance, temporal robustness, and strict avoidance of "Red-Herring" features (labels-in-disguise).

---

## 🏗 Project Structure

The project is organized into a modular architecture to ensure scalability and professional maintenance.

```text
hydra_mulenet/
├── README.md               # Project documentation (this file)
├── requirements.txt        # Python dependencies
├── run_pipeline.py         # Main authoritative entrypoint (Monolithic/Robust)
├── run_hydra.py            # Modular entrypoint for advanced experimentation
├── run_hydra.sh            # Shell wrapper for one-click execution
├── core/                   # Central pipeline and orchestration logic
├── configs/                # YAML configuration files for different stages
├── data/                   # Data handling and schema definitions
│   └── raw/                # [DIRECTORY] Place source data files here
├── features/               # Feature engineering (Static, Temporal, Graph)
├── models/                 # Model architectures and branch definitions
├── evaluation/             # Metrics, validation strategies, and reporting
├── localization/           # Account-level activity window prediction
├── artifacts/              # Ttrained models, OOF predictions, and reports
│   └── models/static/      # Pre-trained model weights (.pkl)
├── logs/                   # Execution logs
└── experiments/            # Previous iterations and experimental scripts
```

---

## 🚀 Getting Started

### 1. Environment Setup
The project requires **Python 3.10+**. It is recommended to use a virtual environment.

```bash
# Create and activate environment
python -m venv .venv
source .venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation
Place the competition dataset files in the `data/raw/` directory. The pipeline expects the following files:
- `train_labels.parquet`
- Transaction folders/files in `data/raw/transactions/`
- Account metadata if applicable.

### 3. Execution
The main pipeline can be run using the robust entrypoint:

```bash
python run_pipeline.py
```

Alternatively, use the modular runner for specific stages:

```bash
./run_hydra.sh  # Installs deps and runs the full modular pipeline
```

---

## 🧠 Approach Summary

HYDRA-MuleNet implements a multi-stage defense-in-depth strategy:

1.  **Feature Engineering**: Generates 200+ features across three domains:
    *   **Static**: Demographic and account metadata.
    *   **Temporal**: Behavioral dynamics, velocity, and transaction spikes.
    *   **Graph**: Structural connectivity and pass-through ratios.
2.  **Adversarial Validation**: Automatically detects training/test distribution shifts and excludes features that might lead to "shortcut learning."
3.  **Red-Herring Shielding**: A strict audit layer that removes features encoding account status (like freeze dates) to ensure pure behavioral detection.
4.  **Confident Learning**: Uses cross-model disagreement (LGB + LogReg) to identify and downweight noisy or mislabeled samples in the training set.
5.  **Multi-Model Ensemble**: A nested blend of:
    *   3× Diverse LightGBM architectures
    *   1× CatBoost (for categorical handling)
    *   1× XGBoost (for robustness)
6.  **Stacking Meta-Learner**: An optional layer that optimizes the final blend based on out-of-fold (OOF) performance.

---

## 📦 Model Weights
Pre-trained model weights are included in `artifacts/models/static/`. These weights allow for immediate inference and reproduction of the submission. All included weights are small enough for direct inclusion in the repository (< 200MB).

---

## 🛠 File Type Compliance
This repository strictly adheres to the following file type constraints:
- **Allowed**: `.py`, `.ipynb`, `.sh`, `.json`, `.yaml`, `.txt`, `.md`, `.pkl`, `.pt`.
- **Prohibited**: No dataset files (.parquet, .csv, etc.) are included. The `data/raw/` directory is kept empty for user population.

---

## 📜 Repository Cleanliness
*   **Source Traceability**: All logic for feature engineering and model training is preserved in the `core/` and `features/` folders.
*   **Version History**: Previous experimental scripts and older iterations are archived in the `experiments/` directory.
*   **Documentation**: Detailed architecture audits can be found in `ARCHITECTURE_AUDIT.md`.
