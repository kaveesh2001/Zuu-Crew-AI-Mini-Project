# FOML Mini Project 01 — Titanic Survival Classification

**Student ID:** 1676  
**Dataset:** Kaggle Titanic Dataset (`Titanic-Dataset.csv`, 891 samples)  
**Global Random Seed:** `42` (fixed across all notebooks for full reproducibility)

---

## Project Structure

```text
.
├── Titanic-Dataset.csv              # Raw Kaggle Titanic dataset
├── A_minimal_prep_and_split.ipynb   # Section A: Minimal preprocessing & stratified 80/20 split
├── B_from_scratch_models.ipynb      # Section B: Pure NumPy models & evaluation metrics (zero sklearn)
├── C_library_models.ipynb           # Section C: Scikit-learn models & Section B vs C comparison
├── D_report.pdf                     # Section D: ~1000-word technical report
└── README.md                        # Execution instructions & environment details
```

*(Running the notebooks in order generates two intermediate `.npz` files—`titanic_split.npz` and `section_b_results.npz`—plus `section_b_vs_c_comparison.csv` so that Sections B and C operate on the exact same train/test split and produce an automated side-by-side comparison.)*

---

## Execution Instructions

1. **Place the dataset** (`Titanic-Dataset.csv`) in the project root directory alongside the notebooks.
2. **Create/activate your Python environment** and ensure the required packages are installed:
   ```bash
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```
3. **Run the notebooks strictly in order** (use **Restart & Run All** in Jupyter / VS Code):
   1. `A_minimal_prep_and_split.ipynb` — Performs minimal preprocessing (drops `PassengerId`, `Name`, `Ticket`, `Cabin`; stratified 80/20 split with `seed=42`; training-only median/mode imputation; encoding) and saves `titanic_split.npz`.
   2. `B_from_scratch_models.ipynb` — Loads `titanic_split.npz`, applies pure NumPy Z-score scaling, trains 5 from-scratch models (Standard, L1 ISTA, and L2 Ridge Logistic Regression; Configurable Simple Bagging; AdaBoost with Decision Stumps), computes 7 metrics + Confusion Matrices + ROC/PR curves using NumPy only, and saves `section_b_results.npz`.
   3. `C_library_models.ipynb` — Loads the identical `titanic_split.npz` split, trains 7 `scikit-learn` models (None/L1/L2 Logistic Regression, `RandomForestClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`), plots Confusion Matrices and ROC/PR curves, and generates the combined Section B vs. Section C comparison table and bar chart.

**Expected Runtime:** Under 10 seconds total on a standard CPU (well within the 5-minute constraint).

---

## Environment & Package Versions

Run the following snippet in your environment and replace the placeholders below with your exact installed versions before final submission:

```python
import sys, numpy, pandas, sklearn, matplotlib
print(f"Python: {sys.version.split()[0]}")
print(f"numpy: {numpy.__version__} | pandas: {pandas.__version__} | scikit-learn: {sklearn.__version__} | matplotlib: {matplotlib.__version__}")
```

| Package | Version |
| :--- | :--- |
| Python | `[Fill from command above]` |
| `numpy` | `[Fill from command above]` |
| `pandas` | `[Fill from command above]` |
| `scikit-learn` | `[Fill from command above]` |
| `matplotlib` | `[Fill from command above]` |