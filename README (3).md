# Income Classification Using LightGBM

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project predicts whether a person's annual income exceeds $50,000 from demographic, educational and employment data, derived from the U.S. Census Bureau "Adult" database. **LightGBM** learns the non-linear boundary between the two classes:

- **Class 0:** income `<=50K`
- **Class 1:** income `>50K`

---

## 📂 Project Structure

```
Income-Classification-using-LightGBM/
│
├── data/
│   └── raw/
│       └── data.csv                <- 32,561 rows x 14 columns
│
├── notebooks/
│   ├── 01_exploratory_data_analysis_0ac1e6.ipynb
│   └── 02_feature_engineering_and_modeling_1.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

Running the notebooks also creates `data/processed/`, `models/` and `reports/`.

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Start Jupyter and run notebook 01, then 02
jupyter notebook
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🔬 Method
- 24 exact duplicates removed, leaving 32,537 rows.
- Missing categories treated as an explicit `Unknown` value.
- Feature engineering, with a 5-fold cross-validation comparison of feature sets (`fnlwgt` dropped).
- Stratified 80/20 split; encoder fitted on training data only.
- Randomised search followed by grid search.
- Decision threshold chosen from out-of-fold training predictions.

---

## 📊 Key Results (Held-Out Test Set: 6,508 Rows)

Precision, recall and F1 refer to the `>50K` class.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|-------|------------|--------------|--------|----------|-----------|--------|----|
| Baseline LightGBM | 0.9262 | 0.9321 | 0.8426 | 0.8783 | 0.7866 | 0.6792 | 0.7290 |
| Randomised search | 0.9260 | 0.9312 | 0.8389 | 0.8765 | 0.7821 | 0.6754 | 0.7248 |
| Grid search | 0.9259 | 0.9310 | 0.8384 | 0.8752 | 0.7788 | 0.6735 | 0.7223 |
| Tuned + class weight | 0.9258 | 0.9316 | 0.8387 | 0.8356 | 0.6100 | 0.8807 | 0.7208 |
| **Grid search, threshold 0.415** | 0.9259 | 0.9310 | 0.8384 | 0.8712 | 0.7264 | 0.7468 | **0.7365** |

The final model is the grid-search model with a 0.415 threshold, which gives the highest F1.

---

## 🔍 Key Insights
- Married people (civilian spouse) earn `>50K` far more often than never-married people (44.7% vs 4.6%).
- The share earning `>50K` rises strongly with education level.
- The data shows a large gap by sex: 30.6% of men and 11.0% of women earn `>50K`.
- Hyperparameter tuning did not improve on the default LightGBM model. Threshold tuning mainly traded precision for recall.

## ⚠️ Limitations
- Older census data that may not reflect current incomes.
- The model can reproduce historical bias by sex, race-related proxies or country, and should not drive decisions about individuals.
- Associations do not show cause.

## 🚀 Future Work
Fairness evaluation across groups, probability calibration and testing on newer data.
