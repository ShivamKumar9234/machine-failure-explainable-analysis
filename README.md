# Explainable Machine Failure Prediction (AI4I 2020)

An end-to-end, explainable machine learning analysis to predict industrial machine failures and uncover the underlying physical conditions that cause them. Using domain-driven feature engineering and interpretable models, this project demonstrates how physics-based features dramatically improve both predictive performance and transparency.

## 1. Dataset
* **Source:** AI4I 2020 Predictive Maintenance Dataset by S. Matzka (UCI Machine Learning Repository / Kaggle, License: **CC BY 4.0**).
* **Important Note:** This is a **synthetic dataset** designed to reflect real-world predictive maintenance scenarios. It contains 10,000 records, 14 columns, zero missing values, and a severe class imbalance—only **3.39%** of instances represent machine failures (`339` failures vs. `9,661` normal operations).

## 2. Research Questions
1. Under what operating conditions and sensor thresholds do machine failures occur?
2. Can an interpretable model (such as a shallow Decision Tree or Symbolic Classifier) automatically rediscover the underlying physical failure rules?

## 3. Methodology
* **Exploratory Data Analysis (`notebooks/01_eda.ipynb`):** Inspected distributions, product quality tiers (`L`, `M`, `H`), failure modes (`twf`, `hdf`, `pwf`, `osf`, `rnf`), and feature correlations. Engineered three physics-based features:
  * `temp_diff` = `process_temperature - air_temperature`
  * `power_w` = `torque × rotational_speed × (2π / 60)`
  * `strain` = `tool_wear × torque`
* **Data Leakage Prevention:** Dropped identifier columns (`udi`, `product_id`) and post-hoc failure-mode flags (`twf`, `hdf`, `pwf`, `osf`, `rnf`) before training so models rely strictly on pre-failure sensor readings.
* **Handling Imbalance:** Used an 80/20 stratified train-test split (`stratify=y`), applied `class_weight="balanced"` during training, and evaluated models using **Precision, Recall, F1-score, and PR-AUC** instead of accuracy.
* **Models Compared (`notebooks/02_modeling.ipynb`):** Dummy Classifier (baseline), Logistic Regression, Depth-4 Decision Tree, Random Forest (300 trees), and Symbolic Classifier (`gplearn`).

## 4. Results (Failure Class `1` on Test Set)

| Model | Precision | Recall | F1-Score | PR-AUC (Engineered) | PR-AUC (Raw Only) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Most Frequent)** | 0.000 | 0.000 | 0.000 | 0.034 | — |
| **Logistic Regression** | 0.180 | 0.882 | 0.299 | 0.430 | 0.382 |
| **Decision Tree (depth=4)** | 0.385 | 0.882 | 0.536 | 0.780 | 0.525 |
| **Random Forest** | **0.933** | **0.824** | **0.875** | **0.874** | 0.781 |
| **Symbolic Classifier (`gplearn`)** | 1.000 | 0.015 | 0.029 | 0.284 | — |

> **Why Accuracy is Misleading Here:** The Dummy Classifier achieves **96.6% accuracy** simply by predicting "no failure" for every machine, yet it catches **0% of actual failures** (`Recall = 0.000`, `PR-AUC = 0.034`).

![Random Forest Feature Importance](reports/feature_importance.png)

## 5. Key Findings
* **Physics-Based Features Drive Major Gains:** Adding `temp_diff`, `power_w`, and `strain` boosted the interpretable Depth-4 Decision Tree's PR-AUC from **0.525 to 0.780 (+0.255)** and Random Forest's PR-AUC from **0.781 to 0.874 (+0.093)**.
* **Interpretable Rules Match Physical Laws:** Without any hardcoded thresholds, the Depth-4 Decision Tree recovered exact physical failure boundaries—flagging failures when `power_w > 9005 W` or `<= 3496 W`, `strain > 11014`, or `rotational_speed <= 1386.5` combined with `temp_diff <= 8.65`.
* **Dominant Failure Modes & Product Quality:** Heat Dissipation (`hdf`: 115), Overstrain (`osf`: 98), and Power (`pwf`: 95) are the top failure modes. Low-quality (`L`) products fail at **3.92%**, nearly double the rate of High-quality (`H`) products (**2.09%**).
* **Symbolic Regression Trade-off:** `gplearn` automatically selected `power_w`, `temp_diff`, and `tool_wear` in its evolved formula, confirming feature relevance, though lack of native class-weight balancing limited its recall (`0.015`).

## 6. Limitations
* **Synthetic Data:** Because the AI4I 2020 dataset is synthetically generated, it lacks real-world sensor noise, missing telemetry, and gradual drift.
* **Domain-Specific Engineering:** The engineered features (`power_w`, `strain`, `temp_diff`) align closely with the data-generating rules described in the original paper.
* **Not Production-Ready:** Models trained here cannot be deployed directly to a real factory floor without retraining and validating on live industrial sensor data.

## 7. How to Run
```bash
# 1. Clone the repository and navigate to the project folder
git clone https://github.com/ShivamKumar9234/machine-failure-explainable-analysis.git
cd machine-failure-explainable-analysis

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and run the notebooks in order:
#    - notebooks/01_eda.ipynb
#    - notebooks/02_modeling.ipynb