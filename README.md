# Exoplanet Classification and Exploratory Data Analysis

## A Multi-Mission Study Using NASA Kepler and TESS Catalogue Data

An independent data science project investigating exoplanet catalogue observations through exploratory data analysis, data preprocessing, and supervised machine learning.

**Technologies:** Python · Pandas · NumPy · Scikit-learn · Matplotlib

**Repository:** [GitHub](https://github.com/prakritijha26/exoplanet-eda-kepler-tess)

---

## 1. Project Overview

This project explores selected planetary and stellar parameters from NASA's Kepler and Transiting Exoplanet Survey Satellite (TESS) catalogues.

The study combines exploratory data analysis with supervised machine learning to investigate catalogue disposition labels, compare classification models, and examine the influence of selected features on model performance.

The two missions are evaluated as separate classification tasks because their target definitions, class structures, and feature sets differ.

## 2. Objectives

- Explore and analyse Kepler and TESS catalogue datasets.
- Examine distributions, relationships, and potential outliers in planetary and stellar measurements.
- Perform data preprocessing for machine learning.
- Compare supervised classification algorithms.
- Evaluate models using held-out test data and five-fold cross-validation.
- Investigate feature importance and the effect of removing Kepler's signal-to-noise ratio feature.

## 3. Datasets

The project uses publicly available catalogue data from the NASA Exoplanet Archive:

- **Kepler Objects of Interest (Cumulative):** Three disposition classes — CONFIRMED, CANDIDATE, and FALSE POSITIVE.
- **TESS Objects of Interest (TOI):** Binary classification using PC and FP labels.

The evaluation used the following catalogue snapshots:

- `cumulative_2026.09.22_21.11.48.csv`
- `TOI_2026.09.22_21.16.16.csv`

The raw catalogue files are excluded from version control.

## 4. Exploratory Data Analysis

Six visualisations were generated to investigate:

1. Planet-radius distribution.
2. Orbital-period distribution.
3. Planet radius versus orbital period.
4. Stellar temperature versus planetary equilibrium temperature.
5. Insolation versus equilibrium temperature.
6. IQR-based outlier counts across selected measurements.

The plots are available in `reports/eda_figures/`.

## 5. Machine Learning Methodology

### Kepler

Three classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

### TESS

A Random Forest classifier was evaluated for the binary PC/FP task.

### Evaluation

The modelling pipeline includes preprocessing, stratified train-test splitting, held-out evaluation, and five-fold stratified cross-validation.

Performance is reported using accuracy, macro F1-score, and weighted F1-score.

## 6. Experimental Results

### Held-out test performance

| Dataset | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Kepler | Logistic Regression | 58.55% | 0.5555 |
| Kepler | Decision Tree | 69.99% | 0.6899 |
| Kepler | Random Forest | 74.28% | 0.7289 |
| TESS | Random Forest | 79.51% | 0.7195 |

### Five-fold cross-validation

| Dataset | Model | Mean Accuracy | Mean Macro F1 |
|---|---|---:|---:|
| Kepler | Random Forest | 72.41% | 0.7076 |
| TESS | Random Forest | 78.98% | 0.7146 |

### Additional analysis

- Confusion matrix analysis for classification errors.
- Feature importance analysis for both mission-specific models.
- Kepler signal-to-noise ratio ablation:
  - All features: 74.28% accuracy and 0.7289 macro F1.
  - Without signal-to-noise ratio: 69.94% accuracy and 0.6711 macro F1.

The ablation result indicates model sensitivity to signal-to-noise ratio; it does not independently establish data leakage or explain the underlying reason for the model's reliance on that feature.

## 7. Repository Structure

```text
exoplanet-eda-kepler-tess/
|
|-- data/
|   |-- (raw catalogue CSV files, downloaded locally)
|
|-- docs/
|   |-- Exoplanet_EDA_Full_Report.pdf
|   |-- Exoplanet_EDA_Full_Report_FINAL.pdf
|
|-- reports/
|   |-- eda_figures/
|   |-- kepler_cv_results.csv
|   |-- kepler_feature_importance.csv
|   |-- kepler_test_results.csv
|   |-- tess_cv_results.csv
|   |-- tess_feature_importance.csv
|   |-- tess_test_results.csv
|   |-- updated_cv_accuracy.png
|   |-- (additional evaluation plots and result files)
|
|-- scripts/
|   |-- eda_project.py
|   |-- evaluation.py
|   |-- update_report.py
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 8. Reproducibility

### Environment

Development environment: Python 3.13.15.

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

### Dataset setup

Download the Kepler Cumulative and TESS Objects of Interest catalogues from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).

Create a `data/` directory in the repository root and place the downloaded CSV files there using the exact filenames listed in Section 3.

### Run the analysis

From the repository root:

Run exploratory data analysis:

```bash
python scripts/eda_project.py
```

Run model evaluation:

```bash
python scripts/evaluation.py
```

The scripts generate visualisations and evaluation outputs in the `reports/` directory.

### Regenerating the PDF report

The report-generation script uses PyMuPDF in addition to the dependencies in `requirements.txt`. Install it separately if you want to regenerate the report:

```bash
pip install PyMuPDF
```

The report-generation script also relies on the original report PDF and generated analysis outputs being available in their expected locations.

## 9. Limitations

- Kepler and TESS use different classification tasks and class structures; their accuracy scores are not directly comparable.
- Random stratified splits and within-dataset cross-validation do not establish cross-mission generalisation.
- Feature importance reflects model-specific reliance on input features and does not establish causal relationships.
- The models reproduce existing catalogue labels and do not independently confirm planetary status.
- The signal-to-noise ratio ablation result does not, by itself, establish data leakage.

## 10. Future Work

Potential extensions include:

- Harmonising labels across missions.
- Testing cross-mission transfer and generalisation.
- Evaluating additional classification algorithms.
- Examining probability calibration and class imbalance.
- Comparing predictions with independent vetting evidence.

## 11. Detailed Project Report

The final technical report, including methodology, EDA visualisations, model evaluation, results, limitations, and references, is available at:

`docs/Exoplanet_EDA_Full_Report_FINAL.pdf`

---

**Author:** Prakriti Jha

**Project Type:** Independent Data Science Project
