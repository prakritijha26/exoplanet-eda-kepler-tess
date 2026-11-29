# Exoplanet Classification and Exploratory Data Analysis

## Multi-Mission Analysis of NASA Kepler and TESS Data

An independent data science project exploring exoplanet catalogue data from NASA's Kepler and Transiting Exoplanet Survey Satellite (TESS) missions through exploratory data analysis, preprocessing, and supervised machine learning.

## Project Overview

This project investigates the classification of exoplanet observations using publicly available Kepler and TESS catalogue data. It examines selected planetary and stellar parameters, compares classification models, and evaluates their performance using held-out test sets and cross-validation.

## Objectives

- Explore and analyse Kepler and TESS catalogue datasets.
- Perform data cleaning and preprocessing.
- Investigate patterns, distributions, and relationships among selected features.
- Compare supervised machine learning classification models.
- Evaluate model performance using accuracy, macro F1-score, and weighted F1-score.
- Examine feature importance and the effect of removing the Kepler signal-to-noise feature.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Models

**Kepler**
- Logistic Regression
- Decision Tree
- Random Forest

**TESS**
- Random Forest

## Evaluation Results

Results from the revised evaluation pipeline:

| Dataset | Model | Test Accuracy | Test Macro F1 |
|---|---|---:|---:|
| Kepler | Logistic Regression | 58.55% | 0.5555 |
| Kepler | Decision Tree | 69.99% | 0.6899 |
| Kepler | Random Forest | 74.28% | 0.7289 |
| TESS | Random Forest | 79.51% | 0.7195 |

### Cross-validation

| Dataset | Model | Mean CV Accuracy | Mean CV Macro F1 |
|---|---|---:|---:|
| Kepler | Random Forest | 72.41% | 0.7076 |
| TESS | Random Forest | 78.98% | 0.7146 |

### Additional Analysis

- Confusion matrices for the evaluated models.
- Feature importance analysis for Kepler and TESS.
- Five-fold stratified cross-validation.
- Kepler signal-to-noise ratio ablation:
  - All features: 74.28% accuracy, 0.7289 macro F1.
  - Without signal-to-noise ratio: 69.94% accuracy, 0.6711 macro F1.

The Kepler classification task uses three catalogue disposition classes: CONFIRMED, CANDIDATE, and FALSE POSITIVE. The TESS evaluation uses two classes: PC and FP. These are different classification tasks, so their accuracy scores should not be interpreted as a direct comparison of model performance across missions.

## Repository Structure

```text
exoplanet-eda-kepler-tess/
├── data/                  # Locally downloaded catalogue CSV files
├── docs/
│   └── Exoplanet_EDA_Full_Report.pdf
├── reports/               # Evaluation metrics, CSVs, and plots
├── scripts/
│   ├── eda_project.py
│   └── evaluation.py
├── .gitignore
└── README.md
```

Raw catalogue CSV files are excluded from version control. The `data/` directory is created locally when reproducing the evaluation.

## Reproducibility

Python 3.13.15 was used during development.

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib
```

### Dataset Setup

Download the following catalogues from the official [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/data.html):

- Kepler Objects of Interest (Cumulative)
- TESS Objects of Interest (TOI)

Create a `data/` directory in the repository root and place the downloaded CSV files there using these exact filenames:

- `cumulative_2026.09.22_21.11.48.csv`
- `TOI_2026.09.22_21.16.16.csv`

The evaluation script expects these exact filenames and paths.

**Note:** NASA catalogue data are periodically updated. Results may differ when newer catalogue snapshots are downloaded. The reported results were generated using the dated snapshots listed above.

### Run the Evaluation

From the repository root, execute:

```bash
python scripts/evaluation.py
```

The script generates evaluation outputs in the `reports/` directory.

## Limitations

- The Kepler and TESS classification tasks use different target definitions and class structures.
- Random stratified train-test splits evaluate performance within each mission; they do not establish cross-mission generalisation.
- Feature importance reflects model reliance on features and does not establish causal relationships.
- Catalogue classification is not equivalent to independently discovering or validating new exoplanets.
