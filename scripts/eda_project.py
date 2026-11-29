import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

EDA_FIGURE_DIR = Path("reports/eda_figures")
EDA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("=== LOADING DATA ===")

# Load Kepler data
kepler = pd.read_csv(
    "data/cumulative_2026.09.22_21.11.48.csv",
    comment="#",
    engine="python"
)

# Load TESS / TOI data
tess = pd.read_csv(
    "data/TOI_2026.09.22_21.16.16.csv",
    comment="#",
    engine="python"
)

print("Kepler:", kepler.shape)
print("TESS:", tess.shape)


# =========================
# SELECT KEPLER COLUMNS
# =========================

kepler_clean = kepler[
    [
        "kepoi_name",
        "kepler_name",
        "koi_disposition",
        "koi_pdisposition",
        "koi_period",
        "koi_prad",
        "koi_teq",
        "koi_insol",
        "koi_steff",
        "koi_srad",
        "koi_model_snr",
        "ra",
        "dec",
        "koi_kepmag"
    ]
].copy()


# =========================
# SELECT TESS COLUMNS
# =========================

tess_clean = tess[
    [
        "toi",
        "tfopwg_disp",
        "pl_orbper",
        "pl_rade",
        "pl_eqt",
        "pl_insol",
        "st_teff",
        "st_rad",
        "ra",
        "dec",
        "st_tmag",
        "st_dist"
    ]
].copy()


# =========================
# RENAME COLUMNS
# =========================

kepler_clean = kepler_clean.rename(columns={
    "kepoi_name": "object_id",
    "kepler_name": "planet_name",
    "koi_disposition": "status",
    "koi_pdisposition": "pipeline_status",
    "koi_period": "orbital_period_days",
    "koi_prad": "planet_radius_earth",
    "koi_teq": "equilibrium_temp_k",
    "koi_insol": "insolation_earth",
    "koi_steff": "star_temp_k",
    "koi_srad": "star_radius_solar",
    "koi_model_snr": "signal_to_noise",
    "koi_kepmag": "star_magnitude"
})

tess_clean = tess_clean.rename(columns={
    "toi": "object_id",
    "tfopwg_disp": "status",
    "pl_orbper": "orbital_period_days",
    "pl_rade": "planet_radius_earth",
    "pl_eqt": "equilibrium_temp_k",
    "pl_insol": "insolation_earth",
    "st_teff": "star_temp_k",
    "st_rad": "star_radius_solar",
    "st_tmag": "star_magnitude",
    "st_dist": "star_distance_pc"
})


# =========================
# ADD DATA SOURCE
# =========================

kepler_clean["source"] = "Kepler"
tess_clean["source"] = "TESS"


# =========================
# DISPLAY RESULTS
# =========================

print("\n=== KEPLER CLEAN DATA ===")
print(kepler_clean.shape)
print(kepler_clean.head())

print("\n=== TESS CLEAN DATA ===")
print(tess_clean.shape)
print(tess_clean.head())

print("\n=== KEPLER COLUMNS ===")
print(kepler_clean.columns.tolist())

print("\n=== TESS COLUMNS ===")
print(tess_clean.columns.tolist())

print("\n=== MISSING VALUES: KEPLER ===")
print(kepler_clean.isnull().sum())

print("\n=== MISSING VALUES: TESS ===")
print(tess_clean.isnull().sum())

print("\n=== DUPLICATES ===")
print("Kepler duplicates:", kepler_clean.duplicated().sum())
print("TESS duplicates:", tess_clean.duplicated().sum())

print("\n=== KEPLER STATISTICS ===")
print(kepler_clean.describe())

print("\n=== TESS STATISTICS ===")
print(tess_clean.describe())

# =========================
# HANDLE MISSING VALUES
# =========================

print("\n=== CLEANING MISSING VALUES ===")

# Make copies so original datasets remain unchanged
kepler_final = kepler_clean.copy()
tess_final = tess_clean.copy()


# ---- Kepler ----

# Missing planet names
kepler_final["planet_name"] = kepler_final["planet_name"].fillna("Unknown")

# Fill missing numerical values with median
kepler_numeric = kepler_final.select_dtypes(include="number").columns

for column in kepler_numeric:
    kepler_final[column] = kepler_final[column].fillna(
        kepler_final[column].median()
    )


# ---- TESS ----

# Missing status
tess_final["status"] = tess_final["status"].fillna("UNKNOWN")

# Fill missing numerical values with median
tess_numeric = tess_final.select_dtypes(include="number").columns

for column in tess_numeric:
    tess_final[column] = tess_final[column].fillna(
        tess_final[column].median()
    )


# =========================
# CHECK CLEANED DATA
# =========================

print("\n=== MISSING VALUES AFTER CLEANING ===")

print("\nKepler:")
print(kepler_final.isnull().sum().sum())

print("\nTESS:")
print(tess_final.isnull().sum().sum())


print("\n=== FINAL DATASET SIZES ===")
print("Kepler:", kepler_final.shape)
print("TESS:", tess_final.shape)


# =========================
# SAVE CLEAN DATA
# =========================

kepler_final.to_csv(
    "data/kepler_clean.csv",
    index=False
)

tess_final.to_csv(
    "data/tess_clean.csv",
    index=False
)

print("\nClean datasets saved successfully.")

# =========================
# OUTLIER ANALYSIS
# =========================

def find_outliers(df, dataset_name):
    print(f"\n=== OUTLIER ANALYSIS: {dataset_name} ===")

    columns = [
        "orbital_period_days",
        "planet_radius_earth",
        "equilibrium_temp_k",
        "insolation_earth",
        "star_temp_k",
        "star_radius_solar"
    ]

    outlier_counts = []

    for column in columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        outlier_counts.append(len(outliers))

        print(f"\n{column}")
        print("  Lower bound:", round(lower_bound, 2))
        print("  Upper bound:", round(upper_bound, 2))
        print("  Outliers:", len(outliers))

    return columns, outlier_counts


kepler_columns, kepler_outliers = find_outliers(kepler_final, "KEPLER")
tess_columns, tess_outliers = find_outliers(tess_final, "TESS")

positions = list(range(len(kepler_columns)))
bar_width = 0.35

plt.figure(figsize=(11, 6))
plt.bar(
    [x - bar_width / 2 for x in positions],
    kepler_outliers,
    width=bar_width,
    label="Kepler"
)
plt.bar(
    [x + bar_width / 2 for x in positions],
    tess_outliers,
    width=bar_width,
    label="TESS"
)

plt.xticks(positions, kepler_columns, rotation=25, ha="right")
plt.xlabel("Feature")
plt.ylabel("Number of IQR Outliers")
plt.title("IQR Outlier Comparison: Kepler vs TESS")
plt.legend()
plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "06_iqr_outlier_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# =========================
# BASIC ANALYSIS
# =========================

print("\n==============================")
print("       EXOPLANET EDA")
print("==============================")

print("\nTotal records:")
print("Kepler:", len(kepler_final))
print("TESS:", len(tess_final))
print("Combined:", len(kepler_final) + len(tess_final))


# =========================
# 1. KEPLER STATUS
# =========================

print("\n=== KEPLER CLASSIFICATION ===")
print(kepler_final["status"].value_counts())


# =========================
# 2. TESS STATUS
# =========================

print("\n=== TESS CLASSIFICATION ===")
print(tess_final["status"].value_counts())


# =========================
# 3. KEPLER PLANET RADIUS
# =========================

plt.figure(figsize=(8, 5))

plt.hist(
    kepler_final["planet_radius_earth"],
    bins=50
)

plt.xlabel("Planet Radius (Earth radii)")
plt.ylabel("Number of Objects")
plt.title("Kepler: Planet Radius Distribution")

plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "01_planet_radius_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# =========================
# 4. ORBITAL PERIOD
# =========================

plt.figure(figsize=(8, 5))

plt.hist(
    kepler_final["orbital_period_days"],
    bins=50
)

plt.xlabel("Orbital Period (days)")
plt.ylabel("Number of Objects")
plt.title("Kepler: Orbital Period Distribution")

plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "02_orbital_period_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# =========================
# 5. RADIUS VS ORBITAL PERIOD
# =========================

plt.figure(figsize=(8, 5))

plt.scatter(
    kepler_final["orbital_period_days"],
    kepler_final["planet_radius_earth"],
    alpha=0.4
)

plt.xlabel("Orbital Period (days)")
plt.ylabel("Planet Radius (Earth radii)")
plt.title("Kepler: Planet Radius vs Orbital Period")

plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "03_radius_vs_orbital_period.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# =========================
# 6. STELLAR TEMP VS PLANET TEMP
# =========================

plt.figure(figsize=(8, 5))

plt.scatter(
    kepler_final["star_temp_k"],
    kepler_final["equilibrium_temp_k"],
    alpha=0.4
)

plt.xlabel("Star Temperature (K)")
plt.ylabel("Planet Equilibrium Temperature (K)")
plt.title("Stellar Temperature vs Planet Temperature")

plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "04_stellar_vs_planet_temperature.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# =========================
# 7. INSOLATION VS TEMPERATURE
# =========================

plt.figure(figsize=(8, 5))

plt.scatter(
    kepler_final["insolation_earth"],
    kepler_final["equilibrium_temp_k"],
    alpha=0.4
)

plt.xlabel("Insolation (Earth = 1)")
plt.ylabel("Equilibrium Temperature (K)")
plt.title("Insolation vs Planet Temperature")

plt.tight_layout()
plt.savefig(EDA_FIGURE_DIR / "05_insolation_vs_temperature.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


print("\n==============================")
print("       EDA COMPLETE")
print("==============================")

print("\n===================================")
print("       EXOPLANET EDA SUMMARY")
print("===================================")

print("Total Kepler records:", len(kepler_final))
print("Total TESS records:", len(tess_final))
print("Total records:", len(kepler_final) + len(tess_final))

print("\nKepler status:")
print(kepler_final["status"].value_counts())

print("\nTESS status:")
print(tess_final["status"].value_counts())

print("\nAverage Kepler planet radius:",
      round(kepler_final["planet_radius_earth"].mean(), 2),
      "Earth radii")

print("Average Kepler orbital period:",
      round(kepler_final["orbital_period_days"].mean(), 2),
      "days")

print("Average Kepler equilibrium temperature:",
      round(kepler_final["equilibrium_temp_k"].mean(), 2),
      "K")

print("\n===================================")
print("          EDA COMPLETE")
print("===================================")

# ===================================
# MACHINE LEARNING - DATA PREPARATION
# ===================================

print("\n===================================")
print("   MACHINE LEARNING PREPARATION")
print("===================================")

# Features that will be given to the ML model
features = [
    "planet_radius_earth",
    "orbital_period_days",
    "equilibrium_temp_k",
    "insolation_earth",
    "star_temp_k",
    "star_radius_solar",
    "signal_to_noise",
    "star_magnitude"
]

# Target variable
target = "status"

# Create X (input features) and y (target)
X = kepler_final[features].copy()
y = kepler_final[target].copy()

print("\nFeatures:")
print(features)

print("\nTarget:")
print(target)

print("\nOriginal classes:")
print(y.value_counts())


# Remove rows where the target is missing
valid_rows = y.notna()

X = X[valid_rows]
y = y[valid_rows]


# Remove any remaining missing values in features
X = X.fillna(X.median())


print("\nData prepared for machine learning")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClasses after cleaning:")
print(y.value_counts())

# ===================================
# TRAIN / TEST SPLIT
# ===================================

from sklearn.model_selection import train_test_split

print("\n===================================")
print("       TRAIN / TEST SPLIT")
print("===================================")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ===================================
# MODEL 1: LOGISTIC REGRESSION
# ===================================

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("\n===================================")
print("    LOGISTIC REGRESSION MODEL")
print("===================================")

# Create the model
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

# Train the model
print("\nTraining Logistic Regression...")
logistic_model.fit(X_train, y_train)

# Predict classifications for unseen test data
y_pred_lr = logistic_model.predict(X_test)

# Evaluate the model
print("\n=== LOGISTIC REGRESSION RESULTS ===")

print("Accuracy:",
      round(accuracy_score(y_test, y_pred_lr), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))

# Display confusion matrix
cm_lr = confusion_matrix(
    y_test,
    y_pred_lr,
    labels=logistic_model.classes_
)

display_lr = ConfusionMatrixDisplay(
    confusion_matrix=cm_lr,
    display_labels=logistic_model.classes_
)

display_lr.plot(xticks_rotation=45)
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nLogistic Regression completed!")


# ===================================
# MODEL 2: DECISION TREE
# ===================================

from sklearn.tree import DecisionTreeClassifier

print("\n===================================")
print("       DECISION TREE MODEL")
print("===================================")

# Create the model
tree_model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

# Train the model
print("\nTraining Decision Tree...")
tree_model.fit(X_train, y_train)

# Predict classifications for unseen test data
y_pred_tree = tree_model.predict(X_test)

# Evaluate the model
print("\n=== DECISION TREE RESULTS ===")

print("Accuracy:",
      round(accuracy_score(y_test, y_pred_tree), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_tree,
    zero_division=0
))

# Display confusion matrix
cm_tree = confusion_matrix(
    y_test,
    y_pred_tree,
    labels=tree_model.classes_
)

display_tree = ConfusionMatrixDisplay(
    confusion_matrix=cm_tree,
    display_labels=tree_model.classes_
)

display_tree.plot(xticks_rotation=45)
plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nDecision Tree completed!")


# ===================================
# MODEL 3: RANDOM FOREST
# ===================================

from sklearn.ensemble import RandomForestClassifier

print("\n===================================")
print("       RANDOM FOREST MODEL")
print("===================================")

# Create the model
forest_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train the model
print("\nTraining Random Forest...")
forest_model.fit(X_train, y_train)

# Predict classifications for unseen test data
y_pred_rf = forest_model.predict(X_test)

# Evaluate the model
print("\n=== RANDOM FOREST RESULTS ===")

print("Accuracy:",
      round(accuracy_score(y_test, y_pred_rf), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_rf,
    zero_division=0
))

# Display confusion matrix
cm_rf = confusion_matrix(
    y_test,
    y_pred_rf,
    labels=forest_model.classes_
)

display_rf = ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=forest_model.classes_
)

display_rf.plot(xticks_rotation=45)
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nRandom Forest completed!")

# ===================================
# RANDOM FOREST: FEATURE IMPORTANCE
# ===================================

print("\n===================================")
print("     RANDOM FOREST FEATURE IMPORTANCE")
print("===================================")

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": forest_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Random Forest - Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("data/feature_importance.png", dpi=300)
plt.show()

importance_df.to_csv(
    "data/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")


# ===================================
# MODEL COMPARISON
# ===================================

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

print("\n===================================")
print("       MODEL COMPARISON")
print("===================================")

models = {
    "Logistic Regression": y_pred_lr,
    "Decision Tree": y_pred_tree,
    "Random Forest": y_pred_rf
}

comparison_results = []

for model_name, predictions in models.items():
    comparison_results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro Precision": precision_score(
            y_test, predictions, average="macro",
            zero_division=0
        ),
        "Macro Recall": recall_score(
            y_test, predictions, average="macro",
            zero_division=0
        ),
        "Macro F1": f1_score(
            y_test, predictions, average="macro",
            zero_division=0
        ),
        "Weighted F1": f1_score(
            y_test, predictions, average="weighted",
            zero_division=0
        )
    })

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="Macro F1",
    ascending=False
)

print(comparison_df.round(4).to_string(index=False))

comparison_df.to_csv(
    "data/model_comparison.csv",
    index=False
)

print("\nModel comparison saved to data/model_comparison.csv")


# ==========================================
# FINAL CHECK: LEAKAGE-CONTROLLED EVALUATION
# ==========================================

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("\n==========================================")
print(" LEAKAGE-CONTROLLED MODEL EVALUATION")
print("==========================================")

# Use data before median imputation
X_raw = kepler_clean[features].copy()
y_raw = kepler_clean["status"].copy()

# Remove rows without a target label
valid = y_raw.notna()
X_raw = X_raw.loc[valid]
y_raw = y_raw.loc[valid]

# Split before fitting any imputation
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_raw,
    y_raw,
    test_size=0.20,
    random_state=42,
    stratify=y_raw
)

# Define pipelines: imputation is learned from training data only
models_final = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Decision Tree": make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
}

final_results = []

for name, model in models_final.items():
    print(f"\nTraining {name}...")

    model.fit(X_train2, y_train2)
    predictions = model.predict(X_test2)

    final_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test2, predictions),
        "Macro Precision": precision_score(
            y_test2, predictions,
            average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_test2, predictions,
            average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_test2, predictions,
            average="macro", zero_division=0
        ),
        "Weighted F1": f1_score(
            y_test2, predictions,
            average="weighted", zero_division=0
        )
    })

final_comparison = pd.DataFrame(final_results)
final_comparison = final_comparison.sort_values(
    "Macro F1", ascending=False
)

print("\n=== FINAL COMPARISON ===")
print(final_comparison.round(4).to_string(index=False))

final_comparison.to_csv(
    "data/model_comparison_leakage_controlled.csv",
    index=False
)

print("\nSaved to data/model_comparison_leakage_controlled.csv")
print("\nLeakage-controlled evaluation completed.")


# ===================================
# FEATURE AND TARGET CHECK
# ===================================

print("\n===================================")
print("    FEATURE AND TARGET CHECK")
print("===================================")

print("\nTarget class counts:")
print(kepler_clean["status"].value_counts(dropna=False))

print("\nSelected ML features:")
for feature in features:
    print("-", feature)

print("\nMissing values in original ML features:")
print(kepler_clean[features].isnull().sum())

print("\nTarget column is:", "status")

print("\nDiagnostic check completed.")


# ==========================================
# RANDOM FOREST: WITH VS WITHOUT SIGNAL-TO-NOISE
# ==========================================

print("\n==========================================")
print(" SIGNAL-TO-NOISE FEATURE COMPARISON")
print("==========================================")

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Remove signal_to_noise from the feature list
features_without_snr = [
    feature for feature in features
    if feature != "signal_to_noise"
]

# Use the same training and testing observations
X_train_no_snr = X_train2[features_without_snr]
X_test_no_snr = X_test2[features_without_snr]

# Create Random Forest without signal_to_noise
rf_without_snr = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
)

print("\nTraining Random Forest without signal_to_noise...")

# Train the model
rf_without_snr.fit(X_train_no_snr, y_train2)

# Predictions without signal_to_noise
pred_without_snr = rf_without_snr.predict(X_test_no_snr)

# Predictions with signal_to_noise using the existing model
pred_with_snr = models_final["Random Forest"].predict(X_test2)

# Compare both models
snr_comparison = pd.DataFrame([
    {
        "Model": "Random Forest with signal_to_noise",
        "Accuracy": accuracy_score(y_test2, pred_with_snr),
        "Macro F1": f1_score(
            y_test2,
            pred_with_snr,
            average="macro",
            zero_division=0
        )
    },
    {
        "Model": "Random Forest without signal_to_noise",
        "Accuracy": accuracy_score(y_test2, pred_without_snr),
        "Macro F1": f1_score(
            y_test2,
            pred_without_snr,
            average="macro",
            zero_division=0
        )
    }
])

print("\n=== COMPARISON RESULTS ===")
print(snr_comparison.round(4).to_string(index=False))

# Save comparison results
snr_comparison.to_csv(
    "data/signal_to_noise_comparison.csv",
    index=False
)

print("\nResults saved to data/signal_to_noise_comparison.csv")
print("\nSignal-to-noise comparison completed!")


# ==========================================
# FINAL RANDOM FOREST EVALUATION
# ==========================================

print("\n==========================================")
print(" FINAL RANDOM FOREST CLASSIFICATION REPORT")
print("==========================================")

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Get predictions from the leakage-controlled model
final_rf = models_final["Random Forest"]
final_predictions = final_rf.predict(X_test2)

# Class-wise precision, recall and F1-score
print("\n=== CLASSIFICATION REPORT ===")

print(classification_report(
    y_test2,
    final_predictions,
    zero_division=0
))

# Confusion matrix
labels = final_rf.classes_

cm = confusion_matrix(
    y_test2,
    final_predictions,
    labels=labels
)

print("\n=== CONFUSION MATRIX ===")
print("Class order:", list(labels))
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(xticks_rotation=45)
plt.title("Final Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig("data/final_random_forest_confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix saved successfully.")


# ==========================================
# STRATIFIED 5-FOLD CROSS-VALIDATION
# ==========================================

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("\n==========================================")
print(" STRATIFIED 5-FOLD CROSS-VALIDATION")
print("==========================================")

# Use the original data before median imputation
X_cv = kepler_clean[features].copy()
y_cv = kepler_clean["status"].copy()

# Remove observations without a target label
valid = y_cv.notna()
X_cv = X_cv.loc[valid]
y_cv = y_cv.loc[valid]

# Preserve class proportions in each fold
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Imputation is fitted separately within each training fold
cv_models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Decision Tree": make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
}

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "weighted_f1": "f1_weighted"
}

cv_results = []

for name, model in cv_models.items():
    print(f"\nEvaluating {name}...")

    scores = cross_validate(
        model,
        X_cv,
        y_cv,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    cv_results.append({
        "Model": name,
        "Mean Accuracy": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "Mean Macro F1": scores["test_macro_f1"].mean(),
        "Macro F1 Std": scores["test_macro_f1"].std(),
        "Mean Weighted F1": scores["test_weighted_f1"].mean()
    })

cv_comparison = pd.DataFrame(cv_results)

cv_comparison = cv_comparison.sort_values(
    by="Mean Macro F1",
    ascending=False
)

print("\n=== CROSS-VALIDATION RESULTS ===")
print(cv_comparison.round(4).to_string(index=False))

cv_comparison.to_csv(
    "data/cross_validation_results.csv",
    index=False
)

print("\nResults saved to data/cross_validation_results.csv")
print("\n5-fold cross-validation completed!")


# ==========================================
# TESS MACHINE LEARNING: LABEL INSPECTION
# ==========================================

print("\n==========================================")
print(" TESS MACHINE LEARNING - LABEL INSPECTION")
print("==========================================")

print("\nTESS status counts:")
print(tess_clean["status"].value_counts(dropna=False))

print("\nTESS status percentages:")
print(
    (tess_clean["status"].value_counts(normalize=True, dropna=False) * 100)
    .round(2)
    .astype(str)
    .add("%")
)

print("\nTESS missing values in selected ML features:")

tess_features = [
    "planet_radius_earth",
    "orbital_period_days",
    "equilibrium_temp_k",
    "insolation_earth",
    "star_temp_k",
    "star_radius_solar",
    "star_magnitude",
    "star_distance_pc"
]

print(tess_clean[tess_features].isnull().sum())

print("\nTESS label inspection completed.")


# ==========================================
# TESS: PREPARE BINARY CLASSIFICATION DATA
# ==========================================

print("\n==========================================")
print(" TESS BINARY CLASSIFICATION PREPARATION")
print("==========================================")

# Use only clearly defined PC and FP labels
tess_ml = tess_clean[
    tess_clean["status"].isin(["PC", "FP"])
].copy()

# Convert the two classes into binary labels
tess_ml["target"] = tess_ml["status"].map({
    "PC": 1,
    "FP": 0
})

tess_features = [
    "planet_radius_earth",
    "orbital_period_days",
    "equilibrium_temp_k",
    "insolation_earth",
    "star_temp_k",
    "star_radius_solar",
    "star_magnitude",
    "star_distance_pc"
]

X_tess = tess_ml[tess_features].copy()
y_tess = tess_ml["target"].copy()

print("\nSelected TESS records:", len(tess_ml))

print("\nOriginal status counts:")
print(tess_ml["status"].value_counts())

print("\nBinary target counts:")
print("PC (1) - Planetary Candidate:", (y_tess == 1).sum())
print("FP (0) - False Positive:", (y_tess == 0).sum())

print("\nFeature matrix shape:", X_tess.shape)
print("Target shape:", y_tess.shape)

print("\nRemaining missing feature values:")
print(X_tess.isnull().sum())

print("\nTESS binary dataset prepared.")


# ==========================================
# TESS: RANDOM FOREST CLASSIFICATION
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

print("\n==========================================")
print(" TESS RANDOM FOREST MODEL")
print("==========================================")

# Split data: 80% training, 20% testing
X_train_tess, X_test_tess, y_train_tess, y_test_tess = train_test_split(
    X_tess,
    y_tess,
    test_size=0.2,
    random_state=42,
    stratify=y_tess
)

print("\nTraining records:", len(X_train_tess))
print("Testing records:", len(X_test_tess))

# Build a pipeline to handle missing values and train the model
tess_rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train the model
tess_rf_model.fit(X_train_tess, y_train_tess)

# Predict labels for unseen test records
y_pred_tess = tess_rf_model.predict(X_test_tess)

# Evaluate the model
print("\nAccuracy:", round(accuracy_score(y_test_tess, y_pred_tess), 4))

print("\nClassification Report:")
print(classification_report(
    y_test_tess,
    y_pred_tess,
    labels=[0, 1],
    target_names=["False Positive", "Planetary Candidate"],
    zero_division=0
))

# Display confusion matrix
cm_tess = confusion_matrix(y_test_tess, y_pred_tess, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm_tess)

disp_tess = ConfusionMatrixDisplay(
    confusion_matrix=cm_tess,
    display_labels=["False Positive", "Planetary Candidate"]
)

disp_tess.plot()
plt.title("TESS Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nTESS Random Forest evaluation completed.")


# ==========================================
# TESS: FEATURE IMPORTANCE
# ==========================================

print("\n==========================================")
print(" TESS FEATURE IMPORTANCE")
print("==========================================")

# Extract the trained Random Forest from the pipeline
tess_rf = tess_rf_model.named_steps["classifier"]

# Get importance scores for each feature
tess_importance = pd.DataFrame({
    "Feature": tess_features,
    "Importance": tess_rf.feature_importances_
})

tess_importance = tess_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature importance ranking:")
print(tess_importance.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(
    tess_importance["Feature"],
    tess_importance["Importance"]
)
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("TESS Random Forest - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Save the results
tess_importance.to_csv(
    "data/tess_feature_importance.csv",
    index=False
)

print("\nFeature importance saved to data/tess_feature_importance.csv")


# ==========================================
# TESS: 5-FOLD CROSS-VALIDATION
# ==========================================

from sklearn.model_selection import StratifiedKFold, cross_validate

print("\n==========================================")
print(" TESS 5-FOLD CROSS-VALIDATION")
print("==========================================")

tess_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tess_cv_results = cross_validate(
    tess_rf_model,
    X_tess,
    y_tess,
    cv=tess_cv,
    scoring={
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted"
    },
    n_jobs=-1
)

print("\nMean Accuracy:",
      round(tess_cv_results["test_accuracy"].mean(), 4))

print("Accuracy Standard Deviation:",
      round(tess_cv_results["test_accuracy"].std(), 4))

print("Mean Macro F1:",
      round(tess_cv_results["test_macro_f1"].mean(), 4))

print("Macro F1 Standard Deviation:",
      round(tess_cv_results["test_macro_f1"].std(), 4))

print("Mean Weighted F1:",
      round(tess_cv_results["test_weighted_f1"].mean(), 4))

print("\nTESS cross-validation completed.")


# ==========================================
# FINAL: KEPLER VS TESS MODEL COMPARISON
# ==========================================

print("\n==========================================")
print(" FINAL MODEL COMPARISON")
print("==========================================")

final_comparison = pd.DataFrame({
    "Mission": ["Kepler", "TESS"],
    "Classification Task": [
        "Three-class classification",
        "Binary classification (PC vs FP)"
    ],
    "Model": ["Random Forest", "Random Forest"],
    "Test Accuracy (%)": [74.28, 79.51],
    "CV Mean Accuracy (%)": [72.62, 79.38],
    "CV Accuracy Std (%)": [1.20, 1.20],
    "CV Macro F1": [0.7101, 0.7225],
    "CV Weighted F1": [0.7317, 0.8033]
})

print("\n", final_comparison.to_string(index=False))

final_comparison.to_csv(
    "data/final_model_comparison.csv",
    index=False
)

print("\nComparison saved to data/final_model_comparison.csv")


# ==========================================
# KEPLER: SIGNAL-TO-NOISE SENSITIVITY CHECK
# ==========================================

from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

print("\n==========================================")
print(" KEPLER SIGNAL-TO-NOISE SENSITIVITY")
print("==========================================")

# Use the same leakage-controlled train/test split
rf_with_snr = clone(models_final["Random Forest"])
rf_without_snr = clone(models_final["Random Forest"])

# Train using all eight features
rf_with_snr.fit(X_train2, y_train2)
pred_with_snr = rf_with_snr.predict(X_test2)

# Train again after removing signal-to-noise
features_without_snr = [
    feature for feature in features
    if feature != "signal_to_noise"
]

X_train_no_snr = X_train2[features_without_snr]
X_test_no_snr = X_test2[features_without_snr]

rf_without_snr.fit(X_train_no_snr, y_train2)
pred_without_snr = rf_without_snr.predict(X_test_no_snr)

# Compare both models
sensitivity_results = pd.DataFrame({
    "Feature Set": [
        "All features",
        "Without signal_to_noise"
    ],
    "Accuracy": [
        accuracy_score(y_test2, pred_with_snr),
        accuracy_score(y_test2, pred_without_snr)
    ],
    "Macro F1": [
        f1_score(y_test2, pred_with_snr, average="macro"),
        f1_score(y_test2, pred_without_snr, average="macro")
    ]
})

print("\n", sensitivity_results.to_string(index=False))

sensitivity_results.to_csv(
    "data/kepler_snr_sensitivity.csv",
    index=False
)

print("\nSaved to data/kepler_snr_sensitivity.csv")
