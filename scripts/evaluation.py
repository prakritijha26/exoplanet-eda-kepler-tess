import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

os.makedirs("reports", exist_ok=True)

print("=" * 60)
print("REVISED EXOPLANET CLASSIFICATION EVALUATION")
print("=" * 60)

# ==================================================
# LOAD ORIGINAL DATA
# ==================================================

kepler = pd.read_csv(
    "data/cumulative_2026.09.22_21.11.48.csv",
    comment="#",
    engine="python"
)

tess = pd.read_csv(
    "data/TOI_2026.09.22_21.16.16.csv",
    comment="#",
    engine="python"
)

print("\nOriginal dataset shapes:")
print("Kepler:", kepler.shape)
print("TESS:", tess.shape)

# ==================================================
# DEFINE FEATURES AND TARGETS
# ==================================================

kepler_features = [
    "koi_prad",
    "koi_period",
    "koi_teq",
    "koi_insol",
    "koi_steff",
    "koi_srad",
    "koi_model_snr",
    "koi_kepmag"
]

tess_features = [
    "pl_rade",
    "pl_orbper",
    "pl_eqt",
    "pl_insol",
    "st_teff",
    "st_rad",
    "st_tmag",
    "st_dist"
]

# Kepler: three-class classification
kepler_data = kepler[kepler_features + ["koi_disposition"]].copy()
kepler_data = kepler_data.dropna(subset=["koi_disposition"])

X_kepler = kepler_data[kepler_features]
y_kepler = kepler_data["koi_disposition"]

# TESS: binary classification, PC vs FP
tess_data = tess[
    tess_features + ["tfopwg_disp"]
].copy()

tess_data = tess_data[
    tess_data["tfopwg_disp"].isin(["PC", "FP"])
].copy()

X_tess = tess_data[tess_features]
y_tess = tess_data["tfopwg_disp"]

print("\nKepler eligible records:", len(kepler_data))
print("\nKepler class distribution:")
print(y_kepler.value_counts())

print("\nTESS eligible records:", len(tess_data))
print("\nTESS class distribution:")
print(y_tess.value_counts())

# ==================================================
# MODEL DEFINITIONS
# ==================================================

def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }


def evaluate_models(name, X, y, models):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    # Split before fitting any preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_rows = []
    test_rows = []
    fitted_models = {}

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        # Cross-validation uses training data only
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "macro_f1": "f1_macro",
                "weighted_f1": "f1_weighted"
            },
            n_jobs=1
        )

        cv_rows.append({
            "Model": model_name,
            "CV Mean Accuracy": cv_scores["test_accuracy"].mean(),
            "CV Accuracy Std": cv_scores["test_accuracy"].std(),
            "CV Mean Macro F1": cv_scores["test_macro_f1"].mean(),
            "CV Macro F1 Std": cv_scores["test_macro_f1"].std(),
            "CV Mean Weighted F1": cv_scores["test_weighted_f1"].mean()
        })

        # Fit on the complete training set
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        fitted_models[model_name] = model

        test_rows.append({
            "Model": model_name,
            "Test Accuracy": accuracy_score(y_test, predictions),
            "Test Macro Precision": precision_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
            "Test Macro Recall": recall_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
            "Test Macro F1": f1_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
            "Test Weighted F1": f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        })

        print("\nTest classification report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=model.classes_
        )

        display.plot(xticks_rotation=45)
        plt.title(f"{name} - {model_name}")
        plt.tight_layout()

        filename = (
            f"reports/{name.lower()}_"
            f"{model_name.lower().replace(' ', '_')}_confusion.png"
        )

        plt.savefig(filename, dpi=300)
        plt.close()

        if model_name == "Random Forest":
            rf = model.named_steps["classifier"]

            importance = pd.DataFrame({
                "Feature": X.columns,
                "Importance": rf.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            )

            importance.to_csv(
                f"reports/{name.lower()}_feature_importance.csv",
                index=False
            )

            print("\nRandom Forest feature importance:")
            print(importance.to_string(index=False))

    cv_results = pd.DataFrame(cv_rows)
    test_results = pd.DataFrame(test_rows)

    cv_results.to_csv(
        f"reports/{name.lower()}_cv_results.csv",
        index=False
    )

    test_results.to_csv(
        f"reports/{name.lower()}_test_results.csv",
        index=False
    )

    print("\nCross-validation results:")
    print(cv_results.round(4).to_string(index=False))

    print("\nHeld-out test results:")
    print(test_results.round(4).to_string(index=False))

    return X_train, X_test, y_train, y_test, fitted_models


# ==================================================
# KEPLER EVALUATION
# ==================================================

kepler_models = build_models()

(
    X_train_k,
    X_test_k,
    y_train_k,
    y_test_k,
    fitted_kepler
) = evaluate_models(
    "Kepler",
    X_kepler,
    y_kepler,
    kepler_models
)

# ==================================================
# KEPLER SIGNAL-TO-NOISE ABLATION
# ==================================================

print("\n" + "=" * 60)
print("KEPLER SIGNAL-TO-NOISE ABLATION")
print("=" * 60)

features_without_snr = [
    feature for feature in kepler_features
    if feature != "koi_model_snr"
]

rf_with_snr = fitted_kepler["Random Forest"]

rf_without_snr = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

rf_without_snr.fit(
    X_train_k[features_without_snr],
    y_train_k
)

pred_with_snr = rf_with_snr.predict(X_test_k)

pred_without_snr = rf_without_snr.predict(
    X_test_k[features_without_snr]
)

ablation = pd.DataFrame([
    {
        "Feature Set": "All features",
        "Accuracy": accuracy_score(y_test_k, pred_with_snr),
        "Macro F1": f1_score(
            y_test_k, pred_with_snr,
            average="macro"
        )
    },
    {
        "Feature Set": "Without signal-to-noise",
        "Accuracy": accuracy_score(y_test_k, pred_without_snr),
        "Macro F1": f1_score(
            y_test_k, pred_without_snr,
            average="macro"
        )
    }
])

print("\nSNR ablation results:")
print(ablation.round(4).to_string(index=False))

ablation.to_csv(
    "reports/kepler_snr_ablation.csv",
    index=False
)

# ==================================================
# TESS EVALUATION
# ==================================================

tess_models = {
    "Random Forest": build_models()["Random Forest"]
}

evaluate_models(
    "TESS",
    X_tess,
    y_tess,
    tess_models
)

# ==================================================
# COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("REVISED EVALUATION COMPLETED")
print("All generated results are in reports/")
print("=" * 60)

