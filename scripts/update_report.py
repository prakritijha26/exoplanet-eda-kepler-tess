from pathlib import Path
import pymupdf
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "eda_figures"
SOURCE = DOCS / "Exoplanet_EDA_Full_Report.pdf"
OUTPUT = DOCS / "Exoplanet_EDA_Full_Report_FINAL.pdf"

REGULAR = r"C:\Windows\Fonts\times.ttf"
BOLD = r"C:\Windows\Fonts\timesbd.ttf"

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)
if OUTPUT.exists():
    raise FileExistsError(f"Output already exists: {OUTPUT}")

for name in [
    "01_planet_radius_distribution.png",
    "02_orbital_period_distribution.png",
    "03_radius_vs_orbital_period.png",
    "04_stellar_vs_planet_temperature.png",
    "05_insolation_vs_temperature.png",
    "06_iqr_outlier_comparison.png",
]:
    if not (FIGURES / name).exists():
        raise FileNotFoundError(FIGURES / name)

def redact(page, rect):
    page.add_redact_annot(pymupdf.Rect(rect), fill=(1, 1, 1))
    page.apply_redactions(images=2)

def add_text(page, rect, text, font="TNR", size=10.5, align=0):
    fontfile = BOLD if font == "TNRB" else REGULAR
    spare = page.insert_textbox(
        pymupdf.Rect(rect), text, fontname=font, fontfile=fontfile,
        fontsize=size, color=(0, 0, 0),
        align=align, lineheight=1.18
    )
    if spare < 0:
        raise RuntimeError(f"Text overflow: {text[:70]!r}; spare={spare}")
    return pymupdf.Rect(rect).height - spare

def add_section(page, y, heading, body):
    x, width = 57.6, 498
    h = add_text(page, (x, y, x + width, y + 20), heading,
                 "TNRB", 11.5)
    y += h + 2
    h = add_text(page, (x, y, x + width, y + 155), body,
                 "TNR", 10.5)
    return y + h + 7

def add_header_footer(page, number):
    page.insert_font(fontname="TNR", fontfile=REGULAR)
    page.insert_font(fontname="TNRB", fontfile=BOLD)
    redact(page, (245, 738, 365, 761))
    add_text(page, (245, 741, 365, 758), f"Page {number}",
             "TNR", 10.6, align=1)

# Load authoritative evaluation results.
kepler_cv = pd.read_csv(REPORTS / "kepler_cv_results.csv")
tess_cv = pd.read_csv(REPORTS / "tess_cv_results.csv")
kepler_imp = pd.read_csv(REPORTS / "kepler_feature_importance.csv")
tess_imp = pd.read_csv(REPORTS / "tess_feature_importance.csv")

def cv_value(df, model, column):
    row = df.loc[df["Model"] == model]
    if row.empty:
        raise ValueError(f"Missing model: {model}")
    return float(row.iloc[0][column])

k_acc = cv_value(kepler_cv, "Random Forest", "CV Mean Accuracy")
k_sd = cv_value(kepler_cv, "Random Forest", "CV Accuracy Std")
k_f1 = cv_value(kepler_cv, "Random Forest", "CV Mean Macro F1")
k_weighted = cv_value(kepler_cv, "Random Forest", "CV Mean Weighted F1")
t_acc = cv_value(tess_cv, "Random Forest", "CV Mean Accuracy")
t_sd = cv_value(tess_cv, "Random Forest", "CV Accuracy Std")
t_f1 = cv_value(tess_cv, "Random Forest", "CV Mean Macro F1")
t_weighted = cv_value(tess_cv, "Random Forest", "CV Mean Weighted F1")

def pct(value):
    return f"{value * 100:.2f}%"

def importance_text(df, mapping):
    return ", ".join(
        f"{mapping.get(row.Feature, row.Feature)} ({row.Importance * 100:.2f}%)"
        for row in df.itertuples()
    )

k_names = {
    "koi_model_snr": "signal-to-noise ratio",
    "koi_prad": "planet radius",
    "koi_period": "orbital period",
    "koi_insol": "insolation",
    "koi_teq": "equilibrium temperature",
    "koi_steff": "stellar temperature",
    "koi_srad": "stellar radius",
    "koi_kepmag": "Kepler magnitude",
}
t_names = {
    "st_tmag": "stellar magnitude",
    "pl_rade": "planet radius",
    "pl_orbper": "orbital period",
    "pl_eqt": "equilibrium temperature",
    "pl_insol": "insolation",
    "st_dist": "stellar distance",
    "st_rad": "stellar radius",
    "st_teff": "stellar temperature",
}

# Open source PDF and register fonts on edited pages.
doc = pymupdf.open(SOURCE)

# Page 8: replace results text with updated, concise content.
page8 = doc[7]
page8.insert_font(fontname="TNR", fontfile=REGULAR)
page8.insert_font(fontname="TNRB", fontfile=BOLD)
redact(page8, (52, 49, 560, 714))

y = 51
add_text(page8, (57.6, y, 556, y + 23),
         "4. Experimental Analysis and Results Discussion",
         "TNRB", 15)
y += 31

sections = [
    ("4.1 EDA",
     "The six EDA plots examine planet-radius and orbital-period distributions, "
     "planet radius versus orbital period, stellar versus equilibrium temperature, "
     "insolation versus temperature, and IQR-based outlier counts across six "
     "measurements. The plots are presented on the following pages."),
    ("4.2 Kepler model comparison",
     "Random Forest achieved 74.28% test accuracy, 0.7243 macro precision, "
     "0.7531 macro recall, 0.7289 macro F1, and 0.7496 weighted F1. Decision "
     "Tree achieved 69.99% accuracy and 0.6899 macro F1; Logistic Regression "
     "achieved 58.55% accuracy and 0.5555 macro F1."),
    ("4.3 Kepler class-level errors",
     "Random Forest recall was 0.72 for CANDIDATE, 0.84 for CONFIRMED, and "
     "0.70 for FALSE POSITIVE. Candidate precision was 0.52; false-positive "
     "precision was 0.88. The confusion matrix includes 204 false positives "
     "predicted as candidates and 91 predicted as confirmed."),
    ("4.4 Kepler cross-validation",
     f"Five-fold cross-validation gave Random Forest mean accuracy {pct(k_acc)} "
     f"(SD {k_sd * 100:.2f} percentage points), macro F1 {k_f1:.4f}, and "
     f"weighted F1 {k_weighted:.4f}. Decision Tree achieved "
     f"{pct(cv_value(kepler_cv, 'Decision Tree', 'CV Mean Accuracy'))} mean "
     f"accuracy; Logistic Regression achieved "
     f"{pct(cv_value(kepler_cv, 'Logistic Regression', 'CV Mean Accuracy'))}."),
    ("4.5 TESS binary classification",
     "The TESS Random Forest achieved 79.51% test accuracy. Candidate precision "
     "and recall were 0.90 and 0.83; false-positive precision and recall were "
     "0.51 and 0.65. The confusion matrix contains 169 correctly classified "
     "false positives, 805 correctly classified candidates, 91 false positives "
     "predicted as candidates, and 160 candidates predicted as false positives."),
    ("4.6 TESS cross-validation",
     f"The TESS Random Forest achieved mean cross-validation accuracy "
     f"{pct(t_acc)} (SD {t_sd * 100:.2f} percentage points), macro F1 "
     f"{t_f1:.4f} (SD {float(tess_cv.iloc[0]['CV Macro F1 Std']):.4f}), "
     f"and weighted F1 {t_weighted:.4f}. Cross-validation is not external "
     f"validation."),
    ("4.7 Feature importance and sensitivity",
     f"Kepler Random Forest importance was led by "
     f"{importance_text(kepler_imp, k_names)}. TESS importance was led by "
     f"{importance_text(tess_imp, t_names)}. These model-specific scores are "
     f"not causal effects. Removing signal-to-noise ratio reduced Kepler test "
     f"accuracy from 74.28% to 69.94% and macro F1 from 0.7289 to 0.6711. "
     f"This indicates model dependence on the feature, but does not by itself "
     f"establish leakage."),
]
for heading, body in sections[:4]:
    y = add_section(page8, y, heading, body)

if y > 710:
    raise RuntimeError(f"Page 8 content extends too far: y={y:.1f}")

# Add a continuation page for Sections 4.5?4.7.
continuation = doc.new_page(pno=8, width=612, height=792)
continuation.insert_font(fontname="TNR", fontfile=REGULAR)
continuation.insert_font(fontname="TNRB", fontfile=BOLD)
add_text(continuation, (57.6, 30, 554.4, 49),
         "EXPLORATORY DATA ANALYSIS OF EXOPLANET DATA", "TNRB", 8)
add_text(continuation, (57.6, 59, 555, 82),
         "4. Experimental Analysis and Results Discussion (continued)",
         "TNRB", 13)
y_cont = 91
for heading, body in sections[4:]:
    y_cont = add_section(continuation, y_cont, heading, body)

if y_cont > 710:
    raise RuntimeError(
        f"Continuation page content extends too far: y={y_cont:.1f}"
    )

# Page 9: update mission comparison.
page9 = doc[9]
page9.insert_font(fontname="TNR", fontfile=REGULAR)
page9.insert_font(fontname="TNRB", fontfile=BOLD)
redact(page9, (52, 49, 560, 137))
add_text(page9, (57.6, 51, 556, 72),
         "4.8 Mission comparison and limitations", "TNRB", 11.5)
comparison = (
    f"TESS test accuracy was 79.51% versus Kepler's 74.28%; cross-validation "
    f"accuracy was {pct(t_acc)} versus {pct(k_acc)}. These figures are not "
    f"directly comparable: Kepler uses three classes and TESS two, with "
    f"different class distributions and feature sets. Both models reproduce "
    f"catalogue labels, not independently confirmed planetary status. "
    f"Within-dataset validation does not establish cross-mission generalisation."
)
add_text(page9, (57.6, 75, 556, 135), comparison, "TNR", 10.5)

# Page 11: replace the old cross-validation accuracy chart.
chart_path = REPORTS / "updated_cv_accuracy.png"
fig, ax = plt.subplots(figsize=(8.0, 4.2))
labels = ["Kepler Random Forest", "TESS Random Forest"]
means = [k_acc * 100, t_acc * 100]
errors = [k_sd * 100, t_sd * 100]
bars = ax.bar(labels, means, yerr=errors, capsize=7)
ax.set_ylabel("Mean accuracy (%)")
ax.set_title("Five-fold cross-validation accuracy (mean ± 1 SD)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.25)
ax.bar_label(bars, fmt="%.2f%%", padding=4)
fig.tight_layout()
fig.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close(fig)

page11 = doc[11]
old_chart_rect = pymupdf.Rect(97.2, 50.4, 514.7, 279.5)
redact(page11, old_chart_rect)
page11.insert_image(old_chart_rect, filename=str(chart_path), keep_proportion=True)

# Page 13: update conclusion and stale future-work wording.
page13 = doc[13]
page13.insert_font(fontname="TNR", fontfile=REGULAR)
page13.insert_font(fontname="TNRB", fontfile=BOLD)
redact(page13, (52, 49, 560, 320))
add_text(page13, (57.6, 51, 556, 82),
         "5. Conclusion and Future Work", "TNRB", 15)
y = 91
conclusion = (
    "This project combined EDA and supervised machine learning to examine "
    "selected Kepler and TESS catalogue records. The six EDA plots provide "
    "visual inspection of distributions, relationships, and potential outliers."
)
h = add_text(page13, (57.6, y, 555, y + 65), conclusion, "TNR", 11)
y += h + 9
conclusion2 = (
    f"Among the tested Kepler models, Random Forest performed best, with "
    f"74.28% test accuracy and macro F1 of 0.7289. The TESS binary Random "
    f"Forest achieved 79.51% test accuracy, with stronger recall for "
    f"candidates than false positives. Five-fold cross-validation mean "
    f"accuracy was {pct(k_acc)} for Kepler and {pct(t_acc)} for TESS. "
    f"Removing signal-to-noise ratio reduced Kepler accuracy by 4.34 "
    f"percentage points; this sensitivity does not establish leakage."
)
h = add_text(page13, (57.6, y, 555, y + 100), conclusion2, "TNR", 11)
y += h + 9
conclusion3 = (
    "The missions use different classification tasks and catalogue labels; "
    "their scores are not directly comparable and do not establish independent "
    "planet confirmation. Random splits and within-mission cross-validation "
    "do not demonstrate cross-mission generalisation. These models are "
    "exploratory baselines, not tools that independently confirm exoplanets."
)
add_text(page13, (57.6, y, 555, 315), conclusion3, "TNR", 11)

# Update Section 5.2 future work on page 13.
redact(page13, (52, 422, 560, 490))
add_text(page13, (57.6, 427, 555, 447), "5.2 Future work", "TNRB", 11.5)
future = (
    "Future work includes harmonising labels, testing transfer across missions, "
    "comparing additional algorithms, examining calibration and class imbalance, "
    "and validating predictions against independent vetting evidence."
)
add_text(page13, (57.6, 449, 555, 490), future, "TNR", 10.5)

# Insert two EDA pages immediately after the revised results page.
plot_info = [
    ("01_planet_radius_distribution.png", "EDA Plot 1. Planet-radius distribution"),
    ("02_orbital_period_distribution.png", "EDA Plot 2. Orbital-period distribution"),
    ("03_radius_vs_orbital_period.png", "EDA Plot 3. Planet radius versus orbital period"),
    ("04_stellar_vs_planet_temperature.png", "EDA Plot 4. Stellar versus equilibrium temperature"),
    ("05_insolation_vs_temperature.png", "EDA Plot 5. Insolation versus equilibrium temperature"),
    ("06_iqr_outlier_comparison.png", "EDA Plot 6. IQR-based outlier counts by measurement"),
]

for page_offset in range(2):
    pno = 9 + page_offset
    page = doc.new_page(pno=pno, width=612, height=792)
    page.insert_font(fontname="TNR", fontfile=REGULAR)
    page.insert_font(fontname="TNRB", fontfile=BOLD)
    page.draw_line((57.6, 48), (554.4, 48), color=(0.65, 0.65, 0.65), width=0.5)
    add_text(page, (57.6, 59, 555, 85),
             "4.1 Exploratory Data Analysis", "TNRB", 15)
    for j in range(3):
        filename, caption = plot_info[page_offset * 3 + j]
        top = 95 + j * 210
        image_rect = pymupdf.Rect(88, top, 524, top + 165)
        page.insert_image(image_rect, filename=str(FIGURES / filename),
                          keep_proportion=True)
        add_text(page, (88, top + 168, 524, top + 190),
                 caption, "TNR", 10, align=1)

# Remove the final internal guide/checklist page.
doc.delete_page(len(doc) - 1)

# Renumber all page footers after insertion and deletion.
for i, page in enumerate(doc):
    add_header_footer(page, i + 1)

doc.set_metadata({
    "title": "Exploratory Data Analysis of Exoplanet Data",
    "subject": "Kepler and TESS exploratory analysis and classification",
    "author": "Project report",
})
doc.save(OUTPUT, garbage=4, deflate=True)
doc.close()

print(f"Created: {OUTPUT}")
print(f"Pages: {pymupdf.open(OUTPUT).page_count}")
print(f"Updated CV chart: {chart_path}")



