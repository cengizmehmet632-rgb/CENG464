
from pathlib import Path
import sys
import pandas as pd

ROOT = Path.home() / "Desktop" / "CENG464_Project"
sys.path.insert(0, str(ROOT / "clustering" / "scripts"))

from preprocess import load_inputs

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

clean = pd.read_csv(ROOT / "data" / "nsch_clean_v2.csv")
form = clean["FORMTYPE"].reset_index(drop=True)

if len(X) != len(form):
    raise ValueError("X and FORMTYPE row counts do not match.")

rows = []

for col in X.columns:
    rates = X[col].isna().groupby(form).mean()

    row = {
        "feature": col,
        "missing_form1": rates.get(1, float("nan")),
        "missing_form2": rates.get(2, float("nan")),
        "missing_form3": rates.get(3, float("nan")),
    }

    observed = [1 - rates.get(k, 1.0) for k in [1, 2, 3]]

    row["min_observed_rate"] = min(observed)
    row["max_observed_rate"] = max(observed)
    row["observed_rate_difference"] = max(observed) - min(observed)

    row["common_80"] = row["min_observed_rate"] >= 0.80
    row["common_90"] = row["min_observed_rate"] >= 0.90

    row["strong_form_dependency"] = (
        max(row["missing_form1"], row["missing_form2"],
            row["missing_form3"]) >= 0.95
        and min(row["missing_form1"], row["missing_form2"],
                row["missing_form3"]) <= 0.20
    )

    rows.append(row)

result = pd.DataFrame(rows)

out = ROOT / "clustering" / "results" / "cluster_profiles"
out.mkdir(parents=True, exist_ok=True)

result.sort_values(
    "observed_rate_difference",
    ascending=False
).to_csv(out / "common_feature_analysis.csv", index=False)

print("\n===== FEATURE COUNTS =====")
print("Total features:", len(result))
print("Common in all forms (80% observed):", int(result["common_80"].sum()))
print("Common in all forms (90% observed):", int(result["common_90"].sum()))
print("Strong form-dependent features:", int(result["strong_form_dependency"].sum()))

print("\n===== COMMON FEATURES (80%) =====")
print(
    result.loc[result["common_80"], [
        "feature", "min_observed_rate",
        "max_observed_rate", "observed_rate_difference"
    ]].sort_values("min_observed_rate", ascending=False).to_string(index=False)
)

print("\n===== STRONG FORM-DEPENDENT FEATURES =====")
print(
    result.loc[result["strong_form_dependency"], [
        "feature", "missing_form1", "missing_form2", "missing_form3"
    ]].head(40).to_string(index=False)
)

print("\nSAVED:", out / "common_feature_analysis.csv")
print("COMMON FEATURE ANALYSIS COMPLETE")
