
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.home() / "Desktop" / "CENG464_Project"
sys.path.insert(0, str(ROOT / "clustering" / "scripts"))

from preprocess import load_inputs, cv_splits

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

train_idx, test_idx = next(cv_splits(folds))[1]
X_train = X.iloc[train_idx].reset_index(drop=True)

if "FORMTYPE" not in X_train.columns:
    raise ValueError("FORMTYPE column not found")

form = X_train["FORMTYPE"].fillna("__MISSING__").astype(str)

print("\nFORMTYPE COUNTS")
print(form.value_counts(dropna=False))

print("\nFORMTYPE VS MISSINGNESS")

rows = []

for col in X_train.columns:
    if col == "FORMTYPE":
        continue

    missing = X_train[col].isna()

    rates = missing.groupby(form).mean()

    if len(rates) < 2:
        continue

    rows.append({
        "feature": col,
        "overall_missing_rate": missing.mean(),
        "min_form_missing_rate": rates.min(),
        "max_form_missing_rate": rates.max(),
        "missing_rate_difference": rates.max() - rates.min()
    })

result = pd.DataFrame(rows).sort_values(
    "missing_rate_difference",
    ascending=False
)

print("\nTOP 40 FORM-DEPENDENT MISSINGNESS FEATURES")
print(result.head(40).to_string(index=False))

out = ROOT / "clustering" / "results" / "cluster_profiles"
out.mkdir(parents=True, exist_ok=True)

result.to_csv(out / "form_missingness.csv", index=False)

print("\nSAVED:", out / "form_missingness.csv")
print("ANALYSIS COMPLETE")
