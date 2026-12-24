
from pathlib import Path
import pandas as pd

ROOT = Path.home() / "Desktop" / "CENG464_Project"
DATA = ROOT / "data"

clean = pd.read_csv(DATA / "nsch_clean_v2.csv")
audit = pd.read_csv(DATA / "variable_audit.csv")

print("\n===== DATA DICTIONARY / AUDIT COLUMNS =====")
print(audit.columns.tolist())

print("\n===== FORMTYPE AUDIT RECORD =====")
if "variable" in audit.columns:
    print(audit[audit["variable"].astype(str).str.upper() == "FORMTYPE"].to_string(index=False))
else:
    print("No 'variable' column found.")

print("\n===== FORMTYPE VALUES =====")
print(clean["FORMTYPE"].value_counts(dropna=False).sort_index())

print("\n===== FORMTYPE MISSINGNESS =====")
print("Missing:", int(clean["FORMTYPE"].isna().sum()))
print("Total:", len(clean))

print("\n===== CSV FILES IN DATA DIRECTORY =====")
for file in sorted(DATA.glob("*.csv")):
    print(file.name)

print("\n===== FORM-DEPENDENT MISSINGNESS: SELECTED FEATURES =====")
features = [
    "sys0to11care2_23", "Transition_23", "ENGAGE_PICKY",
    "BODYIMAGE", "K6Q10", "K6Q40", "TimeAlone_23",
    "HOURSLEEP05", "HANDS"
]

for col in features:
    if col not in clean.columns:
        continue

    print(f"\n{col}")
    table = pd.crosstab(
        clean["FORMTYPE"],
        clean[col].isna(),
        normalize="index"
    )
    print(table.rename(columns={False: "Observed", True: "Missing"}).round(3))

print("\nINSPECTION COMPLETE")
