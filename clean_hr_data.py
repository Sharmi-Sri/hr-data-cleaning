"""
clean_hr_data.py
Cleans raw_hr_data.csv and writes:
  - cleaned_hr_data.csv / cleaned_hr_data.xlsx  (final dataset)
  - cleaning_log.json                           (counts used in the report)
  - rejected_records.csv                        (rows removed, with reason)
Run:  python clean_hr_data.py
"""
import json
import re
import numpy as np
import pandas as pd

log = {}                                   # collects before/after counts for the report
TODAY = pd.Timestamp("2026-12-06")         # reference date for 'future date' checks

# ------------------------------------------------------------------
# 1. IMPORT - read everything as text so nothing is silently converted
# ------------------------------------------------------------------
df = pd.read_csv("raw_hr_data.csv", dtype=str, keep_default_na=False)
log["rows_raw"] = len(df)
log["cols_raw"] = df.shape[1]

# ------------------------------------------------------------------
# 2. STANDARDISE MISSING-VALUE TOKENS -> NaN
# ------------------------------------------------------------------
df = df.apply(lambda s: s.str.strip())
missing_tokens = ["", "NA", "N/A", "null", "NULL", "None", "nan", "-"]
df = df.replace(missing_tokens, np.nan)
log["missing_before"] = {c: int(v) for c, v in df.isna().sum().items()}

# ------------------------------------------------------------------
# 3. TEXT STANDARDISATION (whitespace, casing, category labels)
# ------------------------------------------------------------------
df["FullName"] = df["FullName"].str.title()
df["Email"] = df["Email"].str.lower()
df["City"] = df["City"].str.title().replace({"Bangalore": "Bengaluru"})

dept_map = {"engineering": "Engineering", "engg": "Engineering", "sales": "Sales", "sales dept": "Sales",
            "hr": "HR", "human resources": "HR", "finance": "Finance", "marketing": "Marketing",
            "operations": "Operations"}
df["Department"] = df["Department"].str.lower().map(dept_map)

gender_map = {"male": "Male", "m": "Male", "female": "Female", "f": "Female"}
df["Gender"] = df["Gender"].str.lower().map(gender_map)

status_map = {"active": "Active", "currently working": "Active",
              "resigned": "Resigned", "quit": "Resigned",
              "terminated": "Terminated", "fired": "Terminated"}
df["EmploymentStatus"] = df["EmploymentStatus"].str.lower().map(status_map)

# ------------------------------------------------------------------
# 4. DUPLICATES - after standardising, exact & near duplicates collapse
# ------------------------------------------------------------------
before = len(df)
exact_dups = df.duplicated(keep="first")
log["exact_duplicates_removed"] = int(exact_dups.sum())
rejected = df[exact_dups].assign(RejectReason="Exact duplicate row")
df = df[~exact_dups]

# Remaining repeats of EmployeeID (same person, formatting differed before step 3)
id_dups = df.duplicated(subset="EmployeeID", keep="first")
log["id_duplicates_removed"] = int(id_dups.sum())
rejected = pd.concat([rejected, df[id_dups].assign(RejectReason="Duplicate EmployeeID")])
df = df[~id_dups]
log["rows_after_dedup"] = len(df)

# ------------------------------------------------------------------
# 5. DATA TYPES
# ------------------------------------------------------------------
# 5a. Salary: strip currency symbols/commas/text, convert to number
# (remove thousands commas first, then extract the number; keeps a leading minus so negatives get caught in step 6.
#  A naive "keep digits and dots" would turn 'Rs. 1,081,000' into '.1081000' -> bug found during testing)
df["AnnualSalary"] = pd.to_numeric(
    df["AnnualSalary"].str.replace(",", "", regex=False).str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")

# 5b. Numeric columns
for c in ["Age", "PerformanceRating", "TrainingHours", "LastPromotionYear"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 5c. Dates: try every format seen in the data; ambiguous dd/mm vs mm/dd -> day-first
def parse_date(x):
    if pd.isna(x):
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%B %d, %Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return pd.to_datetime(x, format=fmt)
        except ValueError:
            continue
    return pd.NaT                                          # impossible date, e.g. 31/02/2015

for c in ["HireDate", "TerminationDate"]:
    parsed = df[c].apply(parse_date)
    log[f"{c}_unparseable"] = int((parsed.isna() & df[c].notna()).sum())
    df[c] = parsed

# ------------------------------------------------------------------
# 6. VALIDITY RULES - invalid values become NaN (not guessed), then flagged
# ------------------------------------------------------------------
invalid = {}
def nullify(mask, col, label):
    invalid[label] = int(mask.sum())
    df.loc[mask, col] = np.nan

nullify((df["Age"] < 18) | (df["Age"] > 70), "Age", "Age outside 18-70")
nullify(df["AnnualSalary"] <= 0, "AnnualSalary", "Salary <= 0")
nullify(~df["PerformanceRating"].between(1, 5) & df["PerformanceRating"].notna(), "PerformanceRating", "Rating outside 1-5")
nullify(df["TrainingHours"] < 0, "TrainingHours", "Negative training hours")
nullify(df["HireDate"] > TODAY, "HireDate", "Hire date in the future")
nullify(df["TerminationDate"] < df["HireDate"], "TerminationDate", "Termination before hire")
nullify(~df["Email"].str.match(r"^[\w.\-]+@[\w\-]+\.[a-z]{2,}$", na=False) & df["Email"].notna(), "Email", "Malformed email")

# Salary outliers: flag with IQR rule within Department (kept, but flagged; 98M is clearly an error -> nullify)
q1 = df.groupby("Department")["AnnualSalary"].transform(lambda s: s.quantile(.25))
q3 = df.groupby("Department")["AnnualSalary"].transform(lambda s: s.quantile(.75))
iqr = q3 - q1
extreme = df["AnnualSalary"] > (q3 + 3 * iqr)
nullify(extreme, "AnnualSalary", "Salary extreme outlier (> Q3 + 3*IQR)")
log["invalid_values_nullified"] = invalid

# ------------------------------------------------------------------
# 7. MISSING-VALUE TREATMENT
# ------------------------------------------------------------------
# Numeric: median imputation per Department (robust to outliers); a flag column preserves what was imputed
for c in ["AnnualSalary", "Age", "TrainingHours"]:
    df[f"{c}_Imputed"] = df[c].isna()
    df[c] = df[c].fillna(df.groupby("Department")[c].transform("median"))
    df[c] = df[c].fillna(df[c].median())
# Rating: ordinal/judgement based - do NOT invent; leave blank & flag
df["PerformanceRating_Missing"] = df["PerformanceRating"].isna()
# Categorical: explicit label rather than guessing
df["Gender"] = df["Gender"].fillna("Not Specified")
# Rows with no department cannot be analysed by department -> labelled 'Unknown'
df["Department"] = df["Department"].fillna("Unknown")
# Missing ManagerID / Email / HireDate left blank (identifiers/dates should not be fabricated)

# Employees with a termination date but status Active (or vice versa) -> reconcile
mismatch = (df["EmploymentStatus"] == "Active") & df["TerminationDate"].notna()
log["status_date_conflicts_fixed"] = int(mismatch.sum())
df.loc[mismatch, "EmploymentStatus"] = "Resigned"       # a recorded exit date is stronger evidence

# ------------------------------------------------------------------
# 8. FEATURE DERIVATION & FINAL TYPES
# ------------------------------------------------------------------
end = df["TerminationDate"].fillna(TODAY)
df["TenureYears"] = ((end - df["HireDate"]).dt.days / 365.25).round(2)
for c in ["Age", "TrainingHours", "LastPromotionYear", "AnnualSalary", "PerformanceRating"]:
    df[c] = df[c].round().astype("Int64")
for c in ["Department", "Gender", "EmploymentStatus", "City", "JobTitle"]:
    df[c] = df[c].astype("category")

df = df.sort_values("EmployeeID").reset_index(drop=True)

# ------------------------------------------------------------------
# 9. VALIDATION - assertions must pass or the script stops
# ------------------------------------------------------------------
assert df["EmployeeID"].is_unique
assert df["Age"].between(18, 70).all()
assert (df["AnnualSalary"] > 0).all()
assert df["PerformanceRating"].dropna().between(1, 5).all()
assert (df["TrainingHours"] >= 0).all()
assert not (df["TerminationDate"] < df["HireDate"]).any()
assert set(df["EmploymentStatus"].dropna().unique()) <= {"Active", "Resigned", "Terminated"}
assert set(df["Gender"].unique()) <= {"Male", "Female", "Not Specified"}

log["rows_clean"] = len(df)
log["cols_clean"] = df.shape[1]
log["missing_after"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
log["summary_numeric"] = df[["Age", "AnnualSalary", "PerformanceRating", "TrainingHours", "TenureYears"]].astype(float).describe().round(2).to_dict()
log["dept_counts"] = df["Department"].value_counts().to_dict()
log["status_counts"] = df["EmploymentStatus"].value_counts().to_dict()
log["gender_counts"] = df["Gender"].value_counts().to_dict()
log["median_salary_by_dept"] = df.groupby("Department", observed=True)["AnnualSalary"].median().astype(int).to_dict()
log["avg_rating_by_dept"] = df.groupby("Department", observed=True)["PerformanceRating"].apply(lambda s: round(s.astype(float).mean(), 2)).to_dict()

# ------------------------------------------------------------------
# 10. EXPORT
# ------------------------------------------------------------------
df.to_csv("cleaned_hr_data.csv", index=False)
df.to_excel("cleaned_hr_data.xlsx", index=False)
rejected.to_csv("rejected_records.csv", index=False)
with open("cleaning_log.json", "w") as f:
    json.dump(log, f, indent=2, default=str)
print(json.dumps(log, indent=2, default=str))
