"""
generate_raw_hr_data.py
Creates a SIMULATED, deliberately messy HR dataset (raw_hr_data.csv).
A fixed random seed makes the output reproducible.

Injected data-quality problems (documented so the cleaning can be verified):
  - exact duplicate rows and duplicate employee IDs with re-keyed text
  - missing values (salary, rating, manager, email, etc.)
  - inconsistent text casing / extra whitespace / department spelling variants
  - mixed date formats and impossible dates
  - salary stored as text with currency symbols/commas
  - invalid values (negative salary, age 150, rating 9, tenure inconsistencies)
  - inconsistent gender / employment-status labels
"""
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

N = 1000
first = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Anita", "Karthik", "Meera", "Arjun", "Divya",
         "Rohan", "Kavya", "Suresh", "Lakshmi", "Manoj", "Pooja", "Nikhil", "Isha", "Sanjay", "Deepa"]
last = ["Sharma", "Iyer", "Reddy", "Nair", "Patel", "Singh", "Kumar", "Menon", "Gupta", "Das",
        "Chopra", "Rao", "Joshi", "Mehta", "Pillai"]
depts = {"Engineering": (600000, 2200000), "Sales": (350000, 1500000), "HR": (350000, 1200000),
         "Finance": (450000, 1600000), "Marketing": (400000, 1400000), "Operations": (300000, 1100000)}
titles = {"Engineering": ["Software Engineer", "Senior Engineer", "QA Analyst", "Tech Lead"],
          "Sales": ["Sales Executive", "Account Manager", "Sales Lead"],
          "HR": ["HR Executive", "Recruiter", "HR Manager"],
          "Finance": ["Accountant", "Financial Analyst", "Finance Manager"],
          "Marketing": ["Marketing Executive", "Content Strategist", "Brand Manager"],
          "Operations": ["Operations Associate", "Operations Manager", "Logistics Coordinator"]}
cities = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Delhi", "Pune"]

rows = []
for i in range(N):
    dept = random.choice(list(depts))
    lo, hi = depts[dept]
    age = random.randint(22, 58)
    hire = pd.Timestamp("2008-01-01") + pd.Timedelta(days=random.randint(0, 6200))
    status = random.choices(["Active", "Resigned", "Terminated"], [0.82, 0.14, 0.04])[0]
    term = None
    if status != "Active":
        term = hire + pd.Timedelta(days=random.randint(120, 2500))
        if term > pd.Timestamp("2026-11-30"):
            term = pd.Timestamp("2026-11-30")
    fn, ln = random.choice(first), random.choice(last)
    rows.append({
        "EmployeeID": f"E{1001 + i}",
        "FullName": f"{fn} {ln}",
        "Email": f"{fn.lower()}.{ln.lower()}{i}@company.com",
        "Gender": random.choice(["Male", "Female"]),
        "Age": age,
        "Department": dept,
        "JobTitle": random.choice(titles[dept]),
        "City": random.choice(cities),
        "HireDate": hire,
        "TerminationDate": term,
        "EmploymentStatus": status,
        "AnnualSalary": int(random.uniform(lo, hi) // 1000 * 1000),
        "PerformanceRating": random.choices([1, 2, 3, 4, 5], [0.05, 0.15, 0.45, 0.25, 0.10])[0],
        "TrainingHours": random.randint(0, 80),
        "ManagerID": f"E{random.randint(1001, 1060)}",
        "LastPromotionYear": random.choice([None] + list(range(2012, 2026))),
    })
df = pd.DataFrame(rows)

# ---------- inject mess (everything converted to messy strings first) ----------
raw = df.copy().astype(object)   # object dtype so we can mix numbers, text and blanks
# mixed date formats
def messy_date(d):
    if pd.isna(d):
        return random.choice([None, "", "NA"])
    fmt = random.choice(["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%m/%d/%Y", "%B %d, %Y"])
    return d.strftime(fmt)
raw["HireDate"] = raw["HireDate"].apply(messy_date)
raw["TerminationDate"] = raw["TerminationDate"].apply(messy_date)

# salary as text with symbols
def messy_salary(s):
    r = random.random()
    if r < 0.25:
        return f"₹{s:,}"
    if r < 0.40:
        return f"Rs. {s:,}"
    if r < 0.50:
        return f"{s:,} INR"
    return str(s)
raw["AnnualSalary"] = raw["AnnualSalary"].apply(messy_salary)

# casing / whitespace / label variants
raw["FullName"] = raw["FullName"].apply(lambda x: random.choice([x, x.upper(), x.lower(), f"  {x} ", x + "  "]))
raw["Department"] = raw["Department"].apply(lambda x: random.choice(
    [x, x, x, x.lower(), x.upper(), f" {x}", {"HR": "Human Resources", "Engineering": "Engg", "Sales": "sales dept"}.get(x, x)]))
raw["Gender"] = raw["Gender"].apply(lambda x: random.choice([x, x, x, x[0], x.lower(), x.upper(), "M" if x == "Male" else "F"]))
raw["EmploymentStatus"] = raw["EmploymentStatus"].apply(lambda x: random.choice(
    [x, x, x, x.lower(), x.upper(), {"Active": "Currently Working", "Resigned": "Quit", "Terminated": "Fired"}[x]]))
raw["City"] = raw["City"].apply(lambda x: random.choice([x, x, x, x.lower(), x.upper(), "Bangalore" if x == "Bengaluru" else x]))

# missing values
def blank(col, frac, tokens=(None, "", "N/A", "NA", "null")):
    idx = raw.sample(frac=frac, random_state=sum(map(ord, col))).index  # stable seed (hash() varies per run)
    raw.loc[idx, col] = [random.choice(tokens) for _ in idx]
blank("AnnualSalary", 0.04)
blank("PerformanceRating", 0.06)
blank("ManagerID", 0.03)
blank("Email", 0.02)
blank("Age", 0.02)
blank("TrainingHours", 0.03)
blank("Gender", 0.01)
blank("Department", 0.01)

# invalid / outlier values
bad = raw.sample(8, random_state=1).index; raw.loc[bad, "Age"] = random.choice([150, -5, 999])
bad = raw.sample(6, random_state=2).index; raw.loc[bad, "AnnualSalary"] = "-450000"
bad = raw.sample(7, random_state=3).index; raw.loc[bad, "PerformanceRating"] = 9
bad = raw.sample(5, random_state=4).index; raw.loc[bad, "TrainingHours"] = -20
bad = raw.sample(4, random_state=5).index; raw.loc[bad, "HireDate"] = "31/02/2015"          # impossible date
bad = raw.sample(5, random_state=6).index; raw.loc[bad, "HireDate"] = "2031-05-10"          # future date
bad = raw.sample(6, random_state=7).index; raw.loc[bad, "AnnualSalary"] = "98000000"        # extreme outlier
bad = raw.sample(5, random_state=8).index; raw.loc[bad, "Email"] = "not-an-email"
# termination before hire
bad = raw[raw["EmploymentStatus"].str.lower().isin(["resigned", "quit"])].sample(5, random_state=9).index
raw.loc[bad, "TerminationDate"] = "2005-01-15"

# duplicates: exact copies + same ID with differently formatted text
exact = raw.sample(25, random_state=10)
fuzzy = raw.sample(15, random_state=11).copy()
fuzzy["FullName"] = fuzzy["FullName"].str.upper()
raw = pd.concat([raw, exact, fuzzy]).sample(frac=1, random_state=12).reset_index(drop=True)

raw.to_csv("raw_hr_data.csv", index=False)
print("Raw dataset written:", raw.shape)
