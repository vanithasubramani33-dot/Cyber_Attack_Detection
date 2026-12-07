from pathlib import Path
 
import pandas as pd
 
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"
 
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
 
csv_files = sorted(DATASET_DIR.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {DATASET_DIR}")
 
print(f"Found {len(csv_files)} CSV file(s):")
for f in csv_files:
    print("  -", f.name)
 
for f in csv_files:
    print("\n" + "=" * 80)
    print("FILE:", f.name)
    print("=" * 80)
 
    df = pd.read_csv(f)
 
    print("\nShape (rows, columns):", df.shape)
    print("\nColumns:")
    print(list(df.columns))
 
    print("\nData types:")
    print(df.dtypes)
 
    print("\nFirst 5 rows:")
    print(df.head())
 
    print("\nMissing values (only columns that have any):")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "None")
 
    print("\nDuplicate rows:", df.duplicated().sum())
 
    # Guess the label column: low number of unique values, or a name like label/attack/class
    print("\nPossible label / target columns:")
    keywords = ("label", "attack", "class", "target", "type", "category")
    found = False
    for col in df.columns:
        nunique = df[col].nunique()
        if nunique <= 10 or any(k in col.lower() for k in keywords):
            found = True
            print(f"\n  Column: {col}  (unique values: {nunique})")
            print(df[col].value_counts().head(10).to_string())
    if not found:
        print("  None obvious - the last column is:", df.columns[-1])
 
    print("\nNumeric summary:")
    print(df.describe().T.head(20))
 
print("\nDone. Use the correct label column name as TARGET_COL in train_model.py")
 
print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nDATASET SHAPE")
print(df.shape)