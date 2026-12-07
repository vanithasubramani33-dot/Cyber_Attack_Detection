from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------- Paths (work no matter where you run the script from) ----------
BASE_DIR = Path(__file__).resolve().parent.parent          # Cyber_Attack_Detection/
DATA_PATH = BASE_DIR / "Dataset" / "vanet_eibc_ffp_lgbm_attack_detection_dataset.csv"
MODEL_DIR = BASE_DIR / "Model"
MODEL_DIR.mkdir(exist_ok=True)

# Set this to your label column name, e.g. "label" or "attack_type".
# If None, the last column is used as the target.
TARGET_COL = None

# ---------- Load data ----------
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}\n"
        f"Files in Dataset folder: {[p.name for p in (BASE_DIR / 'Dataset').glob('*')]}"
    )

data = pd.read_csv(DATA_PATH)
print("Dataset Loaded Successfully")
print(data.head())
print(data.info())
print("Shape:", data.shape)

# ---------- Split features / target ----------
target = TARGET_COL or data.columns[-1]
print("Target column:", target)

data = data.dropna()
X = data.drop(columns=[target])
y = data[target]

# Encode text feature columns
X = pd.get_dummies(X, drop_first=True)

# Encode target if it's text
label_encoder = None
if y.dtype == "object":
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

# ---------- Train ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------- Save ----------
joblib.dump(
    {"model": model, "columns": list(X.columns), "label_encoder": label_encoder},
    MODEL_DIR / "attack_model.pkl",
)
print("Model saved to", MODEL_DIR / "attack_model.pkl")
