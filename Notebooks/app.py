
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "attack_model.pkl"
DATASET_DIR = BASE_DIR / "Dataset"

st.set_page_config(
    page_title="VANET Cyber Attack Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ VANET Cyber Attack Detection")
st.write("AI-Based Network Intrusion Detection System")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


# Load model
if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.stop()

bundle = load_model()

model = bundle["model"]
columns = bundle["columns"]
label_encoder = bundle["label_encoder"]


# Automatically find dataset
dataset_files = list(
    DATASET_DIR.glob("*attack_detection_dataset*.csv")
) if DATASET_DIR.exists() else []

if not dataset_files:
    st.error(
        "Dataset not found! Check the CSV file inside Dataset folder."
    )
    st.stop()

if len(dataset_files) > 1:
    st.error("More than one matching dataset found. Please check Dataset folder.")
    st.stop()

df = load_dataset(dataset_files[0])

st.success("Dataset loaded successfully!")

st.subheader("Uploaded Dataset")
st.dataframe(df.head())


# Prepare data
X_data = df.drop(
    columns=["Attack_Label"],
    errors="ignore"
)

X = pd.get_dummies(X_data, drop_first=True)
X = X.reindex(columns=columns, fill_value=0)


# Prediction
preds = model.predict(X)

if label_encoder is not None:
    preds = label_encoder.inverse_transform(preds)

df["Prediction"] = preds

st.subheader("Prediction Results")
st.dataframe(df, use_container_width=True)


# Attack Distribution
st.subheader("Attack Distribution")
st.bar_chart(df["Prediction"].value_counts())


# Model Evaluation
if "Attack_Label" in df.columns:

    st.subheader("Model Performance Dashboard")

    valid = df["Attack_Label"].notna()

    y_true = df.loc[valid, "Attack_Label"]
    y_pred = df.loc[valid, "Prediction"]

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.subheader("Classification Report")

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("Confusion Matrix")

    labels = sorted(
        set(y_true.unique()) | set(y_pred)
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    st.dataframe(cm_df)
    st.bar_chart(cm_df)

else:
    st.warning(
        "Attack_Label column not found. "
        "Evaluation metrics cannot be calculated."
    )


# Download Results
st.download_button(
    "Download Results",
    df.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv"
)
