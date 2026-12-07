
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

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "Model" / "attack_model.pkl"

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


if not MODEL_PATH.exists():
    st.error("Model not found. Run train_model.py first.")
    st.stop()

bundle = load_model()

model = bundle["model"]
columns = bundle["columns"]
label_encoder = bundle["label_encoder"]

uploaded = st.file_uploader(
    "Upload CSV Dataset",
    type="csv"
)

if uploaded is not None:

    df = pd.read_csv(uploaded)

    st.subheader("Uploaded Dataset")
    st.dataframe(df.head())

    # Remove actual target column before prediction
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
    st.dataframe(df)

    # Prediction Distribution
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

        # Display Metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        col2.metric("Precision", f"{precision * 100:.2f}%")
        col3.metric("Recall", f"{recall * 100:.2f}%")
        col4.metric("F1 Score", f"{f1 * 100:.2f}%")

        # Classification Report
        st.subheader("Classification Report")

        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        st.dataframe(pd.DataFrame(report).transpose())

        # Confusion Matrix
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
            "Predictions are available, but evaluation metrics "
            "cannot be calculated without actual labels."
        )

    # Download Results
    st.download_button(
        "Download Results",
        df.to_csv(index=False).encode("utf-8"),
        file_name="predictions.csv",
        mime="text/csv"
    )
