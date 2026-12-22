
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
model = joblib.load(
    "credit_risk_model.pkl"
)

threshold = joblib.load(
    "credit_risk_threshold.pkl"
)

st.title("Credit Risk Assessment System")

st.write(
    "Upload loan applicant records to "
    "estimate bad-credit probabilities."
)

uploaded_file = st.file_uploader(
    "Upload applicant CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Applicant Information")

    st.dataframe(data.head())

    # Remove target if present
    features = data.drop(
        columns=[
            "default",
            "credit_class",
            "age",
            "personal_status_sex",
            "foreign_worker"
        ],
        errors="ignore"
    )

    try:

        probabilities = (
            model.predict_proba(features)[:, 1]
        )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results = pd.DataFrame({

            "Bad_Credit_Probability": probabilities,

            "Prediction": predictions

        })

        results["Risk_Category"] = pd.cut(
            results["Bad_Credit_Probability"],
            bins=[-0.001, 0.30, 0.60, 1.0],
            labels=[
                "Low",
                "Medium",
                "High"
            ]
        )

        st.subheader("Credit Risk Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Applicants",
            len(results)
        )

        col2.metric(
            "High-Risk Predictions",
            int(predictions.sum())
        )

        col3.metric(
            "Average Risk Probability",
            f"{probabilities.mean():.1%}"
        )

        st.dataframe(results)

        st.subheader("Risk Distribution")

        st.bar_chart(
            results["Risk_Category"]
            .value_counts()
        )

        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Credit Risk Results",
            csv,
            "credit_risk_predictions.csv",
            "text/csv"
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )

        st.info(
            "Ensure that the uploaded file "
            "contains all required model features."
        )
