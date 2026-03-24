import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Parkinson’s UPDRS Predictor",
    page_icon="🧠",
    layout="centered"
)

# -----------------------------
# LOAD MODEL & DATA
# -----------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv("Sample.csv")

model = load_model()
df = load_data()

# -----------------------------
# INTERPRETATION FUNCTION
# -----------------------------
def interpret_updrs(score):
    if score < 10:
        return "🟢 Normal (No significant problem)"
    elif score < 30:
        return "🟡 Mild Parkinson’s"
    elif score < 60:
        return "🟠 Moderate Parkinson’s"
    else:
        return "🔴 Severe Parkinson’s"

# -----------------------------
# UI
# -----------------------------
st.title("🧠 Parkinson’s Disease Prediction System")
st.subheader("Random Patient Evaluation using Linear Regression")
st.divider()

st.markdown(
    """
    This application randomly selects a patient record, predicts the  
    **total UPDRS score**, and translates it into a **clinical severity level**.
    """
)

# -----------------------------
# PREDICTION BUTTON
# -----------------------------
if st.button("🔍 Predict Random Patient", use_container_width=True):

    random_row = df.sample(n=1)
    predicted_score = model.predict(random_row)[0]
    status = interpret_updrs(predicted_score)

    st.success("Prediction Completed")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted total_UPDRS",
            value=f"{predicted_score:.2f}"
        )

    with col2:
        st.metric(
            label="Clinical Status",
            value=status
        )

    with st.expander("📄 View Patient Feature Data"):
        st.dataframe(random_row)

# -----------------------------
# FOOTER
# -----------------------------
st.divider()
st.caption("Medical AI Demo • Parkinson Telemonitoring Dataset")
