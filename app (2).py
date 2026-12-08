from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page setup
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI uses machine learning to sort support requests "
    "into Technology, Billing, or Account Access."
)

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)


# Find tickets.csv in the same folder as app.py
csv_path = Path(__file__).parent / "tickets.csv"

if not csv_path.exists():
    st.error(
        "Could not find tickets.csv. Make sure it is in the same "
        "folder as app.py."
    )
    st.stop()


# Read CSV contents
try:
    csv_contents = csv_path.read_text(encoding="utf-8")
except Exception:
    st.error("There was a problem reading tickets.csv.")
    st.stop()


# Train and evaluate the model
@st.cache_resource
def train_and_evaluate(contents):

    # Load the dataset
    data = pd.read_csv(StringIO(contents))

    # Check required columns
    if not {"request", "category"}.issubset(data.columns):
        raise ValueError(
            "Your CSV must contain the columns request and category."
        )

    # Check for missing values
    if data[["request", "category"]].isna().any().any():
        raise ValueError(
            "Some requests or categories are missing. Please fix your CSV."
        )

    # Check for blank values
    if (
        data["request"].astype(str).str.strip().eq("").any()
        or data["category"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "Some requests or categories are blank. Please fix your CSV."
        )

    # Check exact dataset size and category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = data["category"].value_counts().to_dict()

    if len(data) != 90 or actual_counts != expected_counts:
        raise ValueError(
            "Your dataset must contain exactly 90 requests: "
            "30 Technology, 30 Billing, and 30 Account Access."
        )

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        data["request"],
        data["category"],
        test_size=0.20,
        stratify=data["category"],
        random_state=42
    )

    # Create the machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using separate testing data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), actual_counts


# Handle invalid data
try:
    model, accuracy, test_count, counts = train_and_evaluate(
        csv_contents
    )

except Exception as error:
    st.error(
        "There is a problem with your tickets.csv file. "
        "Please check that it has the correct data."
    )
    st.write(str(error))
    st.stop()


# Dataset information
st.header("Dataset Information")

st.write("Total support requests: **90**")

st.write("Category counts:")

st.write(f"- Technology: {counts['Technology']}")
st.write(f"- Billing: {counts['Billing']}")
st.write(f"- Account Access: {counts['Account Access']}")


# Model evaluation
st.header("Model Performance")

st.metric(
    label="Test Accuracy",
    value=f"{accuracy:.1%}"
)

st.write(f"Number of test examples: **{test_count}**")

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It is not a confidence score for an individual prediction."
)


# Example requests
st.header("Example Requests")

st.write("Try one of these examples:")

st.write("- My computer keeps freezing.")
st.write("- I was charged twice this month.")
st.write("- I forgot my password.")


# User request input
st.header("Classify a Support Request")

request = st.text_area(
    "Describe your support problem:",
    height=180,
    placeholder="Type your support request here..."
)

if st.button("Classify Request", type="primary"):

    if not request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)


# How it works
st.header("How It Works")

st.write(
    "1. The app reads 90 fictional support requests from tickets.csv."
)

st.write(
    "2. The data is split into training and testing examples."
)

st.write(
    "3. The machine learning model learns patterns from the training data."
)

st.write(
    "4. The model is evaluated using the testing data."
)

st.write(
    "5. You enter a support request, and the model predicts its category."
)