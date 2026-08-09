import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Accounting Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM TRANSFORMER
# Required because the saved model was trained with ColSelector
# ============================================================

class ColSelector(BaseEstimator, TransformerMixin):

    def __init__(self, cols):

        if isinstance(cols, str):
            self.cols = [cols]
        else:
            self.cols = list(cols)

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        if isinstance(X, pd.DataFrame):

            if len(self.cols) == 1:
                return X[self.cols[0]].astype(str).values

            return X[self.cols].values

        arr = np.asarray(X)

        if arr.ndim == 1:
            return arr

        return arr


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    bundle = joblib.load(
        "outputs/final_model.joblib"
    )

    return bundle


model_bundle = load_model()

model = model_bundle["model"]

label_strategy = model_bundle["label_strategy"]

top_k = model_bundle["top_k"]


# ============================================================
# HELPER FUNCTION
# SAME TEXT CLEANING USED DURING MODEL TRAINING
# ============================================================

def clean_text(text):

    text = str(text).lower()

    text = pd.Series([text])

    text = (
        text
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    return text.iloc[0]


# ============================================================
# CREATE MODEL INPUT
# ============================================================

def create_model_input(
    description,
    supplier,
    item_value
):

    desc_clean = clean_text(description)

    supplier_clean = clean_text(supplier)

    input_text = (
        desc_clean
        + " SUPPLIER_"
        + supplier_clean
    )

    item_value = float(item_value)

    log_item_value = np.log1p(
        max(item_value, 0)
    )

    # The original training pipeline creates this feature
    # using these ranges.
    if item_value <= 0:
        value_category = "Unknown"

    elif item_value <= 500:
        value_category = "Very Low"

    elif item_value <= 2000:
        value_category = "Low"

    elif item_value <= 5000:
        value_category = "Medium"

    elif item_value <= 10000:
        value_category = "High"

    else:
        value_category = "Very High"

    input_df = pd.DataFrame([
        {
            "Input_Text": input_text,
            "Item_Value": item_value,
            "Log_Item_Value": log_item_value,
            "Log_Taxes_Credit_Amount": 0.0,
            "Value_Category": value_category
        }
    ])

    return input_df


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🤖 AI Accounting Assistant")

st.sidebar.markdown(
    "### Navigation"
)

page = st.sidebar.radio(
    "Select a module",
    [
        "🏠 Dashboard",
        "🧾 Invoice Classification",
        "📊 Analytics",
        "💰 P&L Analysis",
        "💵 Tax Analysis",
        "📈 Cash Flow",
        "⚙️ Model Information"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI-Based Intelligent Accounting Assistant"
)

st.sidebar.caption(
    "Machine Learning Powered"
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title(
        "🤖 AI-Based Intelligent Accounting Assistant"
    )

    st.subheader(
        "Intelligent Invoice & Financial Analytics"
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Invoices Processed",
            "0"
        )

    with col2:
        st.metric(
            "Predictions",
            "0"
        )

    with col3:
        st.metric(
            "Model Status",
            "Active"
        )

    with col4:
        st.metric(
            "Model Type",
            "ML"
        )

    st.markdown("---")

    st.info(
        "Use the Invoice Classification module "
        "to predict the accounting account for an invoice item."
    )


# ============================================================
# INVOICE CLASSIFICATION
# ============================================================

elif page == "🧾 Invoice Classification":

    st.title(
        "🧾 Invoice Classification"
    )

    st.write(
        "Enter invoice information and let the machine "
        "learning model predict the accounting account."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # INPUT SECTION
    # --------------------------------------------------------

    st.subheader("Invoice Information")

    col1, col2 = st.columns(2)

    with col1:

        description = st.text_area(
            "Item Description",
            placeholder=(
                "Example: Laptop computer, "
                "office supplies, software license..."
            ),
            height=120
        )

    with col2:

        supplier = st.text_input(
            "Supplier Name",
            placeholder="Example: Dell, Microsoft, Amazon..."
        )

        item_value = st.number_input(
            "Item Value",
            min_value=0.0,
            value=0.0,
            step=100.0
        )

    st.markdown("")

    predict_button = st.button(
        "🔮 Predict Account",
        type="primary",
        use_container_width=True
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    if predict_button:

        if not description.strip():

            st.warning(
                "Please enter an item description."
            )

        elif not supplier.strip():

            st.warning(
                "Please enter a supplier name."
            )

        else:

            try:

                input_df = create_model_input(
                    description,
                    supplier,
                    item_value
                )

                prediction = model.predict(
                    input_df
                )[0]

                st.markdown("---")

                st.subheader(
                    "🎯 Prediction Result"
                )

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.success(
                        f"Predicted Account: **{prediction}**"
                    )

                # ------------------------------------------------
                # PROBABILITY
                # ------------------------------------------------

                with result_col2:

                    try:

                        probabilities = (
                            model.predict_proba(
                                input_df
                            )[0]
                        )

                        classes = model.classes_

                        prediction_index = list(
                            classes
                        ).index(prediction)

                        confidence = (
                            probabilities[
                                prediction_index
                            ] * 100
                        )

                        st.metric(
                            "Confidence",
                            f"{confidence:.2f}%"
                        )

                    except Exception:

                        st.info(
                            "Probability information "
                            "is not available."
                        )

                # ------------------------------------------------
                # TOP 5 PREDICTIONS
                # ------------------------------------------------

                try:

                    probabilities = (
                        model.predict_proba(
                            input_df
                        )[0]
                    )

                    classes = model.classes_

                    top_indices = (
                        probabilities
                        .argsort()[-5:][::-1]
                    )

                    st.markdown("---")

                    st.subheader(
                        "📊 Top 5 Predictions"
                    )

                    results = []

                    for index in top_indices:

                        results.append(
                            {
                                "Account": str(
                                    classes[index]
                                ),
                                "Probability": (
                                    f"{probabilities[index] * 100:.2f}%"
                                )
                            }
                        )

                    results_df = pd.DataFrame(
                        results
                    )

                    st.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as e:

                    st.info(
                        "Top probability information "
                        "is not available."
                    )

            except Exception as e:

                st.error(
                    "Prediction failed."
                )

                st.exception(e)


# ============================================================
# ANALYTICS
# ============================================================

elif page == "📊 Analytics":

    st.title(
        "📊 Analytics"
    )

    st.info(
        "Analytics dashboard will be connected "
        "to your accounting dataset in the next step."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Invoices",
            "Coming Soon"
        )

    with col2:
        st.metric(
            "Top Account",
            "Coming Soon"
        )

    with col3:
        st.metric(
            "Average Invoice",
            "Coming Soon"
        )


# ============================================================
# P&L
# ============================================================

elif page == "💰 P&L Analysis":

    st.title(
        "💰 Profit & Loss Analysis"
    )

    st.info(
        "P&L analysis will be connected "
        "to your accounting dataset next."
    )


# ============================================================
# TAX
# ============================================================

elif page == "💵 Tax Analysis":

    st.title(
        "💵 Tax Analysis"
    )

    st.info(
        "Tax analysis module will be connected "
        "to the accounting calculations next."
    )


# ============================================================
# CASH FLOW
# ============================================================

elif page == "📈 Cash Flow":

    st.title(
        "📈 Cash Flow Forecast"
    )

    st.info(
        "Cash flow forecasting module will be "
        "connected in the next development stage."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "⚙️ Model Information":

    st.title(
        "⚙️ Model Information"
    )

    st.write(
        "Information about the trained machine "
        "learning model."
    )

    st.write(
        "**Label Strategy:**",
        label_strategy
    )

    st.write(
        "**Top K:**",
        top_k
    )

    st.write(
        "**Model Type:**",
        type(model).__name__
    )

    st.success(
        "The trained model is successfully loaded."
    )
    # ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title("🤖 AI-Based Intelligent Accounting Assistant")

    st.write(
        "Intelligent invoice classification and financial analytics."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Invoices",
            "—"
        )

    with col2:
        st.metric(
            "Total Invoice Value",
            "—"
        )

    with col3:
        st.metric(
            "Accounts",
            "—"
        )

    with col4:
        st.metric(
            "Model Status",
            "ACTIVE"
        )

    st.markdown("###")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📊 Accounting Overview")

        st.info(
            "No accounting dataset is loaded yet. "
            "Once we connect your dataset, charts and financial metrics "
            "will appear here."
        )

    with col2:

        st.subheader("🤖 Machine Learning Model")

        st.success(
            "Saved invoice classification model loaded successfully."
        )

        st.write(
            "**Label Strategy:**",
            label_strategy
        )

        st.write(
            "**Top K:**",
            top_k
        )

        st.write(
            "**Model:**",
            type(model).__name__
        )

    st.markdown("---")

    # --------------------------------------------------------
    # QUICK ACTIONS
    # --------------------------------------------------------

    st.subheader("⚡ Quick Actions")

    q1, q2, q3 = st.columns(3)

    with q1:

        st.markdown("### 🧾 Classify Invoice")

        st.write(
            "Predict the accounting account for a new invoice item."
        )

        st.caption(
            "Use Invoice Classification from the sidebar."
        )

    with q2:

        st.markdown("### 📊 View Analytics")

        st.write(
            "Analyze invoice, supplier and account information."
        )

        st.caption(
            "Dataset connection required."
        )

    with q3:

        st.markdown("### 📈 Financial Forecast")

        st.write(
            "Review future cash-flow forecasting."
        )

        st.caption(
            "Dataset connection required."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # RECENT PREDICTIONS
    # --------------------------------------------------------

    st.subheader("🕘 Recent Predictions")

    st.info(
        "Prediction history will appear here after we add "
        "session-based prediction tracking."
    )