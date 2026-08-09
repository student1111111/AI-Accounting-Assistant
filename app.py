import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.base import BaseEstimator, TransformerMixin

# ============================================================
# LOAD INVOICE DATASET
# ============================================================

@st.cache_data
def load_invoice_data():
    return pd.read_excel(
        "data/invoices_classification.xlsx",
        engine="openpyxl"
    )

invoice_df = load_invoice_data()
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

    st.title("🤖 AI-Based Intelligent Accounting Assistant")

    st.write(
        "Intelligent invoice classification and financial analytics."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # REAL DASHBOARD METRICS
    # --------------------------------------------------------

    total_invoices = len(invoice_df)

    if "Total_Amount" in invoice_df.columns:
        total_value = pd.to_numeric(
            invoice_df["Total_Amount"],
            errors="coerce"
        ).fillna(0).sum()
    else:
        total_value = 0

    if "Account_Number" in invoice_df.columns:
        total_accounts = (
            invoice_df["Account_Number"]
            .dropna()
            .astype(str)
            .nunique()
        )
    else:
        total_accounts = 0

    if "Total_Amount" in invoice_df.columns:
        avg_invoice = pd.to_numeric(
            invoice_df["Total_Amount"],
            errors="coerce"
        ).fillna(0).mean()
    else:
        avg_invoice = 0

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Invoices",
            f"{total_invoices:,}"
        )

    with col2:
        st.metric(
            "Total Invoice Value",
            f"{total_value:,.2f}"
        )

    with col3:
        st.metric(
            "Accounts",
            f"{total_accounts}"
        )

    with col4:
        st.metric(
            "Model Status",
            "ACTIVE"
        )

    st.markdown("###")

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # ACCOUNT DISTRIBUTION
    # --------------------------------------------------------

    with col1:

        st.subheader("📊 Top Accounts")

        if "Account_Number" in invoice_df.columns:

            account_counts = (
                invoice_df["Account_Number"]
                .astype(str)
                .value_counts()
                .head(10)
            )

            st.bar_chart(
                account_counts
            )

        else:

            st.warning(
                "Account_Number column not found."
            )

    # --------------------------------------------------------
    # SUPPLIER DISTRIBUTION
    # --------------------------------------------------------

    with col2:

        st.subheader("🏢 Top Suppliers")

        if "Supplier_Name" in invoice_df.columns:

            supplier_counts = (
                invoice_df["Supplier_Name"]
                .astype(str)
                .value_counts()
                .head(10)
            )

            st.bar_chart(
                supplier_counts
            )

        else:

            st.warning(
                "Supplier_Name column not found."
            )

    st.markdown("---")

    # --------------------------------------------------------
    # EXTRA METRICS
    # --------------------------------------------------------

    st.subheader("💼 Accounting Summary")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Average Invoice",
            f"{avg_invoice:,.2f}"
        )

    with col2:

        if "Supplier_Name" in invoice_df.columns:

            supplier_count = (
                invoice_df["Supplier_Name"]
                .dropna()
                .nunique()
            )

        else:
            supplier_count = 0

        st.metric(
            "Suppliers",
            supplier_count
        )

    with col3:

        st.metric(
            "Model Type",
            type(model).__name__
        )

    st.markdown("---")

    # --------------------------------------------------------
    # RECENT INVOICES
    # --------------------------------------------------------

    st.subheader("🧾 Recent Invoice Records")

    display_columns = []

    possible_columns = [
        "Item_Description",
        "Supplier_Name",
        "Total_Amount",
        "Item_Value",
        "Account_Number"
    ]

    for column in possible_columns:

        if column in invoice_df.columns:
            display_columns.append(column)

    if display_columns:

        st.dataframe(
            invoice_df[
                display_columns
            ].tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No expected invoice columns were found."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    st.subheader("🤖 Machine Learning Model")

    st.success(
        "Saved invoice classification model loaded successfully."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write(
            "**Label Strategy:**",
            label_strategy
        )

    with c2:
        st.write(
            "**Top K:**",
            top_k
        )

    with c3:
        st.write(
            "**Model:**",
            type(model).__name__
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
# ============================================================
# ANALYTICS
# ============================================================

elif page == "📊 Analytics":

    st.title("📊 Invoice Analytics")

    st.write(
        "Explore invoice, supplier, account, and value patterns "
        "from the accounting dataset."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # PREPARE SAFE NUMERIC COLUMNS
    # --------------------------------------------------------

    analytics_df = invoice_df.copy()

    if "Total_Amount" in analytics_df.columns:
        analytics_df["Total_Amount"] = pd.to_numeric(
            analytics_df["Total_Amount"],
            errors="coerce"
        ).fillna(0)

    if "Item_Value" in analytics_df.columns:
        analytics_df["Item_Value"] = pd.to_numeric(
            analytics_df["Item_Value"],
            errors="coerce"
        ).fillna(0)

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    total_records = len(analytics_df)

    unique_suppliers = (
        analytics_df["Supplier_Name"].nunique()
        if "Supplier_Name" in analytics_df.columns
        else 0
    )

    unique_accounts = (
        analytics_df["Account_Number"].nunique()
        if "Account_Number" in analytics_df.columns
        else 0
    )

    average_amount = (
        analytics_df["Total_Amount"].mean()
        if "Total_Amount" in analytics_df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Invoice Records",
            f"{total_records:,}"
        )

    with col2:
        st.metric(
            "Suppliers",
            f"{unique_suppliers:,}"
        )

    with col3:
        st.metric(
            "Accounts",
            f"{unique_accounts:,}"
        )

    with col4:
        st.metric(
            "Average Amount",
            f"{average_amount:,.2f}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # TOP ACCOUNTS AND SUPPLIERS
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🏦 Top Accounts")

        if "Account_Number" in analytics_df.columns:

            top_accounts = (
                analytics_df["Account_Number"]
                .astype(str)
                .value_counts()
                .head(10)
            )

            st.bar_chart(top_accounts)

        else:
            st.warning("Account_Number column not found.")

    with col2:

        st.subheader("🏢 Top Suppliers")

        if "Supplier_Name" in analytics_df.columns:

            top_suppliers = (
                analytics_df["Supplier_Name"]
                .astype(str)
                .value_counts()
                .head(10)
            )

            st.bar_chart(top_suppliers)

        else:
            st.warning("Supplier_Name column not found.")

    st.markdown("---")

    # --------------------------------------------------------
    # VALUE ANALYSIS
    # --------------------------------------------------------

    st.subheader("💵 Invoice Value Analysis")

    if "Total_Amount" in analytics_df.columns:

        amount_data = analytics_df[
            analytics_df["Total_Amount"] > 0
        ][["Total_Amount"]]

        if not amount_data.empty:

            st.bar_chart(
                amount_data.head(50)
            )

            st.caption(
                "Showing invoice amounts for the first 50 "
                "non-zero records."
            )

        else:
            st.info(
                "No positive Total_Amount values found."
            )

    else:
        st.warning("Total_Amount column not found.")

    st.markdown("---")

    # --------------------------------------------------------
    # ACCOUNT VALUE SUMMARY
    # --------------------------------------------------------

    st.subheader("📈 Invoice Value by Account")

    if (
        "Account_Number" in analytics_df.columns
        and "Total_Amount" in analytics_df.columns
    ):

        account_value = (
            analytics_df
            .groupby("Account_Number")["Total_Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        st.bar_chart(account_value)

    else:
        st.warning(
            "Account_Number or Total_Amount column is missing."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # SUPPLIER VALUE SUMMARY
    # --------------------------------------------------------

    st.subheader("💼 Invoice Value by Supplier")

    if (
        "Supplier_Name" in analytics_df.columns
        and "Total_Amount" in analytics_df.columns
    ):

        supplier_value = (
            analytics_df
            .groupby("Supplier_Name")["Total_Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        st.bar_chart(supplier_value)

    else:
        st.warning(
            "Supplier_Name or Total_Amount column is missing."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # FILTER SECTION
    # --------------------------------------------------------

    st.subheader("🔎 Explore Invoice Records")

    filtered_df = analytics_df.copy()

    if "Supplier_Name" in analytics_df.columns:

        supplier_options = [
            "All"
        ] + sorted(
            analytics_df["Supplier_Name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_supplier = st.selectbox(
            "Filter by Supplier",
            supplier_options
        )

        if selected_supplier != "All":

            filtered_df = filtered_df[
                filtered_df["Supplier_Name"]
                .astype(str)
                == selected_supplier
            ]

    if "Account_Number" in analytics_df.columns:

        account_options = [
            "All"
        ] + sorted(
            analytics_df["Account_Number"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_account = st.selectbox(
            "Filter by Account",
            account_options
        )

        if selected_account != "All":

            filtered_df = filtered_df[
                filtered_df["Account_Number"]
                .astype(str)
                == selected_account
            ]

    # --------------------------------------------------------
    # DISPLAY FILTERED DATA
    # --------------------------------------------------------

    display_columns = []

    possible_columns = [
        "Item_Description",
        "Supplier_Name",
        "Item_Value",
        "Total_Amount",
        "Account_Number"
    ]

    for column in possible_columns:

        if column in filtered_df.columns:
            display_columns.append(column)

    st.write(
        f"Showing **{len(filtered_df):,}** records"
    )

    if display_columns:

        st.dataframe(
            filtered_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )
# ============================================================
# P&L
# ============================================================
# ============================================================
# P&L ANALYSIS
# ============================================================

elif page == "💰 P&L Analysis":

    st.title("💰 Profit & Loss Analysis")

    st.write(
        "Review revenue, expenses and estimated accounting profit "
        "from the invoice dataset."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # PREPARE DATA
    # --------------------------------------------------------

    pnl_df = invoice_df.copy()

    if "Total_Amount" in pnl_df.columns:

        pnl_df["Total_Amount"] = pd.to_numeric(
            pnl_df["Total_Amount"],
            errors="coerce"
        ).fillna(0)

    else:

        st.error(
            "Total_Amount column was not found in the dataset."
        )

        st.stop()

    # --------------------------------------------------------
    # ACCOUNT CATEGORY MAPPING
    # Based on the mapping in your original project
    # --------------------------------------------------------

    account_map = {
        "4000006": "OpEx",
        "4000060": "OpEx",
        "1001004": "CapEx"
    }

    if "Account_Number" in pnl_df.columns:

        pnl_df["Account_Number"] = (
            pnl_df["Account_Number"]
            .astype(str)
        )

        pnl_df["acct_category"] = (
            pnl_df["Account_Number"]
            .map(account_map)
            .fillna("Other")
        )

    else:

        pnl_df["acct_category"] = "Other"

    # --------------------------------------------------------
    # CALCULATE CATEGORY TOTALS
    # --------------------------------------------------------

    category_totals = (
        pnl_df
        .groupby("acct_category")["Total_Amount"]
        .sum()
    )

    revenue = category_totals.get(
        "Revenue",
        0
    )

    cogs = category_totals.get(
        "COGS",
        0
    )

    opex = category_totals.get(
        "OpEx",
        0
    )

    capex = category_totals.get(
        "CapEx",
        0
    )

    other = category_totals.get(
        "Other",
        0
    )

    accounting_profit = (
        revenue
        - cogs
        - opex
    )

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Revenue",
            f"{revenue:,.2f}"
        )

    with col2:

        st.metric(
            "Operating Expenses",
            f"{opex:,.2f}"
        )

    with col3:

        st.metric(
            "COGS",
            f"{cogs:,.2f}"
        )

    with col4:

        st.metric(
            "Accounting Profit",
            f"{accounting_profit:,.2f}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # CATEGORY BREAKDOWN
    # --------------------------------------------------------

    st.subheader("📊 Account Category Breakdown")

    category_df = pd.DataFrame(
        {
            "Category": [
                "Revenue",
                "COGS",
                "OpEx",
                "CapEx",
                "Other"
            ],

            "Amount": [
                revenue,
                cogs,
                opex,
                capex,
                other
            ]
        }
    )

    st.bar_chart(
        category_df.set_index(
            "Category"
        )
    )

    st.dataframe(
        category_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # --------------------------------------------------------
    # P&L SUMMARY
    # --------------------------------------------------------

    st.subheader("📋 Profit & Loss Summary")

    pnl_summary = pd.DataFrame(
        {
            "Item": [
                "Revenue",
                "Cost of Goods Sold",
                "Operating Expenses",
                "Accounting Profit"
            ],

            "Amount": [
                revenue,
                cogs,
                opex,
                accounting_profit
            ]
        }
    )

    st.dataframe(
        pnl_summary,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # --------------------------------------------------------
    # CAPEX AND OTHER
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🏗 Capital Expenditure")

        st.metric(
            "CapEx",
            f"{capex:,.2f}"
        )

    with col2:

        st.subheader("📦 Uncategorized Amount")

        st.metric(
            "Other",
            f"{other:,.2f}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # ACCOUNT LEVEL DETAILS
    # --------------------------------------------------------

    st.subheader("🔍 Account-Level Details")

    if "Account_Number" in pnl_df.columns:

        account_summary = (
            pnl_df
            .groupby(
                [
                    "Account_Number",
                    "acct_category"
                ]
            )["Total_Amount"]
            .sum()
            .reset_index()
            .sort_values(
                "Total_Amount",
                ascending=False
            )
        )

        st.dataframe(
            account_summary,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Account-level information is not available."
        )

    st.warning(
        "The current account-category mapping contains only "
        "example account numbers. Expand the account_map to match "
        "your real Chart of Accounts for an accurate P&L."
    )
# ============================================================
# TAX
# ============================================================
# ============================================================
# TAX ANALYSIS
# ============================================================

elif page == "💵 Tax Analysis":

    st.title("💵 Tax Analysis")

    st.write(
        "Estimate tax provision based on taxable income, "
        "tax rate, surcharge, and cess."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # TAX FUNCTION
    # SAME LOGIC AS YOUR ORIGINAL PROJECT
    # --------------------------------------------------------

    def compute_tax_provision(
        taxable_income,
        tax_rate=0.25,
        surcharge_rate=0.0,
        cess_rate=0.04
    ):

        base_tax = taxable_income * tax_rate

        after_surcharge = (
            base_tax * (1.0 + surcharge_rate)
        )

        after_cess = (
            after_surcharge * (1.0 + cess_rate)
        )

        return (
            base_tax,
            after_surcharge,
            after_cess
        )

    # --------------------------------------------------------
    # INPUT SECTION
    # --------------------------------------------------------

    st.subheader("Tax Inputs")

    col1, col2 = st.columns(2)

    with col1:

        taxable_income = st.number_input(
            "Taxable Income",
            min_value=0.0,
            value=0.0,
            step=1000.0
        )

        tax_rate_percent = st.number_input(
            "Corporate Tax Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=0.5
        )

    with col2:

        surcharge_percent = st.number_input(
            "Surcharge Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.5
        )

        cess_percent = st.number_input(
            "Cess Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=4.0,
            step=0.5
        )

    st.markdown("")

    calculate_tax = st.button(
        "🧮 Calculate Tax Provision",
        type="primary",
        use_container_width=True
    )

    # --------------------------------------------------------
    # CALCULATION
    # --------------------------------------------------------

    if calculate_tax:

        tax_rate = (
            tax_rate_percent / 100
        )

        surcharge_rate = (
            surcharge_percent / 100
        )

        cess_rate = (
            cess_percent / 100
        )

        (
            base_tax,
            tax_after_surcharge,
            final_tax
        ) = compute_tax_provision(
            taxable_income,
            tax_rate,
            surcharge_rate,
            cess_rate
        )

        st.markdown("---")

        st.subheader("📊 Tax Provision Result")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Taxable Income",
                f"{taxable_income:,.2f}"
            )

        with col2:

            st.metric(
                "Base Tax",
                f"{base_tax:,.2f}"
            )

        with col3:

            st.metric(
                "After Surcharge",
                f"{tax_after_surcharge:,.2f}"
            )

        with col4:

            st.metric(
                "Final Tax Provision",
                f"{final_tax:,.2f}"
            )

        st.markdown("---")

        # ----------------------------------------------------
        # EFFECTIVE TAX RATE
        # ----------------------------------------------------

        if taxable_income > 0:

            effective_rate = (
                final_tax /
                taxable_income
            ) * 100

        else:

            effective_rate = 0

        st.subheader("📈 Effective Tax Rate")

        st.metric(
            "Effective Tax Rate",
            f"{effective_rate:.2f}%"
        )

        st.markdown("---")

        # ----------------------------------------------------
        # BREAKDOWN TABLE
        # ----------------------------------------------------

        st.subheader("📋 Tax Breakdown")

        tax_table = pd.DataFrame(
            {
                "Component": [
                    "Taxable Income",
                    "Base Tax",
                    "Tax After Surcharge",
                    "Final Tax After Cess"
                ],

                "Amount": [
                    taxable_income,
                    base_tax,
                    tax_after_surcharge,
                    final_tax
                ]
            }
        )

        st.dataframe(
            tax_table,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        # ----------------------------------------------------
        # VISUAL BREAKDOWN
        # ----------------------------------------------------

        st.subheader("📊 Tax Components")

        chart_df = pd.DataFrame(
            {
                "Amount": [
                    base_tax,
                    tax_after_surcharge,
                    final_tax
                ]
            },
            index=[
                "Base Tax",
                "After Surcharge",
                "After Cess"
            ]
        )

        st.bar_chart(
            chart_df
        )

    st.warning(
        "This module provides an estimated tax provision only. "
        "Actual corporate tax calculations may require adjustments, "
        "deductions, exemptions, and jurisdiction-specific rules."
    )

# ============================================================
# CASH FLOW
# ============================================================
# ============================================================
# CASH FLOW FORECAST
# ============================================================

elif page == "📈 Cash Flow":

    st.title("📈 Cash Flow Forecast")

    st.write(
        "Analyze historical cash flow and generate a future forecast."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # PREPARE DATA
    # --------------------------------------------------------

    cash_df = invoice_df.copy()

    if "Total_Amount" not in cash_df.columns:

        st.error(
            "Total_Amount column was not found in the dataset."
        )

        st.stop()

    cash_df["Total_Amount"] = pd.to_numeric(
        cash_df["Total_Amount"],
        errors="coerce"
    ).fillna(0)

    # --------------------------------------------------------
    # FIND DATE COLUMN
    # --------------------------------------------------------

    possible_date_columns = [
        "Date",
        "Invoice_Date",
        "Invoice Date",
        "Posting_Date",
        "Posting Date"
    ]

    date_column = None

    for col in possible_date_columns:

        if col in cash_df.columns:
            date_column = col
            break

    # --------------------------------------------------------
    # IF DATE COLUMN EXISTS
    # --------------------------------------------------------

    if date_column is not None:

        cash_df["invoice_date"] = pd.to_datetime(
            cash_df[date_column],
            errors="coerce"
        )

        cash_df = cash_df.dropna(
            subset=["invoice_date"]
        )

        cash_df["month"] = (
            cash_df["invoice_date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        monthly_cash = (
            cash_df
            .groupby("month")["Total_Amount"]
            .sum()
            .reset_index()
        )

        monthly_cash.columns = [
            "ds",
            "y"
        ]

        st.subheader("📊 Historical Monthly Cash Flow")

        historical_chart = (
            monthly_cash
            .set_index("ds")
        )

        st.line_chart(
            historical_chart["y"]
        )

        st.markdown("---")

        # ----------------------------------------------------
        # SUMMARY METRICS
        # ----------------------------------------------------

        total_cash = (
            monthly_cash["y"].sum()
        )

        avg_monthly_cash = (
            monthly_cash["y"].mean()
        )

        latest_cash = (
            monthly_cash["y"].iloc[-1]
            if not monthly_cash.empty
            else 0
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Historical Cash Flow",
                f"{total_cash:,.2f}"
            )

        with col2:

            st.metric(
                "Average Monthly Cash Flow",
                f"{avg_monthly_cash:,.2f}"
            )

        with col3:

            st.metric(
                "Latest Month",
                f"{latest_cash:,.2f}"
            )

        st.markdown("---")

        # ----------------------------------------------------
        # FORECAST SETTINGS
        # ----------------------------------------------------

        st.subheader("🔮 Forecast Settings")

        forecast_months = st.slider(
            "Months to Forecast",
            min_value=1,
            max_value=24,
            value=6
        )

        forecast_button = st.button(
            "📈 Generate Forecast",
            type="primary",
            use_container_width=True
        )

        # ----------------------------------------------------
        # PROPHET FORECAST
        # ----------------------------------------------------

        if forecast_button:

            try:

                from prophet import Prophet

                if len(monthly_cash) < 2:

                    st.warning(
                        "At least two months of historical data "
                        "are required for forecasting."
                    )

                else:

                    with st.spinner(
                        "Generating cash flow forecast..."
                    ):

                        forecast_model = Prophet(
                            yearly_seasonality=True,
                            weekly_seasonality=False,
                            daily_seasonality=False
                        )

                        forecast_model.fit(
                            monthly_cash[
                                ["ds", "y"]
                            ]
                        )

                        future = (
                            forecast_model
                            .make_future_dataframe(
                                periods=forecast_months,
                                freq="MS"
                            )
                        )

                        forecast = (
                            forecast_model.predict(
                                future
                            )
                        )

                    st.success(
                        "Cash flow forecast generated successfully."
                    )

                    st.markdown("---")

                    # ----------------------------------------
                    # FORECAST CHART
                    # ----------------------------------------

                    st.subheader(
                        "📈 Historical + Forecast"
                    )

                    forecast_chart = forecast[
                        [
                            "ds",
                            "yhat"
                        ]
                    ].copy()

                    forecast_chart = (
                        forecast_chart
                        .set_index("ds")
                    )

                    forecast_chart.columns = [
                        "Forecast"
                    ]

                    actual_chart = (
                        monthly_cash
                        .set_index("ds")[
                            ["y"]
                        ]
                    )

                    actual_chart.columns = [
                        "Actual"
                    ]

                    combined_chart = (
                        actual_chart
                        .join(
                            forecast_chart,
                            how="outer"
                        )
                    )

                    st.line_chart(
                        combined_chart
                    )

                    st.markdown("---")

                    # ----------------------------------------
                    # FUTURE FORECAST TABLE
                    # ----------------------------------------

                    st.subheader(
                        "📋 Future Cash Flow Forecast"
                    )

                    last_date = (
                        monthly_cash["ds"].max()
                    )

                    future_forecast = forecast[
                        forecast["ds"] > last_date
                    ][
                        [
                            "ds",
                            "yhat",
                            "yhat_lower",
                            "yhat_upper"
                        ]
                    ].copy()

                    future_forecast.columns = [
                        "Month",
                        "Forecast",
                        "Lower Estimate",
                        "Upper Estimate"
                    ]

                    future_forecast[
                        "Month"
                    ] = (
                        future_forecast[
                            "Month"
                        ].dt.strftime(
                            "%Y-%m"
                        )
                    )

                    st.dataframe(
                        future_forecast,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ----------------------------------------
                    # NEXT MONTH FORECAST
                    # ----------------------------------------

                    if not future_forecast.empty:

                        next_month = (
                            future_forecast
                            .iloc[0]
                        )

                        st.markdown("---")

                        st.subheader(
                            "🎯 Next Month Estimate"
                        )

                        col1, col2, col3 = (
                            st.columns(3)
                        )

                        with col1:

                            st.metric(
                                "Forecast",
                                f"{next_month['Forecast']:,.2f}"
                            )

                        with col2:

                            st.metric(
                                "Lower Estimate",
                                f"{next_month['Lower Estimate']:,.2f}"
                            )

                        with col3:

                            st.metric(
                                "Upper Estimate",
                                f"{next_month['Upper Estimate']:,.2f}"
                            )

            except ModuleNotFoundError:

                st.error(
                    "Prophet is not installed."
                )

                st.code(
                    "python -m pip install prophet"
                )

            except Exception as e:

                st.error(
                    "Cash flow forecasting failed."
                )

                st.exception(e)

    # --------------------------------------------------------
    # NO DATE COLUMN
    # --------------------------------------------------------

    else:

        st.warning(
            "No usable invoice date column was found in your dataset."
        )

        st.write(
            "Cash-flow forecasting requires a date column so "
            "invoice amounts can be grouped by month."
        )

        st.write(
            "Available columns in your dataset:"
        )

        st.write(
            list(cash_df.columns)
        )


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "⚙️ Model Information":

    st.title(
        "⚙️ Model Information"
    )
elif page == "📊 Analytics":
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