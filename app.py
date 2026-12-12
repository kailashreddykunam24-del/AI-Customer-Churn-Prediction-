import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco_Customer_Churn_Dataset.csv"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"
CATEGORIES_PATH = BASE_DIR / "models" / "category_options.pkl"

# ------------------------------------------------------------
# FUTURISTIC SAAS DESIGN SYSTEM
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #070b14;
        --panel: rgba(16, 25, 43, .82);
        --panel2: rgba(21, 33, 55, .78);
        --line: rgba(117, 150, 195, .18);
        --muted: #8ea1bd;
        --text: #edf5ff;
        --cyan: #48e5e0;
        --blue: #6c8cff;
        --violet: #a78bfa;
        --red: #ff6b83;
        --green: #55e6a5;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }
    .stApp {
        color: var(--text);
        background:
          radial-gradient(ellipse at 12% 0%, rgba(42, 105, 164, .22), transparent 34%),
          radial-gradient(ellipse at 88% 12%, rgba(104, 74, 178, .16), transparent 30%),
          linear-gradient(135deg, #070b14 0%, #0a1020 52%, #080d18 100%);
    }
    [data-testid="stHeader"] { background: rgba(7,11,20,.72); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1424 0%, #090f1c 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #dce9fb; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
    h1, h2, h3 { color: var(--text) !important; letter-spacing: -.035em; }
    p, label, .stMarkdown { color: #c3d0e3; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(21,34,56,.88), rgba(12,20,35,.88));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 12px 35px rgba(0,0,0,.16);
    }
    [data-testid="stMetricLabel"] { color: #9eb1cc !important; font-size: .78rem; }
    [data-testid="stMetricValue"] { color: #f2f7ff !important; font-weight: 800; }
    [data-testid="stMetricDelta"] { font-family: 'DM Mono', monospace; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15,24,41,.68);
        border: 1px solid var(--line);
        border-radius: 18px;
    }
    .hero {
        position: relative; overflow: hidden;
        padding: 30px 32px; margin-bottom: 22px;
        border-radius: 24px;
        border: 1px solid rgba(72,229,224,.24);
        background: linear-gradient(110deg, rgba(20,53,77,.92), rgba(22,27,55,.88) 58%, rgba(49,34,82,.78));
        box-shadow: 0 18px 60px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.06);
    }
    .hero:after {
        content: ""; position: absolute; width: 300px; height: 300px; right: -75px; top: -155px;
        border: 1px solid rgba(72,229,224,.24); border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(72,229,224,.025), 0 0 0 58px rgba(72,229,224,.02);
    }
    .eyebrow {
        color: var(--cyan); font-family: 'DM Mono', monospace; font-size: .72rem;
        letter-spacing: .18em; text-transform: uppercase;
    }
    .hero-title { color: #f4f8ff; font-size: clamp(2rem, 4vw, 3.2rem); font-weight: 800; letter-spacing: -.06em; margin: 8px 0 6px; }
    .hero-sub { color: #b8c9df; max-width: 720px; font-size: .96rem; }
    .section-kicker { color: var(--cyan); font: 500 .7rem 'DM Mono', monospace; letter-spacing: .16em; text-transform: uppercase; }
    .section-title { font-size: 1.35rem; font-weight: 800; color: #edf5ff; margin: 3px 0 14px; }
    .mini-label { color: #8ea1bd; font: 500 .68rem 'DM Mono', monospace; letter-spacing: .1em; text-transform: uppercase; }
    .insight-card {
        background: linear-gradient(145deg, rgba(21,34,56,.88), rgba(12,20,35,.88));
        border: 1px solid var(--line); border-radius: 16px; padding: 17px 18px; min-height: 110px;
    }
    .insight-value { color: #f3f7ff; font-size: 1.45rem; font-weight: 800; margin-top: 7px; }
    .insight-note { color: #91a5c1; font-size: .78rem; margin-top: 3px; }
    .pill {
        display: inline-block; border: 1px solid rgba(72,229,224,.3); color: var(--cyan);
        background: rgba(72,229,224,.08); border-radius: 999px; padding: 5px 10px;
        font: 500 .68rem 'DM Mono', monospace; letter-spacing: .06em;
    }
    .stButton > button, .stDownloadButton > button {
        border: 1px solid rgba(72,229,224,.55); border-radius: 12px;
        color: #06121a !important;
        -webkit-text-fill-color: #06121a !important;
        font-weight: 800;
        background: linear-gradient(100deg, #48e5e0, #8af0d2);
        padding: .65rem 1.15rem; transition: all .2s ease;
    }
    .stButton > button *,
    .stDownloadButton > button * {
        color: #06121a !important;
        -webkit-text-fill-color: #06121a !important;
        opacity: 1 !important;
        font-weight: 800 !important;
    }
    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        color: #263747 !important;
        -webkit-text-fill-color: #263747 !important;
        opacity: .72;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #a5fff4; box-shadow: 0 0 24px rgba(72,229,224,.22); transform: translateY(-1px);
    }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
    .stMultiSelect div[data-baseweb="select"] {
        background: #101b2d !important; color: #edf5ff !important;
        border-color: rgba(117,150,195,.24) !important; border-radius: 10px !important;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
    .stTabs [data-baseweb="tab"] {
        background: rgba(18,29,48,.75); border: 1px solid var(--line);
        border-radius: 10px 10px 0 0; color: #aebed4; padding: 10px 16px;
    }
    .stTabs [aria-selected="true"] { color: var(--cyan) !important; border-color: rgba(72,229,224,.4); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# DATA + MODEL LOADERS
# ------------------------------------------------------------
@st.cache_data
def load_data(path_string: str):
    return pd.read_csv(path_string)

@st.cache_resource
def load_model_assets():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    category_options = joblib.load(CATEGORIES_PATH)
    return model, feature_columns, category_options

def money(value):
    return f"${value:,.2f}"

def find_column(df, candidates):
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='eyebrow'>CHURNIQ / CONTROL</div>", unsafe_allow_html=True)
    st.markdown("## ◈ Customer Intelligence")
    st.caption("TELCO CUSTOMER ANALYTICS • MODEL CONSOLE")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Customer Explorer", "Predict Churn", "Prediction History", "Data Quality"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("<span class='mini-label'>SYSTEM STATUS</span>", unsafe_allow_html=True)
    st.markdown("<span class='pill'>● LOCAL MODEL WORKSPACE</span>", unsafe_allow_html=True)
    st.caption("Dataset and model files are loaded from this project folder.")
    st.divider()
    st.caption("Currency display: USD ($)")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info("Place Telco_Customer_Churn_Dataset.csv in the same folder as app.py.")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

churn_col = find_column(df, ["Churn"])
customer_col = find_column(df, ["customerID", "CustomerID"])
monthly_col = find_column(df, ["MonthlyCharges"])
total_col = find_column(df, ["TotalCharges"])
tenure_col = find_column(df, ["tenure"])
contract_col = find_column(df, ["Contract"])

if churn_col is None:
    st.error("The dataset must contain a 'Churn' column. Check that you selected the IBM Telco Customer Churn CSV.")
    st.stop()

# Normalize values for analytics only
analytics = df.copy()
analytics[churn_col] = analytics[churn_col].astype(str).str.strip()
churn_yes = analytics[churn_col].str.lower().isin(["yes", "1", "true"])
churn_no = analytics[churn_col].str.lower().isin(["no", "0", "false"])
customer_count = len(analytics)
churn_count = int(churn_yes.sum())
churn_rate = (churn_count / customer_count * 100) if customer_count else 0
monthly_revenue = pd.to_numeric(analytics[monthly_col], errors="coerce").fillna(0).sum() if monthly_col else 0
revenue_at_risk = pd.to_numeric(analytics.loc[churn_yes, monthly_col], errors="coerce").fillna(0).sum() if monthly_col else 0
avg_tenure = pd.to_numeric(analytics[tenure_col], errors="coerce").mean() if tenure_col else np.nan
avg_monthly = pd.to_numeric(analytics[monthly_col], errors="coerce").mean() if monthly_col else np.nan

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">CUSTOMER RETENTION INTELLIGENCE / 01</div>
      <div class="hero-title">See churn before it happens.</div>
      <div class="hero-sub">A customer intelligence workspace for exploring retention patterns, understanding revenue exposure, and testing churn risk with your trained machine-learning model.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    st.markdown("<div class='section-kicker'>LIVE DATASET SNAPSHOT</div><div class='section-title'>Business overview</div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total customers", f"{customer_count:,}")
    m2.metric("Churned customers", f"{churn_count:,}", f"{churn_rate:.1f}% of base")
    m3.metric("Monthly revenue", money(monthly_revenue))
    m4.metric("Revenue at risk", money(revenue_at_risk), "Monthly charges of churned customers")

    st.markdown("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("<div class='section-kicker'>RETENTION SIGNAL</div><div class='section-title'>Customer status distribution</div>", unsafe_allow_html=True)
        status_df = pd.DataFrame({
            "Status": ["Stayed", "Churned"],
            "Customers": [int(churn_no.sum()), churn_count],
        })
        fig = px.pie(status_df, names="Status", values="Customers", hole=.72,
                     color="Status", color_discrete_map={"Stayed": "#48e5e0", "Churned": "#ff6b83"})
        fig.update_traces(textposition="outside", textinfo="label+percent", marker=dict(line=dict(color="#0a1020", width=3)))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#dce9fb", legend_title_text="", margin=dict(t=20,b=20,l=10,r=10),
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("<div class='section-kicker'>CUSTOMER ECONOMICS</div><div class='section-title'>Portfolio indicators</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="insight-card">
              <div class="mini-label">AVERAGE CUSTOMER TENURE</div>
              <div class="insight-value">{avg_tenure:.1f} months</div>
              <div class="insight-note">Mean tenure across the dataset</div>
            </div><br>
            <div class="insight-card">
              <div class="mini-label">AVERAGE MONTHLY CHARGE</div>
              <div class="insight-value">{money(avg_monthly) if pd.notna(avg_monthly) else "N/A"}</div>
              <div class="insight-note">Mean recurring charge per customer</div>
            </div><br>
            <div class="insight-card">
              <div class="mini-label">MONTHLY REVENUE EXPOSURE</div>
              <div class="insight-value">{(revenue_at_risk / monthly_revenue * 100):.1f}%</div>
              <div class="insight-note">Share of monthly charges associated with churned customers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-kicker'>CHURN DRIVERS</div><div class='section-title'>Where churn concentrates</div>", unsafe_allow_html=True)
    if contract_col:
        contract_data = analytics.copy()
        contract_data["_churned"] = churn_yes.astype(int)
        contract_data[contract_col] = contract_data[contract_col].fillna("Unknown").astype(str)
        contract_summary = contract_data.groupby(contract_col, dropna=False).agg(
            Customers=(churn_col, "size"), Churned=("_churned", "sum")
        ).reset_index()
        contract_summary["Churn rate"] = np.where(contract_summary["Customers"] > 0,
                                                   contract_summary["Churned"] / contract_summary["Customers"] * 100, 0)
        fig2 = px.bar(contract_summary, x=contract_col, y="Churn rate", text=contract_summary["Churn rate"].map(lambda x: f"{x:.1f}%"),
                      color="Churn rate", color_continuous_scale=["#48e5e0", "#6c8cff", "#ff6b83"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#dce9fb", yaxis_title="Churn rate (%)", xaxis_title="Contract type",
                           coloraxis_showscale=False, margin=dict(t=15,b=15,l=10,r=10))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Contract column not found. Contract-based churn analysis is unavailable.")

# ------------------------------------------------------------
# CUSTOMER EXPLORER
# ------------------------------------------------------------
elif page == "Customer Explorer":
    st.markdown("<div class='section-kicker'>SEGMENTATION / EXPLORATION</div><div class='section-title'>Explore customer segments</div>", unsafe_allow_html=True)
    filtered = analytics.copy()
    f1, f2, f3 = st.columns(3)
    with f1:
        status_options = ["All", "Churned", "Stayed"]
        selected_status = st.selectbox("Customer status", status_options)
    with f2:
        if contract_col:
            contract_values = ["All"] + sorted(filtered[contract_col].dropna().astype(str).unique().tolist())
            selected_contract = st.selectbox("Contract type", contract_values)
        else:
            selected_contract = "All"
    with f3:
        if tenure_col:
            max_tenure = int(pd.to_numeric(filtered[tenure_col], errors="coerce").max())
            tenure_range = st.slider("Tenure range (months)", 0, max(1, max_tenure), (0, max(1, max_tenure)))
        else:
            tenure_range = None

    if selected_status == "Churned":
        filtered = filtered[churn_yes]
    elif selected_status == "Stayed":
        filtered = filtered[churn_no]
    if contract_col and selected_contract != "All":
        filtered = filtered[filtered[contract_col].astype(str) == selected_contract]
    if tenure_col and tenure_range:
        tenure_values = pd.to_numeric(filtered[tenure_col], errors="coerce")
        filtered = filtered[tenure_values.between(tenure_range[0], tenure_range[1])]

    st.metric("Customers matching filters", f"{len(filtered):,}")
    if tenure_col and monthly_col:
        chart_df = filtered.copy()
        chart_df[tenure_col] = pd.to_numeric(chart_df[tenure_col], errors="coerce")
        chart_df[monthly_col] = pd.to_numeric(chart_df[monthly_col], errors="coerce")
        fig = px.scatter(chart_df, x=tenure_col, y=monthly_col, color=churn_col,
                         color_discrete_map={"Yes": "#ff6b83", "No": "#48e5e0"},
                         opacity=.72, hover_data=[contract_col] if contract_col else None,
                         labels={tenure_col: "Tenure (months)", monthly_col: "Monthly charges ($)", churn_col: "Status"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#dce9fb", margin=dict(t=20,b=20,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    display_cols = [c for c in [customer_col, tenure_col, contract_col, monthly_col, total_col, churn_col] if c and c in filtered.columns]
    if not display_cols:
        display_cols = filtered.columns.tolist()[:8]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered customers",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_telco_customers.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------
# PREDICT CHURN
# ------------------------------------------------------------
elif page == "Predict Churn":
    st.markdown("<div class='section-kicker'>MODEL INFERENCE / CUSTOMER RISK</div><div class='section-title'>Run a customer risk assessment</div>", unsafe_allow_html=True)
    try:
        model, feature_columns, category_options = load_model_assets()
    except Exception as exc:
        st.error(f"Could not load model assets: {exc}")
        st.info("Check that the three files exist in the models folder and that scikit-learn matches the version used to save the model.")
        st.stop()

    # Use known training schema; only ask for fields present in the saved feature list.
    numeric_fields = {
        "SeniorCitizen": ("Senior citizen", 0, 1, 0),
        "tenure": ("Tenure (months)", 0, 72, 12),
        "MonthlyCharges": ("Monthly charges ($)", 18.0, 120.0, 70.0),
        "TotalCharges": ("Estimated total charges ($)", 0.0, 10000.0, 840.0),
    }
    categorical_fields = {
        "gender": ("Gender", ["Female", "Male"], "Female"),
        "Partner": ("Has partner", ["Yes", "No"], "No"),
        "Dependents": ("Has dependents", ["Yes", "No"], "No"),
        "PhoneService": ("Phone service", ["Yes", "No"], "Yes"),
        "MultipleLines": ("Multiple lines", ["No", "Yes", "No phone service"], "No"),
        "InternetService": ("Internet service", ["DSL", "Fiber optic", "No"], "Fiber optic"),
        "OnlineSecurity": ("Online security", ["Yes", "No", "No internet service"], "No"),
        "OnlineBackup": ("Online backup", ["Yes", "No", "No internet service"], "No"),
        "DeviceProtection": ("Device protection", ["Yes", "No", "No internet service"], "No"),
        "TechSupport": ("Tech support", ["Yes", "No", "No internet service"], "No"),
        "StreamingTV": ("Streaming TV", ["Yes", "No", "No internet service"], "No"),
        "StreamingMovies": ("Streaming movies", ["Yes", "No", "No internet service"], "No"),
        "Contract": ("Contract", ["Month-to-month", "One year", "Two year"], "Month-to-month"),
        "PaperlessBilling": ("Paperless billing", ["Yes", "No"], "Yes"),
        "PaymentMethod": ("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], "Electronic check"),
    }

    with st.container(border=True):
        st.markdown("#### Customer profile")
        a, b, c = st.columns(3)
        entered = {}
        with a:
            entered["SeniorCitizen"] = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            entered["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
            entered["MonthlyCharges"] = st.number_input("Monthly charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
        with b:
            entered["gender"] = st.selectbox("Gender", categorical_fields["gender"][1])
            entered["Partner"] = st.selectbox("Has partner", categorical_fields["Partner"][1])
            entered["Dependents"] = st.selectbox("Has dependents", categorical_fields["Dependents"][1])
            entered["PhoneService"] = st.selectbox("Phone service", categorical_fields["PhoneService"][1])
        with c:
            entered["InternetService"] = st.selectbox("Internet service", categorical_fields["InternetService"][1], index=1)
            entered["Contract"] = st.selectbox("Contract", categorical_fields["Contract"][1])
            entered["PaperlessBilling"] = st.selectbox("Paperless billing", categorical_fields["PaperlessBilling"][1])
            entered["PaymentMethod"] = st.selectbox("Payment method", categorical_fields["PaymentMethod"][1])

        with st.expander("Additional services", expanded=False):
            x1, x2, x3 = st.columns(3)
            extra_keys = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                          "TechSupport", "StreamingTV", "StreamingMovies"]
            for i, key in enumerate(extra_keys):
                label, options, default = categorical_fields[key]
                target_col = [x1, x2, x3][i % 3]
                with target_col:
                    entered[key] = st.selectbox(label, options, index=options.index(default), key=f"pred_{key}")

        entered["TotalCharges"] = float(entered["tenure"]) * float(entered["MonthlyCharges"])
        st.caption(f"Estimated total charges: **{money(entered['TotalCharges'])}**. This is tenure × current monthly charges, not necessarily the customer's historical billed total.")
        run_prediction = st.button("Analyze churn risk", use_container_width=True)

    if run_prediction:
        try:
            raw_input = pd.DataFrame([entered])
            # Match the same one-hot encoding approach used in model training.
            for col, values in category_options.items():
                if col in raw_input.columns:
                    raw_input[col] = pd.Categorical(raw_input[col], categories=values)
            encoded = pd.get_dummies(raw_input, drop_first=True, dtype=int)
            encoded = encoded.reindex(columns=feature_columns, fill_value=0)
            prediction = int(model.predict(encoded)[0])
            probabilities = model.predict_proba(encoded)[0]
            classes = list(model.classes_)
            churn_index = classes.index(1) if 1 in classes else (classes.index("Yes") if "Yes" in classes else 1)
            churn_probability = float(probabilities[churn_index]) * 100
            risk_label = "High Risk" if prediction == 1 else "Low Risk"
            if prediction == 1:
                st.error("HIGH CHURN RISK")
                st.write("The model predicts that this customer is likely to churn.")
            else:
                st.success("LOW CHURN RISK")
                st.write("The model predicts that this customer is likely to stay.")

            st.progress(int(round(churn_probability)))
            st.metric("Estimated churn probability", f"{churn_probability:.1f}%")
            st.caption("This is a model estimate, not a guarantee. Use it to prioritize review, not as the sole basis for customer decisions.")

            # Persist each submitted prediction so history survives app restarts.
            from datetime import datetime
            record = {
                "Prediction ID": "P-" + datetime.now().strftime("%Y%m%d%H%M%S%f"),
                "Timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                "Risk": risk_label,
                "Churn Probability (%)": round(churn_probability, 2),
                "Predicted Churn": prediction,
                **entered,
            }
            new_record = pd.DataFrame([record])
            if HISTORY_PATH.exists():
                try:
                    existing_history = pd.read_csv(HISTORY_PATH)
                    history_columns = list(dict.fromkeys(list(existing_history.columns) + list(new_record.columns)))
                    existing_history = existing_history.reindex(columns=history_columns)
                    new_record = new_record.reindex(columns=history_columns)
                    updated_history = pd.concat([existing_history, new_record], ignore_index=True)
                except Exception:
                    updated_history = new_record
            else:
                updated_history = new_record
            updated_history.to_csv(HISTORY_PATH, index=False)
            st.success("Prediction saved to history.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Check that the input columns, category options, and feature_columns.pkl were saved from the same preprocessing pipeline used to train the model.")

# ------------------------------------------------------------
# PREDICTION HISTORY
# ------------------------------------------------------------
elif page == "Prediction History":
    st.markdown("<div class='section-kicker'>MODEL AUDIT TRAIL / SAVED RECORDS</div><div class='section-title'>Prediction history</div>", unsafe_allow_html=True)
    st.caption("Every prediction submitted from this app is saved locally to prediction_history.csv. Records remain available after restarting Streamlit, as long as the CSV file is kept.")

    if HISTORY_PATH.exists():
        try:
            history = pd.read_csv(HISTORY_PATH)
        except Exception as exc:
            st.error(f"Could not read prediction history: {exc}")
            history = pd.DataFrame()

        if not history.empty:
            total_predictions = len(history)
            high_risk_count = int((history.get("Risk", pd.Series(dtype=str)) == "High Risk").sum())
            avg_probability = pd.to_numeric(history.get("Churn Probability (%)", pd.Series(dtype=float)), errors="coerce").mean()
            h1, h2, h3 = st.columns(3)
            h1.metric("Total predictions", f"{total_predictions:,}")
            h2.metric("High-risk predictions", f"{high_risk_count:,}")
            h3.metric("Average churn probability", f"{avg_probability:.1f}%" if pd.notna(avg_probability) else "N/A")

            st.markdown("#### Saved prediction records")
            risk_filter = st.selectbox("Filter records", ["All", "High Risk", "Low Risk"])
            visible_history = history.copy()
            if risk_filter != "All" and "Risk" in visible_history.columns:
                visible_history = visible_history[visible_history["Risk"] == risk_filter]

            # Arrow cannot safely display very large numeric-looking IDs.
            # Convert the identifier column to text before passing the table to Streamlit.
            if "Prediction ID" in visible_history.columns:
                visible_history["Prediction ID"] = visible_history["Prediction ID"].astype(str)

            st.dataframe(visible_history, use_container_width=True, hide_index=True)
            st.download_button(
                "Download prediction history (CSV)",
                data=visible_history.to_csv(index=False).encode("utf-8"),
                file_name="churn_prediction_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

            col_a, col_b = st.columns([1, 3])
            with col_a:
                if st.button("Clear saved history", type="secondary", use_container_width=True):
                    HISTORY_PATH.unlink(missing_ok=True)
                    st.rerun()
            with col_b:
                st.caption("Clearing history permanently deletes the local prediction_history.csv file.")
        else:
            st.info("The prediction history file is empty. Run a prediction to create the first record.")
    else:
        st.info("No prediction records yet. Go to Predict Churn, enter a customer profile, and select Analyze churn risk.")

    st.markdown("#### Download the original customer dataset")
    st.download_button(
        "Download customer dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Telco_Customer_Churn_Dataset.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------
# DATA QUALITY
# ------------------------------------------------------------
elif page == "Data Quality":
    st.markdown("<div class='section-kicker'>DATA HEALTH / INPUT AUDIT</div><div class='section-title'>Dataset quality checks</div>", unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows", f"{len(df):,}")
    q2.metric("Columns", f"{len(df.columns):,}")
    q3.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    q4.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    quality = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(x) for x in df.dtypes],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Missing (%)": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(quality, use_container_width=True, hide_index=True)
    if total_col:
        total_numeric = pd.to_numeric(df[total_col], errors="coerce")
        invalid_total = int(total_numeric.isna().sum())
        st.info(f"TotalCharges values that are blank or non-numeric after conversion: {invalid_total:,}. Your training notebook should handle these consistently with the deployed model.")

# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------
st.divider()
st.markdown(
    "<div style='display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#7186a4;font:11px DM Mono,monospace;letter-spacing:.08em;'>"
    "<span>CHURNIQ • CUSTOMER INTELLIGENCE</span><span>LOCAL ANALYTICS WORKSPACE • USD</span></div>",
    unsafe_allow_html=True,
)
