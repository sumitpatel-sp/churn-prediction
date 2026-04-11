import streamlit as st
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Project Retention | Churn Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
section[data-testid="stSidebar"] .stRadio label { 
    font-size: 0.95rem;
    padding: 6px 0;
}

/* Glass cards */
.glass-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 20px;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.25) 0%, rgba(139,92,246,0.15) 100%);
    border: 1px solid rgba(139,92,246,0.4);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}
.metric-value { font-size: 2.4rem; font-weight: 800; color: #a78bfa; }
.metric-label { font-size: 0.85rem; color: rgba(255,255,255,0.55); margin-top: 4px; text-transform: uppercase; letter-spacing: 0.08em; }

/* Section headings */
.section-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 6px;
}
.section-sub {
    font-size: 0.95rem;
    color: rgba(255,255,255,0.5);
    margin-bottom: 24px;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(120deg, rgba(99,102,241,0.35) 0%, rgba(236,72,153,0.2) 100%);
    border: 1px solid rgba(139,92,246,0.3);
    border-radius: 20px;
    padding: 40px;
    margin-bottom: 32px;
    text-align: center;
}
.hero-banner h1 { font-size: 2.8rem; font-weight: 800; color: #fff; margin: 0 0 8px; }
.hero-banner p  { font-size: 1.1rem; color: rgba(255,255,255,0.65); margin: 0; }

/* Churn badge */
.badge-churn {
    display: inline-block;
    background: linear-gradient(135deg, #ef4444, #dc2626);
    color: #fff;
    font-weight: 700;
    font-size: 1rem;
    padding: 8px 20px;
    border-radius: 50px;
    letter-spacing: 0.04em;
}
.badge-stay {
    display: inline-block;
    background: linear-gradient(135deg, #10b981, #059669);
    color: #fff;
    font-weight: 700;
    font-size: 1rem;
    padding: 8px 20px;
    border-radius: 50px;
    letter-spacing: 0.04em;
}

/* Input label override */
.stSelectbox label, .stNumberInput label, .stCheckbox label, .stSlider label {
    color: rgba(255,255,255,0.75) !important;
    font-size: 0.88rem !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #fff !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 32px !important;
    font-size: 1rem !important;
    width: 100%;
    transition: all 0.3s ease !important;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }

/* Divider */
.custom-divider { border-top: 1px solid rgba(255,255,255,0.1); margin: 24px 0; }

/* Insight chip */
.insight-chip {
    display: inline-block;
    background: rgba(99,102,241,0.18);
    border: 1px solid rgba(99,102,241,0.4);
    color: #c4b5fd;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    margin: 3px;
    font-weight: 500;
}

/* SHAP bar label colors */
.shap-pos { color: #f87171; font-weight: 600; }
.shap-neg { color: #34d399; font-weight: 600; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.5); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar Navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 30px;'>
        <div style='font-size:2.5rem;'>🔮</div>
        <div style='font-size:1.2rem; font-weight:700; color:#a78bfa;'>Project Retention</div>
        <div style='font-size:0.78rem; color:rgba(255,255,255,0.4); margin-top:4px;'>Churn Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Overview", "🔮  Churn Predictor", "📊  SHAP Explainability", "📈  Dataset Insights"],
        label_visibility="collapsed"
    )

    st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.78rem; color:rgba(255,255,255,0.3); text-align:center; padding-top:10px;'>
        Model: XGBoost &nbsp;|&nbsp; Features: 30<br>
        Dataset: Telco Customer Churn
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown("""
    <div class='hero-banner'>
        <h1>🔮 Project Retention</h1>
        <p>An AI-powered platform that predicts telecom customer churn and explains <em>why</em> — so you can act before it's too late.</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("7,043", "Total Customers"),
        ("26.5%", "Avg Churn Rate"),
        ("30", "Features Used"),
        ("XGBoost", "ML Model"),
    ]
    for col, (val, lbl) in zip([col1, col2, col3, col4], metrics):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🎯 The Problem</div>", unsafe_allow_html=True)
        st.markdown("""
        <p style='color:rgba(255,255,255,0.7); line-height:1.8;'>
        Customer churn — when a subscriber cancels their service — is one of the most costly challenges
        in the telecom industry. Acquiring a new customer costs <strong style='color:#a78bfa;'>5–25×</strong>
        more than retaining an existing one. This platform helps identify at-risk customers <em>before</em>
        they churn, enabling proactive retention campaigns.
        </p>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>⚙️ How It Works</div>", unsafe_allow_html=True)
        steps = [
            ("1️⃣", "Enter customer profile details in the Predictor"),
            ("2️⃣", "FastAPI backend processes and scales features"),
            ("3️⃣", "XGBoost model predicts churn probability"),
            ("4️⃣", "SHAP values reveal which factors drove the decision"),
            ("5️⃣", "Actionable business insights are surfaced"),
        ]
        for icon, step in steps:
            st.markdown(f"""
            <div style='display:flex; align-items:flex-start; gap:10px; margin-bottom:10px;'>
                <span style='font-size:1.1rem;'>{icon}</span>
                <span style='color:rgba(255,255,255,0.7); font-size:0.9rem; line-height:1.6;'>{step}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Key churn factors
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>💡 Key Churn Drivers</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Top factors that influence customer retention decisions</div>", unsafe_allow_html=True)
    factors = [
        ("📅", "Short Tenure", "New customers (<12 months) churn at 3× the rate of long-term ones.", "#ef4444"),
        ("🌐", "Fiber Optic Internet", "Fiber users show significantly higher churn — potential quality issues.", "#f97316"),
        ("📄", "Month-to-Month Contract", "No commitment = higher churn. Annual contracts reduce churn by 60%.", "#eab308"),
        ("💳", "Electronic Check Payment", "Correlated with churn — possibly tech-savvy, price-sensitive users.", "#8b5cf6"),
        ("💰", "High Monthly Charges", "Customers paying premium without perceived value tend to leave.", "#ec4899"),
        ("🛡️", "No Online Security", "Customers without add-on services have fewer reasons to stay.", "#06b6d4"),
    ]
    cols = st.columns(3)
    for i, (icon, title, desc, color) in enumerate(factors):
        with cols[i % 3]:
            st.markdown(f"""
            <div style='background:rgba(255,255,255,0.05); border-left:3px solid {color}; border-radius:10px; padding:14px; margin-bottom:12px;'>
                <div style='font-size:1.3rem; margin-bottom:6px;'>{icon}</div>
                <div style='font-weight:600; color:#fff; font-size:0.92rem; margin-bottom:4px;'>{title}</div>
                <div style='color:rgba(255,255,255,0.55); font-size:0.82rem; line-height:1.5;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CHURN PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Churn Predictor":
    st.markdown("<div class='section-title'>🔮 Churn Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Fill in the customer profile and get an instant churn prediction with probability score.</div>", unsafe_allow_html=True)

    with st.form("prediction_form"):
        # ── Demographics ─────────────────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**👤 Customer Demographics**")
        c1, c2, c3, c4 = st.columns(4)
        gender = c1.selectbox("Gender", ["Male", "Female"])
        senior = c2.selectbox("Senior Citizen", ["No", "Yes"])
        partner = c3.selectbox("Has Partner", ["Yes", "No"])
        dependents = c4.selectbox("Has Dependents", ["No", "Yes"])
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Account Info ──────────────────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**💰 Account & Billing**")
        c1, c2, c3 = st.columns(3)
        tenure = c1.slider("Tenure (months)", 0, 72, 12)
        monthly = c2.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
        total = c3.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=500.0, step=10.0)

        c1, c2, c3 = st.columns(3)
        paperless = c1.selectbox("Paperless Billing", ["Yes", "No"])
        contract_opt = c2.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_opt = c3.selectbox("Payment Method", [
            "Bank transfer (automatic)", "Credit card (automatic)",
            "Electronic check", "Mailed check"
        ])
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Services ──────────────────────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**📡 Services Subscribed**")
        c1, c2, c3 = st.columns(3)
        phone = c1.selectbox("Phone Service", ["Yes", "No"])
        multi_lines = c2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = c3.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

        c1, c2, c3, c4 = st.columns(4)
        online_sec = c1.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_bk = c2.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        dev_prot = c3.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_sup = c4.selectbox("Tech Support", ["No", "Yes", "No internet service"])

        c1, c2 = st.columns(2)
        stream_tv = c1.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        stream_mv = c2.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("🔮 Predict Churn")

    if submitted:
        # Encode all inputs
        payload = {
            "gender": 1 if gender == "Male" else 0,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": 1 if partner == "Yes" else 0,
            "Dependents": 1 if dependents == "Yes" else 0,
            "tenure": tenure,
            "PhoneService": 1 if phone == "Yes" else 0,
            "PaperlessBilling": 1 if paperless == "Yes" else 0,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "MultipleLines_NoPhone": 1 if multi_lines == "No phone service" else 0,
            "MultipleLines_Yes": 1 if multi_lines == "Yes" else 0,
            "InternetService_Fiber": 1 if internet == "Fiber optic" else 0,
            "InternetService_No": 1 if internet == "No" else 0,
            "OnlineSecurity_NoInternet": 1 if online_sec == "No internet service" else 0,
            "OnlineSecurity_Yes": 1 if online_sec == "Yes" else 0,
            "OnlineBackup_NoInternet": 1 if online_bk == "No internet service" else 0,
            "OnlineBackup_Yes": 1 if online_bk == "Yes" else 0,
            "DeviceProtection_NoInternet": 1 if dev_prot == "No internet service" else 0,
            "DeviceProtection_Yes": 1 if dev_prot == "Yes" else 0,
            "TechSupport_NoInternet": 1 if tech_sup == "No internet service" else 0,
            "TechSupport_Yes": 1 if tech_sup == "Yes" else 0,
            "StreamingTV_NoInternet": 1 if stream_tv == "No internet service" else 0,
            "StreamingTV_Yes": 1 if stream_tv == "Yes" else 0,
            "StreamingMovies_NoInternet": 1 if stream_mv == "No internet service" else 0,
            "StreamingMovies_Yes": 1 if stream_mv == "Yes" else 0,
            "Contract_OneYear": 1 if contract_opt == "One year" else 0,
            "Contract_TwoYear": 1 if contract_opt == "Two year" else 0,
            "Payment_CreditCard": 1 if payment_opt == "Credit card (automatic)" else 0,
            "Payment_ElectronicCheck": 1 if payment_opt == "Electronic check" else 0,
            "Payment_MailedCheck": 1 if payment_opt == "Mailed check" else 0,
        }

        with st.spinner("Analyzing customer profile..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
                resp.raise_for_status()
                result = resp.json()
                st.session_state["last_result"] = result
                st.session_state["last_payload"] = payload
            except Exception as e:
                st.error(f"❌ Could not connect to API: {e}\n\nMake sure the FastAPI server is running:\n`python main.py`")
                st.stop()

        churn_prob = result["churn_probability"]
        stay_prob  = result["stay_probability"]
        pred       = result["prediction"]

        # ── Verdict ───────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        vc1, vc2, vc3 = st.columns([1, 2, 1])
        with vc2:
            if pred == 1:
                st.markdown(f"""
                <div class='glass-card' style='text-align:center; border-color:rgba(239,68,68,0.4);'>
                    <div style='font-size:3rem; margin-bottom:8px;'>⚠️</div>
                    <div class='badge-churn'>HIGH CHURN RISK</div>
                    <div style='margin-top:16px; color:rgba(255,255,255,0.6); font-size:0.9rem;'>
                        This customer is <strong style='color:#f87171;'>likely to churn</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='glass-card' style='text-align:center; border-color:rgba(16,185,129,0.4);'>
                    <div style='font-size:3rem; margin-bottom:8px;'>✅</div>
                    <div class='badge-stay'>LOW CHURN RISK</div>
                    <div style='margin-top:16px; color:rgba(255,255,255,0.6); font-size:0.9rem;'>
                        This customer is <strong style='color:#34d399;'>likely to stay</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ── Probability Gauges ────────────────────────────────────────────────
        pc1, pc2 = st.columns(2)
        for col, label, prob, color in [
            (pc1, "Churn Probability", churn_prob, "#ef4444"),
            (pc2, "Retention Probability", stay_prob, "#10b981"),
        ]:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%", "font": {"size": 36, "color": "#fff"}},
                title={"text": label, "font": {"size": 14, "color": "rgba(255,255,255,0.6)"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "rgba(255,255,255,0.2)"},
                    "bar": {"color": color, "thickness": 0.22},
                    "bgcolor": "rgba(255,255,255,0.05)",
                    "bordercolor": "rgba(255,255,255,0.1)",
                    "steps": [
                        {"range": [0, 33], "color": "rgba(255,255,255,0.04)"},
                        {"range": [33, 66], "color": "rgba(255,255,255,0.06)"},
                        {"range": [66, 100], "color": "rgba(255,255,255,0.09)"},
                    ],
                    "threshold": {"line": {"color": color, "width": 3}, "value": round(prob * 100, 1)},
                },
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=220,
                margin=dict(t=40, b=0, l=30, r=30),
                font_color="#fff",
            )
            col.plotly_chart(fig, use_container_width=True)

        # ── Retention Recommendations ─────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("**💼 Retention Recommendations**")
        if pred == 1:
            recs = [
                ("🎁", "Offer a loyalty discount or upgrade bundle"),
                ("📞", "Proactively reach out via customer success team"),
                ("🔒", "Incentivize switch to an annual/2-year contract"),
                ("🛡️", "Bundle online security & tech support at reduced price"),
                ("📊", "Review billing — high monthly charges may be driving churn"),
            ]
        else:
            recs = [
                ("⭐", "Customer is stable — focus on upselling premium services"),
                ("📣", "Encourage referrals and loyalty program enrollment"),
                ("📋", "Send satisfaction survey to maintain engagement"),
            ]
        for icon, rec in recs:
            st.markdown(f"""
            <div style='display:flex; align-items:center; gap:10px; padding:8px 0;'>
                <span style='font-size:1.1rem;'>{icon}</span>
                <span style='color:rgba(255,255,255,0.75); font-size:0.9rem;'>{rec}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.info("📊 Head to **SHAP Explainability** in the sidebar for a feature-level breakdown of this prediction.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  SHAP Explainability":
    st.markdown("<div class='section-title'>📊 SHAP Explainability</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Understand *why* the model made its prediction — at the feature level.</div>", unsafe_allow_html=True)

    result = st.session_state.get("last_result")

    if result is None:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:60px;'>
            <div style='font-size:3rem; margin-bottom:16px;'>🔮</div>
            <div style='font-size:1.1rem; color:rgba(255,255,255,0.6);'>
                No prediction yet.<br>Go to <strong>Churn Predictor</strong> and run a prediction first.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        shap_values  = np.array(result["shap_values"])
        feature_names = result["feature_names"]
        base_value   = result["base_value"]
        pred         = result["prediction"]
        churn_prob   = result["churn_probability"]

        # ── SHAP Summary Stats ────────────────────────────────────────────────
        df_shap = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": shap_values,
        }).sort_values("SHAP Value", key=abs, ascending=False)

        top_n = 15
        df_top = df_shap.head(top_n).copy()
        df_top["Direction"] = df_top["SHAP Value"].apply(lambda x: "↑ Increases Churn Risk" if x > 0 else "↓ Reduces Churn Risk")
        df_top["Color"] = df_top["SHAP Value"].apply(lambda x: "#ef4444" if x > 0 else "#10b981")

        # ── Waterfall-style bar chart ─────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"**Top {top_n} Features Influencing This Prediction**")

        bar_colors = ["#ef4444" if v > 0 else "#10b981" for v in df_top["SHAP Value"].values[::-1]]
        fig_bar = go.Figure(go.Bar(
            x=df_top["SHAP Value"].values[::-1],
            y=df_top["Feature"].values[::-1],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:+.4f}" for v in df_top["SHAP Value"].values[::-1]],
            textposition="outside",
            textfont=dict(color="#fff", size=11),
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=480,
            margin=dict(t=20, b=20, l=10, r=80),
            xaxis=dict(
                title="SHAP Value (impact on churn probability)",
                color="rgba(255,255,255,0.4)",
                gridcolor="rgba(255,255,255,0.06)",
                zeroline=True, zerolinecolor="rgba(255,255,255,0.2)", zerolinewidth=1.5,
            ),
            yaxis=dict(color="rgba(255,255,255,0.75)", tickfont=dict(size=12)),
            font_color="#fff",
        )
        fig_bar.add_vline(x=0, line_width=1.5, line_color="rgba(255,255,255,0.25)")
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Legend ────────────────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        col1.markdown("""
        <div class='glass-card' style='border-color:rgba(239,68,68,0.3);'>
            <div style='font-size:1.1rem; font-weight:700; color:#f87171; margin-bottom:8px;'>🔴 Positive SHAP (Pushes Toward Churn)</div>
            <div style='color:rgba(255,255,255,0.65); font-size:0.88rem; line-height:1.7;'>
            These features <strong>increased</strong> the model's churn probability output.
            A higher SHAP value = stronger push toward predicting churn.
            </div>
        </div>
        """, unsafe_allow_html=True)
        col2.markdown("""
        <div class='glass-card' style='border-color:rgba(16,185,129,0.3);'>
            <div style='font-size:1.1rem; font-weight:700; color:#34d399; margin-bottom:8px;'>🟢 Negative SHAP (Pushes Toward Retention)</div>
            <div style='color:rgba(255,255,255,0.65); font-size:0.88rem; line-height:1.7;'>
            These features <strong>reduced</strong> the churn probability. A more negative SHAP value = stronger push toward predicting the customer stays.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Feature Table ─────────────────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"**Full Feature Attribution Table**")
        df_display = df_shap.copy()
        df_display["Impact"] = df_display["SHAP Value"].apply(
            lambda x: "🔴 Churn Risk" if x > 0 else "🟢 Retention"
        )
        df_display["SHAP Value"] = df_display["SHAP Value"].apply(lambda x: f"{x:+.5f}")
        st.dataframe(
            df_display[["Feature", "SHAP Value", "Impact"]],
            use_container_width=True,
            height=400,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Narrative ─────────────────────────────────────────────────────────
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        top_churn_feat = df_shap[df_shap["SHAP Value"] > 0].head(3)["Feature"].tolist()
        top_retain_feat = df_shap[df_shap["SHAP Value"] < 0].head(3)["Feature"].tolist()

        verdict = "⚠️ HIGH CHURN RISK" if pred == 1 else "✅ LOW CHURN RISK"
        verdict_color = "#f87171" if pred == 1 else "#34d399"
        st.markdown(f"""
        <div style='font-size:1rem; color:rgba(255,255,255,0.8); line-height:1.9;'>
            <strong style='color:{verdict_color};'>{verdict}</strong> — 
            Churn probability: <strong style='color:#a78bfa;'>{churn_prob:.1%}</strong><br><br>
            <strong>Top churn-pushing factors:</strong><br>
            {', '.join([f'<span class="insight-chip">{f}</span>' for f in top_churn_feat]) if top_churn_feat else '<span class="insight-chip">None</span>'}<br><br>
            <strong>Top retention-supporting factors:</strong><br>
            {', '.join([f'<span class="insight-chip">{f}</span>' for f in top_retain_feat]) if top_retain_feat else '<span class="insight-chip">None</span>'}
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DATASET INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Dataset Insights":
    st.markdown("<div class='section-title'>📈 Dataset Insights</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Exploratory analysis of the Telco Customer Churn dataset.</div>", unsafe_allow_html=True)

    @st.cache_data
    def load_data():
        df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.dropna(inplace=True)
        return df

    try:
        df = load_data()
    except FileNotFoundError:
        st.warning("⚠️ Dataset CSV not found. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project directory.")
        st.stop()

    # KPIs
    churn_rate = (df["Churn"] == "Yes").mean()
    avg_monthly = df["MonthlyCharges"].mean()
    avg_tenure  = df["tenure"].mean()
    total_rev   = df["TotalCharges"].sum()

    k1, k2, k3, k4 = st.columns(4)
    for col, val, lbl in [
        (k1, f"{churn_rate:.1%}", "Churn Rate"),
        (k2, f"${avg_monthly:.0f}", "Avg Monthly Charges"),
        (k3, f"{avg_tenure:.0f} mo", "Avg Tenure"),
        (k4, f"${total_rev/1e6:.1f}M", "Total Revenue"),
    ]:
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row 1 ──────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig_pie = px.pie(
            churn_counts, values="Count", names="Churn",
            color="Churn", color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
            hole=0.55,
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff", title="Churn Distribution", title_x=0.0,
            showlegend=True, legend=dict(font=dict(color="#fff")),
            height=300, margin=dict(t=40, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        fig_box = px.box(
            df, x="Churn", y="tenure", color="Churn",
            color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
            labels={"tenure": "Tenure (months)"},
        )
        fig_box.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff", title="Tenure by Churn Status", title_x=0.0,
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)", showgrid=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
            showlegend=False, height=300, margin=dict(t=40, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_box, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Charts Row 2 ──────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        contract_churn = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
        fig_bar2 = px.bar(
            contract_churn, x="Contract", y="Count", color="Churn",
            color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
            barmode="group",
        )
        fig_bar2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff", title="Churn by Contract Type", title_x=0.0,
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
            legend=dict(font=dict(color="#fff")),
            height=300, margin=dict(t=40, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_bar2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        fig_hist = px.histogram(
            df, x="MonthlyCharges", color="Churn",
            color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
            nbins=40, barmode="overlay", opacity=0.75,
        )
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff", title="Monthly Charges Distribution", title_x=0.0,
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
            legend=dict(font=dict(color="#fff")),
            height=300, margin=dict(t=40, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Internet Service Churn ────────────────────────────────────────────────
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    internet_churn = df.groupby(["InternetService", "Churn"]).size().reset_index(name="Count")
    fig_int = px.bar(
        internet_churn, x="InternetService", y="Count", color="Churn",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
        barmode="group", text="Count",
    )
    fig_int.update_traces(textposition="outside", textfont_color="#fff")
    fig_int.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#fff", title="Churn by Internet Service Type", title_x=0.0,
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
        legend=dict(font=dict(color="#fff")),
        height=320, margin=dict(t=40, b=10, l=0, r=0),
    )
    st.plotly_chart(fig_int, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Raw data preview ──────────────────────────────────────────────────────
    with st.expander("🗃️ View Raw Dataset (first 100 rows)"):
        st.dataframe(df.head(100), use_container_width=True)
