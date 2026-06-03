import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')
 
# ─── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
# ─── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .high-risk   { border-left-color: #e74c3c !important; }
    .medium-risk { border-left-color: #f39c12 !important; }
    .low-risk    { border-left-color: #27ae60 !important; }
    .risk-badge-high   { background:#fdecea; color:#c0392b; padding:4px 12px; border-radius:20px; font-weight:600; }
    .risk-badge-medium { background:#fef9e7; color:#d68910; padding:4px 12px; border-radius:20px; font-weight:600; }
    .risk-badge-low    { background:#eafaf1; color:#1e8449; padding:4px 12px; border-radius:20px; font-weight:600; }
</style>
""", unsafe_allow_html=True)
 
# ─── Load Model & Data ─────────────────────────────────────────
@st.cache_resource
def load_model():
    model        = joblib.load('models/best_model.pkl')
    imputer      = joblib.load('models/imputer.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    return model, imputer, feature_names
 
@st.cache_data
def load_results():
    return pd.read_csv('reports/predictions_for_powerbi.csv')
 
model, imputer, feature_names = load_model()
results_df = load_results()
 
# ─── Sidebar Navigation ────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/bank.png", width=60)
st.sidebar.title("Loan Default Prediction")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Dashboard", "🔍 Predict Single Applicant", "📈 Model Performance", "📋 Data Explorer"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** XGBoost")
st.sidebar.markdown(f"**AUC-ROC:** 0.7689")
st.sidebar.markdown("**Dataset:** Home Credit")
 
# ══════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Loan Default Risk Dashboard")
    st.markdown("Overview of model predictions and borrower risk segments")
 
    # ── KPI Cards ──
    total       = len(results_df)
    high_risk   = (results_df['RISK_SEGMENT'] == 'High Risk').sum()
    medium_risk = (results_df['RISK_SEGMENT'] == 'Medium Risk').sum()
    low_risk    = (results_df['RISK_SEGMENT'] == 'Low Risk').sum()
    avg_prob    = results_df['XGB_PROB'].mean() * 100
 
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Applicants",  f"{total:,}")
    col2.metric("High Risk",         f"{high_risk:,}",   f"{high_risk/total*100:.1f}%")
    col3.metric("Medium Risk",       f"{medium_risk:,}", f"{medium_risk/total*100:.1f}%")
    col4.metric("Low Risk",          f"{low_risk:,}",    f"{low_risk/total*100:.1f}%")
    col5.metric("Avg Default Prob",  f"{avg_prob:.1f}%")
 
    st.markdown("---")
 
    col1, col2 = st.columns(2)
 
    # ── Risk Segment Pie ──
    with col1:
        st.subheader("Risk Segment Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = results_df['RISK_SEGMENT'].value_counts()
        colors = {'High Risk': '#e74c3c', 'Medium Risk': '#f39c12', 'Low Risk': '#27ae60'}
        ax.pie(counts, labels=counts.index, autopct='%1.1f%%',
               colors=[colors[k] for k in counts.index],
               startangle=90, wedgeprops={'edgecolor':'white','linewidth':2})
        st.pyplot(fig)
        plt.close()
 
    # ── Default Prob Distribution ──
    with col2:
        st.subheader("Default Probability Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(results_df[results_df['ACTUAL']==0]['XGB_PROB'],
                bins=50, alpha=0.6, color='steelblue', label='No Default', density=True)
        ax.hist(results_df[results_df['ACTUAL']==1]['XGB_PROB'],
                bins=50, alpha=0.6, color='tomato',    label='Default',    density=True)
        ax.set_xlabel('Predicted Default Probability')
        ax.set_ylabel('Density')
        ax.legend()
        st.pyplot(fig)
        plt.close()
 
    st.markdown("---")
 
    col1, col2 = st.columns(2)
 
    # ── Risk by Age Group ──
    with col1:
        st.subheader("Default Rate by Age Group")
        df_plot = results_df.copy()
        df_plot['AGE_GROUP'] = pd.cut(df_plot['AGE_YEARS'],
                                       bins=[0,25,35,45,55,100],
                                       labels=['<25','25-35','35-45','45-55','55+'])
        age_risk = df_plot.groupby('AGE_GROUP')['XGB_PROB'].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(age_risk['AGE_GROUP'].astype(str), age_risk['XGB_PROB']*100,
                      color='steelblue', edgecolor='white')
        ax.set_ylabel('Avg Default Probability (%)')
        ax.set_xlabel('Age Group')
        for bar, val in zip(bars, age_risk['XGB_PROB']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{val*100:.1f}%', ha='center', fontsize=9)
        st.pyplot(fig)
        plt.close()
 
    # ── Credit Income Ratio vs Risk ──
    with col2:
        st.subheader("Credit-to-Income Ratio vs Default Risk")
        fig, ax = plt.subplots(figsize=(6, 4))
        sample = results_df.sample(min(2000, len(results_df)), random_state=42)
        scatter = ax.scatter(
            sample['CREDIT_INCOME_RATIO'].clip(0, 20),
            sample['XGB_PROB'],
            c=sample['ACTUAL'], cmap='RdYlGn_r',
            alpha=0.4, s=10
        )
        ax.set_xlabel('Credit / Income Ratio')
        ax.set_ylabel('Default Probability')
        plt.colorbar(scatter, ax=ax, label='Actual Default')
        st.pyplot(fig)
        plt.close()
 
 
# ══════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT SINGLE APPLICANT
# ══════════════════════════════════════════════════════════════
elif page == "🔍 Predict Single Applicant":
    st.title("🔍 Predict Loan Default Risk")
    st.markdown("Enter applicant details to get an instant risk prediction")
 
    col1, col2, col3 = st.columns(3)
 
    with col1:
        st.subheader("Personal Info")
        age           = st.slider("Age (years)", 18, 70, 35)
        employment_yr = st.slider("Years Employed", 0, 40, 5)
        family_members = st.slider("Family Members", 1, 10, 2)
 
    with col2:
        st.subheader("Financial Info")
        income        = st.number_input("Annual Income (₹)", 50000, 10000000, 300000, step=10000)
        credit_amount = st.number_input("Loan Amount (₹)",   50000, 5000000,  500000, step=10000)
        annuity       = st.number_input("Monthly Annuity (₹)", 1000, 200000,  15000,  step=1000)
        goods_price   = st.number_input("Goods Price (₹)",   50000, 5000000,  450000, step=10000)
 
    with col3:
        st.subheader("Credit Scores")
        ext1 = st.slider("External Score 1", 0.0, 1.0, 0.5, 0.01)
        ext2 = st.slider("External Score 2", 0.0, 1.0, 0.5, 0.01)
        ext3 = st.slider("External Score 3", 0.0, 1.0, 0.5, 0.01)
 
    st.markdown("---")
 
    if st.button("🔮 Predict Default Risk", use_container_width=True):
 
        # Build feature vector matching training features
        input_data = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
 
        # Fill known values
        mapping = {
            'AGE_YEARS'            : age,
            'EMPLOYMENT_YEARS'     : employment_yr,
            'AMT_INCOME_TOTAL'     : income,
            'AMT_CREDIT'           : credit_amount,
            'AMT_ANNUITY'          : annuity,
            'AMT_GOODS_PRICE'      : goods_price,
            'CNT_FAM_MEMBERS'      : family_members,
            'EXT_SOURCE_1'         : ext1,
            'EXT_SOURCE_2'         : ext2,
            'EXT_SOURCE_3'         : ext3,
            'ANNUITY_INCOME_RATIO' : annuity / (income + 1),
            'CREDIT_INCOME_RATIO'  : credit_amount / (income + 1),
            'CREDIT_GOODS_RATIO'   : credit_amount / (goods_price + 1),
            'INCOME_PER_PERSON'    : income / (family_members + 1),
            'LOAN_TERM_MONTHS'     : credit_amount / (annuity + 1),
            'EXT_SOURCE_MEAN'      : np.mean([ext1, ext2, ext3]),
            'EXT_SOURCE_STD'       : np.std([ext1, ext2, ext3]),
            'EXT_SOURCE_PRODUCT'   : ext1 * ext2 * ext3,
            'EXT_SOURCE_MIN'       : min(ext1, ext2, ext3),
            'EMPLOYED_TO_AGE_RATIO': employment_yr / (age + 1),
        }
        for col, val in mapping.items():
            if col in input_data.columns:
                input_data[col] = val
 
        prob = model.predict_proba(input_data)[0][1]
        pred = int(prob >= 0.5)
 
        # Risk label
        if prob >= 0.7:
            risk = "High Risk"
            badge = "risk-badge-high"
            color = "#e74c3c"
            advice = "⚠️ High probability of default. Consider rejecting or requiring collateral."
        elif prob >= 0.4:
            risk = "Medium Risk"
            badge = "risk-badge-medium"
            color = "#f39c12"
            advice = "⚡ Moderate risk. Consider additional verification or reduced loan amount."
        else:
            risk = "Low Risk"
            badge = "risk-badge-low"
            color = "#27ae60"
            advice = "✅ Low default risk. Likely safe to approve."
 
        col1, col2, col3 = st.columns(3)
        col1.metric("Default Probability", f"{prob*100:.1f}%")
        col2.metric("Risk Segment", risk)
        col3.metric("Decision", "Reject" if pred == 1 else "Approve")
 
        st.markdown(f"<p style='font-size:16px'>{advice}</p>", unsafe_allow_html=True)
 
        # Gauge chart
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(['Risk'], [prob],       color=color,    height=0.4)
        ax.barh(['Risk'], [1 - prob],   left=[prob],    color='#ecf0f1', height=0.4)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Default Probability')
        ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold 0.5')
        ax.text(prob, 0, f' {prob*100:.1f}%', va='center', fontweight='bold', color=color)
        ax.legend()
        st.pyplot(fig)
        plt.close()
 
 
# ══════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
 
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("XGBoost AUC-ROC",    "0.7689")
    col2.metric("Random Forest AUC",  "0.7072")
    col3.metric("Accuracy",           "92%")
    col4.metric("Training Samples",   "~490K (after SMOTE)")
 
    st.markdown("---")
 
    # Load saved chart images if available
    charts = {
        "ROC & PR Curves"     : "reports/07_roc_pr_curves.png",
        "Confusion Matrix"    : "reports/08_confusion_matrix.png",
        "Feature Importance"  : "reports/09_feature_importance.png",
    }
 
    for title, path in charts.items():
        if os.path.exists(path):
            st.subheader(title)
            st.image(path)
        else:
            st.warning(f"{title} chart not found at {path}")
 
    st.markdown("---")
    st.subheader("Classification Report — XGBoost")
    report_data = {
        'Class'    : ['No Default', 'Default', 'Macro Avg', 'Weighted Avg'],
        'Precision': [0.92, 0.57, 0.75, 0.89],
        'Recall'   : [1.00, 0.03, 0.51, 0.92],
        'F1-Score' : [0.96, 0.05, 0.50, 0.88],
        'Support'  : [56538, 4965, 61503, 61503]
    }
    st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)
 
 
# ══════════════════════════════════════════════════════════════
# PAGE 4 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════
elif page == "📋 Data Explorer":
    st.title("📋 Prediction Data Explorer")
 
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        seg_filter = st.multiselect(
            "Risk Segment",
            options=['High Risk', 'Medium Risk', 'Low Risk'],
            default=['High Risk', 'Medium Risk', 'Low Risk']
        )
    with col2:
        actual_filter = st.multiselect(
            "Actual Outcome",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda x: 'Default' if x == 1 else 'No Default'
        )
    with col3:
        prob_range = st.slider("Probability Range", 0.0, 1.0, (0.0, 1.0), 0.01)
 
    filtered = results_df[
        (results_df['RISK_SEGMENT'].isin(seg_filter)) &
        (results_df['ACTUAL'].isin(actual_filter)) &
        (results_df['XGB_PROB'] >= prob_range[0]) &
        (results_df['XGB_PROB'] <= prob_range[1])
    ].copy()
 
    filtered['XGB_PROB'] = filtered['XGB_PROB'].round(4)
 
    st.markdown(f"Showing **{len(filtered):,}** of **{len(results_df):,}** records")
    st.dataframe(filtered, use_container_width=True, height=400)
 
    # Download
    csv = filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv,
        file_name='filtered_predictions.csv',
        mime='text/csv',
        use_container_width=True
    )
 