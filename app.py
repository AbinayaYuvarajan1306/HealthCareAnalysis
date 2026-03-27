import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression

# --- CONFIGURATION ---
st.set_page_config(page_title="Patient Health Analytics Pro", layout="wide")
sns.set_theme(style="darkgrid", palette="muted")

# --- DATA GENERATION (CACHED) ---
@st.cache_data
def get_health_data():
    np.random.seed(42)
    data = {
        "Patient_ID": range(5001, 5151),
        "Age": np.random.randint(20, 85, 150),
        "BMI": np.random.uniform(18, 40, 150),
        "Systolic_BP": np.random.randint(90, 180, 150),
        "Cholesterol_Level": np.random.randint(120, 300, 150),
        "Daily_Steps": np.random.randint(1000, 15000, 150)
    }
    df = pd.DataFrame(data)
    
    # Feature Engineering: Risk Score
    # Risk increases with Age, BMI, and BP
    df["Health_Risk_Score"] = (df["Age"] * 0.2) + (df["BMI"] * 0.5) + (df["Systolic_BP"] * 0.3)
    
    # Target: High_Risk (1) if Score > threshold
    df["Is_High_Risk"] = (df["Health_Risk_Score"] > 65).astype(int)
    
    # Categorize Age Group
    def get_age_group(age):
        if age < 35: return "Young Adult"
        elif 35 <= age < 60: return "Middle Aged"
        else: return "Senior"
    
    df["Age_Group"] = df["Age"].apply(get_age_group)
    return df

df = get_health_data()

# --- SIDEBAR ---
st.sidebar.title("🏥 Clinical Strategy")
menu = st.sidebar.radio("Menu", ["Patient Dashboard", "Vitals Analysis", "Risk Comparison", "Risk Predictor"])

# --- PAGE 1: DASHBOARD ---
if menu == "Patient Dashboard":
    st.title("📋 Patient Population Overview")
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Patients", len(df))
    m2.metric("Avg Systolic BP", int(df["Systolic_BP"].mean()))
    m3.metric("High Risk Rate", f"{df['Is_High_Risk'].mean()*100:.1f}%")
    m4.metric("Avg BMI", round(df["BMI"].mean(), 1))

    st.subheader("Critical Patient Records (High Risk Score)")
    st.table(df.nlargest(5, "Health_Risk_Score")[["Patient_ID", "Age", "Systolic_BP", "Is_High_Risk", "Age_Group"]])

# --- PAGE 2: VITALS ANALYSIS ---
elif menu == "Vitals Analysis":
    st.title("📊 Vitals Deep Dive")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution of BMI")
        fig, ax = plt.subplots()
        sns.histplot(df["BMI"], kde=True, color="teal", ax=ax)
        ax.set_xlabel("Body Mass Index (BMI)")
        st.pyplot(fig)
        
    with col2:
        st.subheader("Age vs. Systolic Blood Pressure")
        fig, ax = plt.subplots()
        sns.regplot(data=df, x="Age", y="Systolic_BP", scatter_kws={'alpha':0.5}, line_kws={'color':'red'}, ax=ax)
        st.pyplot(fig)

    st.divider()
    
    st.subheader("Health Risk Score by Age")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=df, x="Age", y="Health_Risk_Score", marker="o", color="orange", ax=ax)
    st.pyplot(fig)

# --- PAGE 3: RISK COMPARISON ---
elif menu == "Risk Comparison":
    st.title("🔬 Demographic Risk Analysis")
    
    colA, colB = st.columns(2)
    
    with colA:
        st.subheader("Risk Score by Age Group")
        fig, ax = plt.subplots()
        # Boxplot shows spread of risk per age category
        sns.boxplot(data=df, x="Age_Group", y="Health_Risk_Score", palette="Set1", ax=ax)
        st.pyplot(fig)

    with colB:
        st.subheader("High Risk vs. Low Risk Count")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="Is_High_Risk", palette=["#66B2FF", "#FF9999"], ax=ax)
        ax.set_xticklabels(["Low Risk", "High Risk"])
        st.pyplot(fig)

# --- PAGE 4: RISK PREDICTOR ---
elif menu == "Risk Predictor":
    st.title("🚀 Patient Risk Predictor (ML)")
    
    st.header("Enter Patient Vitals")
    c1, c2, c3 = st.columns(3)
    age_input = c1.number_input("Patient Age", 18, 100, 45)
    bmi_input = c2.slider("BMI Score", 15.0, 50.0, 25.0)
    bp_input = c3.slider("Systolic BP", 80, 200, 120)
    
    steps = st.number_input("Average Daily Steps", 0, 20000, 5000)

    # Models
    X_log = df[["Age", "BMI", "Systolic_BP"]]
    y_log = df["Is_High_Risk"]
    model_log = LogisticRegression().fit(X_log, y_log)
    
    prob = model_log.predict_proba([[age_input, bmi_input, bp_input]])[0][1]
    
    st.divider()
    res1, res2 = st.columns(2)
    res1.metric("Probability of High Risk", f"{prob*100:.1f}%")
    
    if prob > 0.6:
        res2.error("⚠️ Warning: High Clinical Risk Detected")
    else:
        res2.success("✅ Patient categorized as Low Risk")
        
    st.progress(prob)