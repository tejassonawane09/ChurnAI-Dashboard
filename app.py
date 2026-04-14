import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="ChurnAI Dashboard",
    page_icon="🚀",
    layout="wide"
)

# -------------------- LOAD MODEL --------------------
model = pickle.load(open("model.pkl", "rb"))

# -------------------- HEADER --------------------
st.markdown("""
# 🚀 ChurnAI Dashboard  
### Smart Customer Churn Prediction System
""")

st.divider()

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.header("🧾 Customer Details")
    
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.sidebar.title("Customer Input")

    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges", 0, 200, 50)
    total_charges = st.slider("Total Charges", 0, 10000, 1000)

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    contract_map = {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2
    }

    contract = contract_map[contract]

    predict_btn = st.button("🔍 Predict")

# -------------------- MAIN --------------------
if predict_btn:

    data = np.array([[tenure, monthly_charges, total_charges, contract]])

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0]

    churn_prob = prob[1]
    stay_prob = prob[0]

    # -------------------- METRICS --------------------
    st.subheader("📊 Key Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Risk", f"{round(churn_prob*100,2)}%")
    col2.metric("Stay Chance", f"{round(stay_prob*100,2)}%")
    col3.metric("Tenure", f"{tenure} months")

    st.divider()

    # -------------------- RESULT + GAUGE --------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧠 Prediction Result")

        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
        else:
            st.success("✅ Customer is likely to STAY")

    with col2:
        st.subheader("📈 Churn Probability Gauge")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_prob * 100,
            title={'text': "Churn %"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 80], 'color': "orange"},
                    {'range': [80, 100], 'color': "red"},
                ]
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------- BAR CHART --------------------
    st.subheader("📊 Probability Distribution")

    fig2 = px.bar(
        x=["Stay", "Churn"],
        y=[stay_prob, churn_prob],
        labels={'x': 'Outcome', 'y': 'Probability'},
        text=[round(stay_prob,2), round(churn_prob,2)]
    )

    st.plotly_chart(fig2, use_container_width=True)

    # -------------------- FEATURE IMPORTANCE --------------------
    st.divider()
    st.subheader("🔍 Feature Importance")

    try:
        importance = model.coef_[0]
        features = ["Tenure", "MonthlyCharges", "TotalCharges", "Contract"]

        fig3 = px.bar(
            x=importance,
            y=features,
            orientation='h',
            labels={'x': 'Impact', 'y': 'Feature'}
        )

        st.plotly_chart(fig3, use_container_width=True)

    except:
        st.info("Feature importance not available")

else:
    st.info("👈 Fill details from sidebar and click Predict")

# -------------------- ABOUT --------------------
st.divider()

with st.expander("📖 About Project"):
    st.write("""
This ML app predicts customer churn.

🔹 Model: Logistic Regression  
🔹 Tools: Python, Streamlit, Plotly  
🔹 Purpose: Help businesses reduce customer loss  

✔ Real-time prediction  
✔ Interactive dashboards  
✔ Business insights  
""")

# -------------------- FOOTER --------------------
st.divider()
st.caption("Made by Tejas Sonawane 🚀")