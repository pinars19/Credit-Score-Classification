
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("credit_score_model.pkl")

st.set_page_config(
    page_title="Credit Score Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("Credit Score Classification")
st.write("Enter customer financial information to predict the credit score.")

with st.form("prediction_form"):

    age = st.number_input("Age", 18, 100, 35)
    occupation = st.selectbox(
        "Occupation",
        ["Accountant", "Architect", "Developer", "Doctor",
         "Engineer", "Teacher", "Writer", "Mechanic"]
    )

    annual_income = st.number_input("Annual Income", min_value=1.0, value=50000.0)
    monthly_salary = st.number_input("Monthly Inhand Salary", min_value=1.0, value=4000.0)

    bank_accounts = st.number_input("Number of Bank Accounts", 0, 20, 5)
    credit_cards = st.number_input("Number of Credit Cards", 0, 20, 5)
    interest_rate = st.number_input("Interest Rate", 0, 100, 15)
    num_loans = st.number_input("Number of Loans", 0, 20, 3)
    delay = st.number_input("Delay from Due Date", 0, 100, 10)
    delayed_payments = st.number_input("Number of Delayed Payments", 0, 50, 3)

    changed_limit = st.number_input("Changed Credit Limit", value=10.0)
    inquiries = st.number_input("Credit Inquiries", 0, 50, 3)

    credit_mix = st.selectbox(
        "Credit Mix", ["Good", "Standard", "Bad"]
    )

    debt = st.number_input("Outstanding Debt", min_value=0.0, value=10000.0)
    utilization = st.number_input("Credit Utilization Ratio", 0.0, 100.0, 40.0)
    history = st.number_input("Credit History Age (Years)", 0, 60, 10)
    emi = st.number_input("Total EMI per Month", min_value=0.0, value=500.0)
    invested = st.number_input("Amount Invested Monthly", min_value=0.0, value=300.0)
    balance = st.number_input("Monthly Balance", value=2000.0)

    submitted = st.form_submit_button("Predict Credit Score")

if submitted:

    input_data = pd.DataFrame([{
        "Age": age,
        "Occupation": occupation,
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": monthly_salary,
        "Num_Bank_Accounts": bank_accounts,
        "Num_Credit_Card": credit_cards,
        "Interest_Rate": interest_rate,
        "Num_of_Loan": num_loans,
        "Delay_from_due_date": delay,
        "Num_of_Delayed_Payment": delayed_payments,
        "Changed_Credit_Limit": changed_limit,
        "Num_Credit_Inquiries": inquiries,
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": debt,
        "Credit_Utilization_Ratio": utilization,
        "Credit_History_Age_Years": history,
        "Total_EMI_per_month": emi,
        "Amount_invested_monthly": invested,
        "Monthly_Balance": balance
    }])

    input_data["Debt_to_Income_Ratio"] = (
        input_data["Outstanding_Debt"] /
        input_data["Annual_Income"]
    )

    input_data["EMI_to_Salary_Ratio"] = (
        input_data["Total_EMI_per_month"] /
        input_data["Monthly_Inhand_Salary"]
    )

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Credit Score: {prediction}")

    st.caption(
        "Educational demonstration using synthetic data. "
        "This prediction is not a real credit assessment."
    )
