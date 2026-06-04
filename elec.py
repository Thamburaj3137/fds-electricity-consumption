
# Electricity Consumption Analysis with Login System
# ----------------------------------------------------

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------------------------------
# LOGIN SYSTEM
# ----------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 Electricity Consumption Analysis - Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state.logged_in = True
            st.success("Login Successful!")
            st.rerun()
        else:
            st.error("Invalid Username or Password")

    st.stop()

# ----------------------------------------------------
# LOGOUT BUTTON
# ----------------------------------------------------
st.sidebar.success("Logged In")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

# ----------------------------------------------------
# DATASET
# ----------------------------------------------------
data = {
    'House_ID': ['H01','H02','H03','H04','H05','H06','H07','H08','H09','H10',
                 'H11','H12','H13','H14','H15','H16','H17','H18','H19','H20',
                 'H21','H22','H23','H24','H25','H26','H27','H28','H29','H30',
                 'H31','H32','H33','H34','H35','H36','H37','H38','H39','H40',
                 'H41','H42','H43','H44','H45','H46','H47','H48','H49','H50'],

    'Month': ['Jan','Jan','Jan','Jan','Feb','Feb','Feb','Feb','Mar','Mar',
              'Mar','Mar','Apr','Apr','Apr','Apr','May','May','May','May',
              'Jun','Jun','Jun','Jun','Jul','Jul','Jul','Jul','Aug','Aug',
              'Aug','Aug','Sep','Sep','Sep','Sep','Oct','Oct','Oct','Oct',
              'Nov','Nov','Nov','Nov','Dec','Dec','Dec','Dec','Dec','Dec'],

    'Units_Consumed(kWh)': [210,185,95,130,175,220,98,165,240,265,
                            150,180,300,270,200,215,320,350,275,295,
                            310,330,250,270,285,260,190,205,275,290,
                            210,225,240,265,190,205,230,250,175,195,
                            200,180,130,150,220,200,160,175,185,195],

    'Electricity_Bill(₹)': [1260,1110,570,780,1050,1320,588,990,1440,1590,
                            900,1080,1800,1620,1200,1290,1920,2100,1650,1770,
                            1860,1980,1500,1620,1710,1560,1140,1230,1650,1740,
                            1260,1350,1440,1590,1140,1230,1380,1500,1050,1170,
                            1200,1080,780,900,1320,1200,960,1050,1110,1170],

    'Appliance_Usage(hrs/day)': [6.5,5.2,3.8,4.4,5.0,6.7,3.6,4.8,6.9,7.4,
                                 4.2,5.3,7.8,6.8,5.6,5.9,8.0,8.5,6.4,6.9,
                                 7.9,8.3,6.2,6.7,7.0,6.3,5.1,5.5,6.5,6.8,
                                 5.9,6.1,6.7,7.2,5.4,5.7,6.3,6.7,4.8,5.2,
                                 5.4,4.9,4.0,4.3,6.1,5.5,4.6,4.8,5.0,5.2],

    'Temperature(°C)': [22,21,20,19,23,24,22,25,27,29,
                        28,26,30,31,29,30,33,35,34,32,
                        34,36,33,31,30,29,28,27,29,28,
                        27,26,28,29,27,26,25,24,23,22,
                        22,21,20,19,21,20,18,19,20,21],

    'Region': ['Urban','Urban','Rural','Rural','Urban','Urban','Rural','Rural','Urban','Urban',
               'Rural','Rural','Urban','Urban','Rural','Rural','Urban','Urban','Rural','Rural',
               'Urban','Urban','Rural','Rural','Urban','Urban','Rural','Rural','Urban','Urban',
               'Rural','Rural','Urban','Urban','Rural','Rural','Urban','Urban','Rural','Rural',
               'Urban','Urban','Rural','Rural','Urban','Urban','Rural','Rural','Urban','Urban']
}

df = pd.DataFrame(data)

# ----------------------------------------------------
# TRAIN MODEL
# ----------------------------------------------------
X = df[['Temperature(°C)', 'Appliance_Usage(hrs/day)']]
y = df['Units_Consumed(kWh)']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------------------------
# MAIN UI
# ----------------------------------------------------
st.title("⚡ Electricity Consumption Analysis")
st.markdown("### Predict Household Electricity Usage and Bill")

# Sidebar Inputs
st.sidebar.header("Enter Details")

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    min_value=10,
    max_value=45,
    value=30,
    step=1
)

usage = st.sidebar.number_input(
    "Appliance Usage (hrs/day)",
    min_value=1.0,
    max_value=24.0,
    value=6.0,
    step=0.5
)

if st.sidebar.button("Predict Consumption"):

    input_data = np.array([[temperature, usage]])

    predicted_units = model.predict(input_data)[0]

    estimated_bill = predicted_units * 6

    st.subheader("🔍 Prediction Result")

    st.metric(
        "Predicted Units Consumed",
        f"{predicted_units:.2f} kWh"
    )

    st.metric(
        "Estimated Electricity Bill",
        f"₹ {estimated_bill:.2f}"
    )

    st.write("---")
    st.subheader("Dataset Comparison")

    chart_data = df[['Units_Consumed(kWh)', 'Electricity_Bill(₹)']]
    st.bar_chart(chart_data)

# ----------------------------------------------------
# DATASET VIEW
# ----------------------------------------------------
st.write("---")
st.subheader("Dataset Overview")
st.dataframe(df)

# ----------------------------------------------------
# MODEL EVALUATION
# ----------------------------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.write("---")
st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE", f"{mae:.2f}")

with col2:
    st.metric("MSE", f"{mse:.2f}")

with col3:
    st.metric("R² Score", f"{r2:.2f}")
