# ==========================================
# STREAMLIT DASHBOARD - SMART WATER GRID
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pydeck as pdk

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

st.set_page_config(page_title="Smart Water Grid Dashboard", layout="wide")

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("C:/Users/HP/Downloads/location_aware_gis_leakage_dataset.csv")
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

df = load_data()
if df is None:
    st.stop()

# ==========================================
# PREPROCESSING
# ==========================================

df.drop(columns=['Location_Code'], inplace=True, errors='ignore')

categorical_cols = ['Zone', 'Block', 'Pipe']
encoders = {}

for col in categorical_cols:
    df[col] = df[col].astype(str)
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ==========================================
# FEATURE ENGINEERING
# ==========================================

df['Pressure_Flow_Ratio'] = df['Pressure'] / (df['Flow_Rate'] + 1)
df['Temp_Vibration'] = df['Temperature'] * df['Vibration']
df['Stress_Index'] = df['Pressure'] * df['Vibration']
df['Geo_Cluster'] = df['Latitude'] * df['Longitude']

# ==========================================
# MODEL TRAINING
# ==========================================

@st.cache_resource
def train_model(df):
    X = df.drop('Leakage_Flag', axis=1)
    y = df['Leakage_Flag']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    return model, scaler, X.columns, X_train_scaled, X_test_scaled, y_train, y_test, y_pred

model, scaler, feature_cols, X_train_scaled, X_test_scaled, y_train, y_test, y_pred = train_model(df)

# ==========================================
# UI
# ==========================================

st.title("💧 Smart Water Grid Leakage Detection Dashboard")

# ==========================================
# 📊 MODEL EVALUATION
# ==========================================

st.subheader("📊 Model Evaluation Dashboard")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{accuracy*100:.2f}%")
col2.metric("Precision", f"{precision*100:.2f}%")
col3.metric("Recall", f"{recall*100:.2f}%")
col4.metric("F1 Score", f"{f1*100:.2f}%")

# Train vs Test Accuracy (Overfitting Check)
train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)

st.write("Train Accuracy:", round(train_acc, 4))
st.write("Test Accuracy:", round(test_acc, 4))

# Cross Validation
X_full = df.drop('Leakage_Flag', axis=1)
y_full = df['Leakage_Flag']
X_scaled_full = scaler.fit_transform(X_full)

cv_scores = cross_val_score(model, X_scaled_full, y_full, cv=5)
st.write("Cross Validation Accuracy:", round(cv_scores.mean(), 4))

# Classification Report
st.subheader("📄 Classification Report")
report = classification_report(y_test, y_pred, output_dict=True)
st.dataframe(pd.DataFrame(report).transpose())

# Confusion Matrix
st.subheader("🔢 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
st.pyplot(fig)

# ==========================================
# SIDEBAR INPUT
# ==========================================

st.sidebar.header("Input Sensor Values")

pressure = st.sidebar.slider("Pressure", 0.0, 150.0, 50.0)
flow = st.sidebar.slider("Flow Rate", 0.0, 200.0, 100.0)
temperature = st.sidebar.slider("Temperature", 0.0, 150.0, 80.0)
vibration = st.sidebar.slider("Vibration", 0.0, 10.0, 2.0)
rpm = st.sidebar.slider("RPM", 0, 5000, 2000)
hours = st.sidebar.slider("Operational Hours", 0, 10000, 3000)

zone = st.sidebar.selectbox("Zone", encoders['Zone'].classes_)
block = st.sidebar.selectbox("Block", encoders['Block'].classes_)
pipe = st.sidebar.selectbox("Pipe", encoders['Pipe'].classes_)

lat = st.sidebar.number_input("Latitude", value=25.0)
lon = st.sidebar.number_input("Longitude", value=55.0)

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict():
    sample = pd.DataFrame([{
        'Pressure': pressure,
        'Flow_Rate': flow,
        'Temperature': temperature,
        'Vibration': vibration,
        'RPM': rpm,
        'Operational_Hours': hours,
        'Zone': encoders['Zone'].transform([zone])[0],
        'Block': encoders['Block'].transform([block])[0],
        'Pipe': encoders['Pipe'].transform([pipe])[0],
        'Latitude': lat,
        'Longitude': lon
    }])

    sample['Pressure_Flow_Ratio'] = sample['Pressure'] / (sample['Flow_Rate'] + 1)
    sample['Temp_Vibration'] = sample['Temperature'] * sample['Vibration']
    sample['Stress_Index'] = sample['Pressure'] * sample['Vibration']
    sample['Geo_Cluster'] = sample['Latitude'] * sample['Longitude']

    sample = sample[feature_cols]
    sample_scaled = scaler.transform(sample)

    return model.predict(sample_scaled)[0]

st.subheader("🔮 Prediction Result")

if st.button("Predict Leakage"):
    result = predict()
    if result == 1:
        st.error("⚠️ Leakage / Burst Risk Detected!")
    else:
        st.success("✅ System Normal")

# ==========================================
# 🗺️ SMART MAP (MODEL BASED)
# ==========================================

st.subheader("🧠 Smart Leak Prediction Map")

map_df = df.copy()
X_map = map_df.drop('Leakage_Flag', axis=1)
X_map_scaled = scaler.transform(X_map)

map_df['prediction'] = model.predict(X_map_scaled)

map_df['color'] = map_df['prediction'].apply(
    lambda x: [255, 0, 0, 180] if x == 1 else [0, 200, 0, 160]
)

layer = pdk.Layer(
    "ScatterplotLayer",
    data=map_df,
    get_position='[Longitude, Latitude]',
    get_color='color',
    get_radius=80,
    pickable=True
)

view_state = pdk.ViewState(
    latitude=map_df['Latitude'].mean(),
    longitude=map_df['Longitude'].mean(),
    zoom=10,
)

st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state))

# ==========================================
# 🔥 HEATMAP + CONFIDENCE
# ==========================================

st.subheader("🔥 Leak Risk Heatmap")

probs = model.predict_proba(X_map_scaled)[:, 1]
map_df['confidence'] = probs

heat_layer = pdk.Layer(
    "HeatmapLayer",
    data=map_df,
    get_position='[Longitude, Latitude]',
    get_weight='confidence',
    radiusPixels=60,
)

st.pydeck_chart(pdk.Deck(layers=[heat_layer], initial_view_state=view_state))

# ==========================================
# 📊 FEATURE IMPORTANCE (ADDITIONAL SECTION)
# ==========================================

st.subheader("📊 Feature Importance Analysis")

# Create importance series
importances = pd.Series(model.feature_importances_, index=feature_cols)

# Sort
importances_sorted = importances.sort_values(ascending=False)

# Show table
st.write("### 🔝 Feature Ranking")
st.dataframe(importances_sorted)

# Plot
fig, ax = plt.subplots(figsize=(8,5))
importances_sorted.plot(kind='bar', ax=ax)

ax.set_title("Feature Importance (Random Forest)")
ax.set_ylabel("Importance Score")
ax.set_xlabel("Features")

st.pyplot(fig)

# ==========================================
# 🔥 TOP 3 FEATURES
# ==========================================

st.subheader("🔥 Top 3 Most Important Features")

top3 = importances_sorted.head(3)

for i, (feature, value) in enumerate(top3.items(), 1):
    st.write(f"{i}. {feature} → {round(value, 4)}")