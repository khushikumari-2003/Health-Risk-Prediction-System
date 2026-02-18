# =========================================================
# SMART HEALTH RISK PREDICTION SYSTEM (FINAL COMPLETE)
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
from fpdf import FPDF
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Health Risk System", layout="wide")

# ---------------- DATABASE ----------------
conn = sqlite3.connect("patient_history.db", check_same_thread=False)
cursor = conn.cursor()

# ✅ FIX: Correct table definition
cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    weight REAL,
    height REAL,
    disease TEXT,
    risk TEXT,
    city TEXT,
    date TEXT
)
""")
conn.commit()

# ================= OPD CONSULTATION DATA =================
OPD_DATA = {

    # -------- GENERAL --------
    "Flu": [
        ("AIIMS", "Dr. K. Singh", "General Physician", "8:00 AM - 11:00 AM", "Delhi"),
        ("Apollo Clinic", "Dr. Neha Verma", "Internal Medicine", "9:00 AM - 12:00 PM", "Mumbai")
    ],

    "Viral Fever": [
        ("City Hospital", "Dr. R. Sharma", "General Physician", "9:00 AM - 12:00 PM", "Delhi"),
        ("Fortis", "Dr. A. Gupta", "General Physician", "11:00 AM - 2:00 PM", "Delhi")
    ],

    "Diabetes": [
        ("AIIMS", "Dr. K. Singh", "Endocrinologist", "8:00 AM - 11:00 AM", "Delhi"),
        ("Apollo Hospital", "Dr. Neha Verma", "Endocrinologist", "9:00 AM - 12:00 PM", "Mumbai")
    ],

    # -------- HEART --------
    "Heart Disease": [
        ("AIIMS", "Dr. Balram Bhargava", "Cardiologist", "9:00 AM - 12:00 PM", "Delhi"),
        ("Medanta", "Dr. Arvinder Singh", "Cardiologist", "10:00 AM - 1:00 PM", "Gurgaon")
    ],

    "Coronary Artery Disease": [
        ("Fortis", "Dr. R. Gupta", "Interventional Cardiologist", "10:00 AM - 1:00 PM", "Gurgaon")
    ],

    "Arrhythmia": [
        ("Medanta", "Dr. A. Arvinder", "Electrophysiologist", "10:00 AM - 1:00 PM", "Gurgaon")
    ],

    # -------- BRAIN --------
    "Migraine": [
        ("AIIMS", "Dr. N. Verma", "Neurologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Epilepsy": [
        ("NIMHANS", "Dr. A. Rao", "Neurologist", "10:00 AM - 1:00 PM", "Bangalore")
    ],

    "Stroke": [
        ("AIIMS", "Dr. P. Mathur", "Neurologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    # -------- SKIN --------
    "Fungal infection": [
        ("AIIMS", "Dr. A. Khanna", "Dermatologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Psoriasis": [
        ("AIIMS", "Dr. A. Khanna", "Dermatologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Eczema": [
        ("Fortis", "Dr. N. Gupta", "Dermatologist", "10:00 AM - 1:00 PM", "Delhi")
    ],

    # -------- STOMACH --------
    "Hepatitis": [
        ("AIIMS", "Dr. R. Khurana", "Hepatologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Gastritis": [
        ("AIIMS", "Dr. R. Khurana", "Gastroenterologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Peptic Ulcer": [
        ("Medanta", "Dr. P. Gupta", "Gastroenterologist", "4:00 PM - 7:00 PM", "Gurgaon")
    ],

    "Dimorphic hemorrhoids(piles)": [
        ("AIIMS", "Dr. R. K. Sharma", "General Surgeon", "9:00 AM - 12:00 PM", "Delhi")
    ],

    # -------- CANCER --------
    "Lung Cancer": [
        ("AIIMS", "Dr. A. Sharma", "Oncologist", "9:00 AM - 12:00 PM", "Delhi")
    ],

    "Breast Cancer": [
        ("Apollo Cancer Centre", "Dr. P. Rao", "Oncologist", "11:00 AM - 2:00 PM", "Chennai")
    ],

    "Blood Cancer": [
        ("Tata Memorial Hospital", "Dr. A. Kulkarni", "Hematologist", "10:00 AM - 1:00 PM", "Mumbai")
    ],

    # -------- DEFAULT --------
    "DEFAULT": [
        ("City General Hospital", "OPD Desk", "General Medicine", "9:00 AM - 5:00 PM", "India"),
        ("AIIMS", "OPD Desk", "General OPD", "8:00 AM - 2:00 PM", "Delhi"),
        ("Apollo Hospital", "OPD Desk", "General OPD", "9:00 AM - 6:00 PM", "Mumbai")
    ]
}

# ================= DISEASE → CATEGORY =================
DISEASE_CATEGORIES = {
    "Heart": ["Heart Disease", "Coronary Artery Disease", "Arrhythmia"],
    "Brain": ["Migraine", "Epilepsy", "Stroke"],
    "Skin": ["Fungal infection", "Psoriasis", "Eczema"],
    "Stomach": ["Hepatitis", "Gastritis", "Peptic Ulcer", "Dimorphic hemorrhoids(piles)"],
    "Cancer": ["Lung Cancer", "Breast Cancer", "Blood Cancer"],
    "General": ["Flu", "Viral Fever", "Diabetes"]
}

# ---------------- HELPERS ----------------
def safe_text(text):
    return str(text).replace("–", "-").replace("—", "-")

def get_opd_list(disease, city):
    disease_opds = OPD_DATA.get(disease, [])
    city_match = [o for o in disease_opds if o[4].lower() == city.lower()]
    return city_match if city_match else OPD_DATA["DEFAULT"]

# ---------------- LOAD DATA ----------------
train_df = pd.read_csv("train_disease.csv")
test_df = pd.read_csv("test_disease.csv")

train_df = train_df.loc[:, ~train_df.columns.str.contains("^Unnamed")]
test_df = test_df.loc[:, ~test_df.columns.str.contains("^Unnamed")]

TARGET = [c for c in train_df.columns if c.lower() in ["disease", "prognosis", "label"]][0]

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]
X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train)
y_test_enc = encoder.transform(y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

@st.cache_resource
def train_model():
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train_scaled, y_train_enc)
    acc = accuracy_score(y_test_enc, model.predict(X_test_scaled))
    return model, acc

model, accuracy = train_model()

# ---------------- PDF ----------------
def generate_pdf(patient, disease, risk, city):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, "Medical Health Report", ln=True, align="C")
    pdf.ln(5)

    for k, v in patient.items():
        pdf.cell(200, 8, f"{k}: {safe_text(v)}", ln=True)

    pdf.ln(4)
    pdf.cell(200, 8, f"Disease: {safe_text(disease)}", ln=True)
    pdf.cell(200, 8, f"Risk Level: {risk}", ln=True)
    pdf.ln(5)

    pdf.cell(200, 8, "OPD Consultation", ln=True)

    for i, opd in enumerate(get_opd_list(disease, city), 1):
        pdf.multi_cell(
            0, 8,
            f"{i}. Hospital: {safe_text(opd[0])}\n"
            f"Doctor: {safe_text(opd[1])}\n"
            f"Specialization: {safe_text(opd[2])}\n"
            f"Timing: {safe_text(opd[3])}\n"
            f"City: {safe_text(opd[4])}\n"
        )

    filename = f"medical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# ---------------- UI ----------------
st.title("🩺 Smart Health Risk Prediction System")

st.sidebar.header("👤 Patient Information")
name = st.sidebar.text_input("Name")
age = st.sidebar.number_input("Age", 1, 120)
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
weight = st.sidebar.number_input("Weight (kg)", 1.0, 200.0)
height = st.sidebar.number_input("Height (cm)", 50.0, 250.0)

city = st.sidebar.selectbox(
    "City",
    sorted({h[4] for v in OPD_DATA.values() for h in v})
)

st.subheader("🧪 Symptoms (0 = No, 1 = Yes)")
user_input = [st.number_input(col, 0, 1, 0) for col in X_train.columns]

if st.button("🔍 Predict Disease"):
    input_scaled = scaler.transform([user_input])
    pred = model.predict(input_scaled)[0]
    disease = encoder.inverse_transform([pred])[0]
    confidence = np.max(model.predict_proba(input_scaled)) * 100
    risk = "High" if confidence >= 75 else "Medium" if confidence >= 40 else "Low"

    st.success(f"🦠 Disease: {disease}")
    st.warning(f"⚠ Risk Level: {risk}")
    st.info(f"📊 Confidence: {confidence:.2f}%")

    # ✅ FIX: Correct INSERT
    cursor.execute(
        """
        INSERT INTO history
        (name, age, gender, weight, height, disease, risk, city, date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            name, age, gender, weight, height,
            disease, risk, city,
            datetime.now().strftime("%Y-%m-%d %H:%M")
        )
    )
    conn.commit()

    pdf_file = generate_pdf(
        {
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Weight": f"{weight} kg",
            "Height": f"{height} cm",
            "City": city
        },
        disease, risk, city
    )

    st.download_button("📄 Download Medical PDF", open(pdf_file, "rb"), file_name=pdf_file)

st.subheader("📊 Disease Trends")
st.subheader("📜 Patient History Records")

history_df = pd.read_sql(
    "SELECT * FROM history ORDER BY date DESC",
    conn
)

st.dataframe(history_df)

history_df = pd.read_sql("SELECT * FROM history", conn)
if not history_df.empty:
    st.bar_chart(history_df["disease"].value_counts())

st.sidebar.success(f"✅ Model Accuracy: {accuracy*100:.2f}%")
