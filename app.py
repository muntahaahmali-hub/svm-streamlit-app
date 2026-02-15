import streamlit as st
import pandas as pd
import joblib

# تحميل الأشياء المحفوظة
bundle = joblib.load("svm_ui_bundle.joblib")
svm_model = bundle["svm_model"]
scaler = bundle["scaler"]
feature_names = bundle["feature_names"]
df_encoder = bundle["df_encoder"]
st.title("Breast Cancer Classification - SVM UI")
st.write("ادخلي قيم الخصائص (Features) ثم اضغطي Predict")

# إدخال قيم الميزات
inputs = {}
for col in feature_names:
    inputs[col] = st.number_input(col, value=0.0)
if st.button("Predict"):
 # صف واحد DataFrame بنفس أعمدة التدريب
    new_data = pd.DataFrame([inputs])
  # لازم StandardScaler قبل التنبؤ لأن تدريب SVM كان على x_train_std
    new_std = scaler.transform(new_data)

    # التنبؤ
    pred_num = svm_model.predict(new_std)[0]

    # رجّعيها للتسمية الأصلية (B/M)
    pred_label = df_encoder.inverse_transform([pred_num])[0]
    st.subheader("Result")
    st.success(f"Prediction (label): {pred_label}")
    st.write(f"Prediction (encoded): {pred_num}")
