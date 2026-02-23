import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

st.title("🎓 EduSafe AI - Phát hiện nguy cơ bỏ học")

st.markdown("Upload file Excel chứa dữ liệu học sinh")

uploaded_file = st.file_uploader("Chọn file Excel", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    st.subheader("📊 Dữ liệu đầu vào")
    st.dataframe(df)

    # Kiểm tra cột bắt buộc
    required_columns = ["diem_tb", "ty_le_chuyen_can", "vi_pham", "hoan_canh_kho_khan", "bo_hoc"]
    if all(col in df.columns for col in required_columns):

        X = df[["diem_tb", "ty_le_chuyen_can", "vi_pham", "hoan_canh_kho_khan"]]
        y = df["bo_hoc"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = LogisticRegression()
        model.fit(X_train, y_train)

        # Tính xác suất rủi ro
        df["risk_score"] = model.predict_proba(X)[:, 1]

        # Phân loại mức độ
        def classify_risk(score):
            if score < 0.3:
                return "Thấp"
            elif score < 0.6:
                return "Trung bình"
            else:
                return "Cao"

        df["muc_do_rui_ro"] = df["risk_score"].apply(classify_risk)

        st.subheader("🚨 Kết quả phân tích")
        st.dataframe(df[["diem_tb", "ty_le_chuyen_can", "risk_score", "muc_do_rui_ro"]])

        st.subheader("📈 Biểu đồ phân bố rủi ro")
        fig, ax = plt.subplots()
        df["muc_do_rui_ro"].value_counts().plot(kind="bar", ax=ax)
        st.pyplot(fig)

        st.success("Phân tích hoàn tất!")

    else:
        st.error("File phải có các cột: diem_tb, ty_le_chuyen_can, vi_pham, hoan_canh_kho_khan, bo_hoc")
