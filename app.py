import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt


minirocket = joblib.load("minirocket.pkl")
model = joblib.load("ridge_model.pkl")

st.title("Italy Power Demand Classification")
st.write("Aplikasi klasifikasi time series konsumsi daya listrik menggunakan MiniRocket")

st.subheader("Input Time Series")
st.write("Masukkan 96 nilai konsumsi daya listrik (dipisahkan dengan koma atau baris baru)")

input_text = st.text_area(
    "Contoh:\n0.12, 0.15, 0.18, ...",
    height=180
)

if st.button("Prediksi"):
    try:
        data = np.array([float(x) for x in input_text.replace("\n", ",").split(",")])

        if len(data) != 96:
            st.error(f"Input harus 96 nilai, terbaca {len(data)} nilai.")
        else:
            # ===== Prediksi =====
            X = data.reshape(1, 1, 96)
            X_feat = minirocket.transform(X)
            pred = model.predict(X_feat)[0]

            label = "Normal Day" if pred == 1 else "Holiday"
            st.success(f"Hasil Prediksi: **{label}**")

            # ===== Visualisasi Time Series =====
            st.subheader("Visualisasi Time Series Input")

            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(data, linewidth=2)
            ax.set_title("Time Series Konsumsi Daya Listrik (96 titik)")
            ax.set_xlabel("Waktu (interval 15 menit)")
            ax.set_ylabel("Konsumsi Daya (normalized)")
            ax.grid(True)

            st.pyplot(fig)

    except Exception:
        st.error("Format input tidak valid. Gunakan angka yang dipisahkan koma atau baris baru.")

st.subheader("Informasi Model")
st.write("""
- Model: MiniRocket + RidgeClassifier  
- Panjang time series: 96  
- Akurasi model: ±96.5%  
""")
