import joblib
import streamlit as st

model = joblib.load("models/model_logistic_regression.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

st.title("Aplikasi Klasifikasi komentar publik")
st.write("Aplikasi ini dibuat menggunakan Teknologi NLP dengan memanfaatkan model machine learning Logistic Regression")
input = st.text_input("Masukkan komentar anda!")
if st.button("Submit"):
    if input.strip() == "":
        st.warning("Komentar Tidak boleh kosong")
    else:
        vector = tfidf.transform([input])
        prediksi = model.predict(vector)[0]

        label_map ={
        0: "Negatif",
        1: "posistif"
    }
    st.subheader("Hasil Analisis Komentar")
    st.write("**komentar :**", label_map.get(prediksi, prediksi))