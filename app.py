import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Konfigurasi halaman
st.set_page_config(
    page_title="Spotify Popularity Analyzer",
    page_icon="🎧",
    layout="wide"
)

# Load model dan evaluasi
model = joblib.load("model_terbaik.pkl")
results = pd.read_csv("hasil_evaluasi.csv")

# Tampilan utama
st.title("🎧 Spotify Popularity Analyzer")
st.write("Analisis dan prediksi popularitas lagu menggunakan Machine Learning.")

st.divider()

st.subheader("📊 Perbandingan Model")

col1, col2, col3 = st.columns(3)

best = results.loc[results["R2 Score"].idxmax()]

col1.metric("Model Terbaik", best["Model"])
col2.metric("R2 Score", f'{best["R2 Score"]:.4f}')
col3.metric("RMSE", f'{best["RMSE"]:.2f}')

st.dataframe(results, use_container_width=True)

st.divider()

st.subheader("🎵 Prediksi Popularitas Lagu")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        duration_ms = st.number_input(
            "Durasi Lagu (ms)", 30000, 600000, 200000
        )
        danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
        energy = st.slider("Energy", 0.0, 1.0, 0.5)
        loudness = st.slider("Loudness", -60.0, 5.0, -7.0)
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.1)
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.3)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)

    with col2:
        explicit = st.selectbox("Explicit", [False, True])
        key = st.selectbox("Key", list(range(12)))
        mode = st.selectbox("Mode", [0, 1])
        liveness = st.slider("Liveness", 0.0, 1.0, 0.2)
        valence = st.slider("Valence", 0.0, 1.0, 0.5)
        tempo = st.number_input("Tempo (BPM)", 40.0, 250.0, 120.0)
        time_signature = st.selectbox(
            "Time Signature", [3, 4, 5, 6, 7]
        )
        track_genre = st.text_input("Genre", "pop")

    submit = st.form_submit_button("Prediksi Popularitas")

if submit:

    data = pd.DataFrame([{
        "duration_ms": duration_ms,
        "explicit": explicit,
        "danceability": danceability,
        "energy": energy,
        "key": key,
        "loudness": loudness,
        "mode": mode,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "time_signature": time_signature,
        "track_genre": track_genre.lower().strip()
    }])

    prediction = model.predict(data)[0]
    prediction = max(0, min(100, prediction))

    st.success(
        f"Prediksi popularitas lagu: {prediction:.2f} / 100"
    )