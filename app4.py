import streamlit as st
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, savgol_filter
import matplotlib.pyplot as plt
from math import pi

# --- Filtre passe-bande ---
def bandpass_filter(signal, lowcut=0.5, highcut=50, fs=360, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# --- Filtre Savitzky-Golay ---
def smooth_signal(signal, window_length=11, polyorder=3):
    return savgol_filter(signal, window_length, polyorder)

# --- FrFT optimisée ---
def frft(f, a):
    N = len(f)
    shft = np.arange(N)
    shft = np.where(shft > N/2, shft - N, shft)
    
    alpha = a * pi / 2
    if a == 0:
        return f
    if a == 1:
        return np.fft.fft(f)
    if a == 2:
        return np.flipud(f)
    if a == -1:
        return np.fft.ifft(f)

    tana2 = np.tan(alpha/2)
    sina = np.sin(alpha)

    # Chirp premultiplication
    chirp1 = np.exp(-1j * pi * (shft**2) * tana2 / N)
    f = f * chirp1

    # FFT step
    F = np.fft.fft(f * np.exp(-1j * pi * (shft**2) / (N * sina)))
    F = F * np.exp(-1j * pi * (shft**2) * tana2 / N)

    return F

# --- App Streamlit ---
st.title("ECG - Filtrage + Fractional Fourier Transform (FrFT optimisée)")

uploaded_file = st.file_uploader("Chargez un fichier ECG (.mat ou .csv)", type=["mat", "csv"])
fs = st.number_input("Fréquence d'échantillonnage (Hz)", value=360)
fraction_order = st.slider("Ordre de la FrFT (a)", 0.0, 2.0, 1.0, 0.1)

if uploaded_file is not None:
    # Chargement du signal
    if uploaded_file.name.endswith(".mat"):
        mat_data = sio.loadmat(uploaded_file)
        for key in mat_data.keys():
            if not key.startswith("__"):
                signal = np.ravel(mat_data[key])
                break
    elif uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        signal = df.iloc[:, 0].values  # première colonne

    # Signal brut
    st.subheader("Signal brut")
    st.line_chart(signal)

    # Filtrage
    filtered = bandpass_filter(signal, 0.5, 50, fs)
    filtered = smooth_signal(filtered)

    st.subheader("Signal filtré")
    st.line_chart(filtered)

    # FrFT
    frft_result = frft(filtered, fraction_order)

    st.subheader("Magnitude FrFT")
    fig, ax = plt.subplots()
    ax.plot(np.abs(frft_result))
    st.pyplot(fig)
