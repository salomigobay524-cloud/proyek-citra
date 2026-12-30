import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


def brightness_contrast(img, alpha):
    beta = 128 - alpha * img.mean()
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def clahe(img, clip, tile):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def add_gaussian_noise(img, sigma=25):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, prob=0.05):
    out = img.copy()
    r = np.random.rand(*img.shape)
    out[r < prob / 2] = 0
    out[r > 1 - prob / 2] = 255
    return out


def histogram(img, title):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(img.ravel(), bins=256, range=(0, 255), color="steelblue")
    ax.set_title(title)
    st.pyplot(fig)
    plt.close(fig)


st.title("Pengolahan Citra X-Ray")
file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Upload gambar untuk memulai.")
    st.stop()

data = np.frombuffer(file.getvalue(), np.uint8)
img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
if img is None:
    st.error("Gambar tidak bisa dibaca. Coba file lain.")
    st.stop()

tab1, tab2 = st.tabs(["Perbaikan kontras", "Reduksi noise"])

with tab1:
    metode = st.selectbox("Metode", ["Brightness/Contrast", "Histogram Equalization", "CLAHE"])
    if metode == "Brightness/Contrast":
        hasil = brightness_contrast(img, st.slider("Alpha", 0.5, 3.0, 1.5, 0.1))
    elif metode == "Histogram Equalization":
        hasil = cv2.equalizeHist(img)
    else:
        clip = st.slider("Clip limit", 1.0, 10.0, 2.0, 0.5)
        tile = st.select_slider("Tile", [4, 8, 16], 8)
        hasil = clahe(img, clip, tile)

    kiri, kanan = st.columns(2)
    with kiri:
        st.image(img, caption="Original")
        histogram(img, "Histogram Original")
    with kanan:
        st.image(hasil, caption=metode)
        histogram(hasil, "Histogram Processed")

with tab2:
    jenis = st.radio("Jenis noise", ["Salt & Pepper", "Gaussian"], horizontal=True)
    np.random.seed(42)
    noisy_g = add_gaussian_noise(img)
    noisy_sp = add_salt_pepper(img)
    noisy = noisy_sp if jenis == "Salt & Pepper" else noisy_g

    hasil_filter = {
        "Noisy": noisy,
        "Gaussian": cv2.GaussianBlur(noisy, (5, 5), 1.5),
        "Median": cv2.medianBlur(noisy, 5),
        "Bilateral": cv2.bilateralFilter(noisy, 9, 75, 75),
    }
    for kolom, (nama, gambar) in zip(st.columns(4), hasil_filter.items()):
        kolom.image(gambar, caption=nama)

    psnr = {nama: cv2.PSNR(img, gambar) for nama, gambar in hasil_filter.items()}
    for kolom, (nama, nilai) in zip(st.columns(4), psnr.items()):
        kolom.metric(f"PSNR {nama}", f"{nilai:.2f} dB")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(psnr), list(psnr.values()), color=["gray", "steelblue", "seagreen", "darkorange"])
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Perbandingan PSNR (semakin tinggi semakin baik)")
    st.pyplot(fig)
    plt.close(fig)