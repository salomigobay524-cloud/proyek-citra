import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Nama
NAMA = "Salomi Gobay"
NIM = "24111500005"
PRODI = "TEKNIK BIOMEDIS"


def add_noise(img, jenis):
    np.random.seed(42)
    # urutan acak sama seperti di Colab
    noise = np.random.normal(0, 25, img.shape)
    gaussian = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    r = np.random.rand(*img.shape)
    sp = img.copy()
    sp[r < 0.025] = 0
    sp[r > 0.975] = 255
    return sp if jenis == "Salt & Pepper" else gaussian


def compare(original, processed, label):
    kiri, kanan = st.columns(2)
    for kolom, gambar, judul in [(kiri, original, "Original Image"),
                                 (kanan, processed, f"Processed Image ({label})")]:
        kolom.image(gambar, caption=judul)
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(gambar.ravel(), bins=256, range=(0, 255), color="steelblue")
        ax.set_title(f"Histogram {judul.split(' (')[0]}")
        kolom.pyplot(fig)
        plt.close(fig)


st.sidebar.title("Navigasi")
mode = st.sidebar.radio("Pilih mode", ["Perbaikan Kontras", "Reduksi Noise", "About Me"])
st.title("Pengolahan Citra X-Ray")

if mode == "About Me":
    st.subheader("About Me")
    st.write(f"**Nama:** {NAMA}")
    st.write(f"**NIM:** {NIM}")
    st.write(f"**Program Studi:** {PRODI}")
    st.write("Proyek UAS Citra Medis: perbaikan kontras dan reduksi noise pada citra X-Ray.")
    st.stop()

file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Upload gambar untuk memulai.")
    st.stop()

img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
if img is None:
    st.error("Gambar tidak bisa dibaca. Coba file lain.")
    st.stop()

if mode == "Perbaikan Kontras":
    metode = st.sidebar.selectbox("Metode", ["Brightness/Contrast", "Histogram Equalization", "CLAHE"])
    if metode == "Brightness/Contrast":
        alpha = st.sidebar.slider("Alpha (kontras)", 0.5, 3.0, 1.5, 0.1)
        hasil = cv2.convertScaleAbs(img, alpha=alpha, beta=128 - alpha * img.mean())
    elif metode == "Histogram Equalization":
        hasil = cv2.equalizeHist(img)
    else:
        clip = st.sidebar.slider("Clip limit", 1.0, 10.0, 2.0, 0.5)
        tile = st.sidebar.select_slider("Ukuran tile", [4, 8, 16], 8)
        hasil = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)
    compare(img, hasil, metode)

else:
    jenis = st.sidebar.selectbox("Jenis noise", ["Salt & Pepper", "Gaussian"])
    pilihan = st.sidebar.selectbox("Filter", ["Median", "Gaussian", "Bilateral"])
    kernel = st.sidebar.select_slider("Ukuran kernel (Gaussian & Median)", [3, 5, 7, 9], 5)
    sigma = st.sidebar.slider("Sigma (Gaussian)", 0.5, 5.0, 1.5, 0.1)
    sigma_b = st.sidebar.slider("Sigma (Bilateral)", 10, 150, 75, 5)

    noisy = add_noise(img, jenis)
    hasil_filter = {
        "Noisy": noisy,
        "Gaussian": cv2.GaussianBlur(noisy, (kernel, kernel), sigma),
        "Median": cv2.medianBlur(noisy, kernel),
        "Bilateral": cv2.bilateralFilter(noisy, 9, sigma_b, sigma_b),
    }
    compare(img, hasil_filter[pilihan], pilihan)
    st.image(noisy, caption=f"Citra dengan noise {jenis} (sebelum difilter)", width=350)

    st.subheader("Perbandingan PSNR")
    psnr = {nama: cv2.PSNR(img, g) for nama, g in hasil_filter.items()}
    for kolom, (nama, nilai) in zip(st.columns(4), psnr.items()):
        kolom.metric(nama, f"{nilai:.2f} dB")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(psnr), list(psnr.values()), color=["gray", "steelblue", "seagreen", "darkorange"])
    ax.set_ylabel("PSNR (dB)")
    st.pyplot(fig)
    plt.close(fig)
