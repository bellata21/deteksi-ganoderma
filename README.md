# Deteksi Ganoderma

Aplikasi web untuk mendeteksi Ganoderma pada tanaman kelapa sawit menggunakan model YOLOv11. Aplikasi ini dikembangkan dengan Streamlit dan dapat digunakan melalui gambar maupun kamera.

## Fitur

- **Unggah Gambar:** Mendeteksi Ganoderma dari gambar JPG, JPEG, atau PNG.
- **Ambil Foto:** Mengambil gambar langsung melalui kamera.
- **Deteksi Realtime:** Mendeteksi objek melalui kamera secara langsung.
- **Hasil Deteksi:** Menampilkan bounding box, nama objek, confidence score, dan koordinat objek yang terdeteksi.

## Teknologi

- Python
- Streamlit
- YOLOv11
- Ultralytics
- OpenCV
- NumPy
- Pillow
- Streamlit-WebRTC
- aiortc

## Struktur Proyek

```text
deteksi-ganoderma/
├── app.py
├── requirements.txt
├── packages.txt
├── models/
│   └── best.pt
└── README.md
```

## Instalasi

Clone repository:

```bash
git clone https://github.com/USERNAME/deteksi-ganoderma.git
cd deteksi-ganoderma
```

Buat dan aktifkan virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Instal dependency:

```bash
pip install -r requirements.txt
```

Pastikan file model `best.pt` berada di folder `models`.

## Menjalankan Aplikasi

Jalankan perintah berikut:

```bash
streamlit run app.py
```

Buka aplikasi melalui browser pada alamat:

```text
http://localhost:8501
```

## Deployment

Aplikasi di-deploy menggunakan Streamlit Community Cloud. Repository GitHub digunakan sebagai sumber kode, sedangkan `requirements.txt` dan `packages.txt` berisi dependency yang dibutuhkan.

## Catatan

Hasil deteksi dipengaruhi oleh kualitas gambar dan kemampuan model. Aplikasi ini digunakan sebagai alat bantu identifikasi Ganoderma pada tanaman kelapa sawit.
