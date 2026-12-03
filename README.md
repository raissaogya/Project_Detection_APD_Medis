# 🏥 Sistem Deteksi Kepatuhan APD Medis Berbasis PCD & YOLOv8

Proyek Praktikum **Pengolahan Citra Digital (PCD)**  
Sistem cerdas pemantauan kepatuhan penggunaan Alat Pelindung Diri (APD) medis di area steril rumah sakit dengan pendekatan **Hybrid AI (Deep Learning YOLOv8 + Pengolahan Citra Digital Murni)**.

---

## 📋 5 Kelas APD yang Didukung

Sistem mengenali 5 jenis APD medis menggunakan pendekatan hybrid:

| No | Nama APD Medis | Metode Deteksi | Deskripsi & Warna Tampilan |
| :-: | :--- | :---: | :--- |
| 1 | **Baju Hazmat / Gaun Bedah** | YOLOv8 (`cls 0`) | Kotak Biru Elektrik (`#3b82f6`) |
| 2 | **Sarung Tangan Medis** | YOLOv8 (`cls 1`) | Kotak Cyan / Toska (`#00ceeb`) |
| 3 | **Kacamata Goggle** | YOLOv8 (`cls 2`) | Kotak Oranye Cerah (`#ff901e`) |
| 4 | **Masker Medis / N95** | YOLOv8 (`cls 3`) | Kotak Hijau Cerah (`#22c55e`) |
| 5 | **Penutup Kepala (*Cap*)** | **PCD Murni** (HSV + Spasial) | Kotak Magenta Bedah (`#dc32c8`) |

---

## 🚀 Cara Menjalankan Sistem

Aplikasi ini hadir dengan antarmuka web modern yang mencakup 3 mode pengujian sekaligus (Foto, Video, dan Webcam Real-Time):

- **📸 Tab 1: Deteksi Foto / Gambar** (Visualisasi 3 panel: Citra Asli vs Praproses PCD vs Deteksi YOLOv8).
- **🎥 Tab 2: Deteksi File Video (.mp4)** (Unggah video rekaman, tracking progres frame demi frame, pemutar video web otomatis dengan autoplay, dan tombol unduh hasil).
- **📹 Tab 3: Kamera Real-Time (Webcam)** (Streaming Full HD jernih dengan Heads-Up Display (HUD), checklist kepatuhan real-time, tombol pembalik cermin (*mirror*), dan pengambilan foto bukti berstempel waktu).

### Menjalankan Aplikasi:
Klik ganda file `jalankan_web.bat` atau jalankan via terminal:
```bash
python app.py
```
*(Browser akan otomatis terbuka ke `http://127.0.0.1:5000`)*

---

## 🔬 Konsep Pengolahan Citra Digital (PCD) yang Diterapkan

Proyek ini tidak hanya mengandalkan model Deep Learning, melainkan menerapkan teori PCD klasik secara mendalam:

1. **Penyeragaman Spasial (*Spatial Resizing*):**
   Citra dinormalisasi ke dimensi $640 \times 640$ piksel menggunakan interpolasi linier (`cv2.INTER_LINEAR`) agar sesuai dengan tensor masukan model deteksi.
2. **CLAHE pada Kanal L (Ruang Warna LAB):**
   *Contrast Limited Adaptive Histogram Equalization* diterapkan khusus pada kanal *Lightness* (L) di ruang warna CIE LAB untuk memperjelas kontur baju hazmat putih dan kacamata goggle transparan di bawah pencahayaan ruangan medis yang kontras tanpa menimbulkan pergeseran warna (*color distortion*).
3. **Filter Konvolusi Spasial (Gaussian Blur $3 \times 3$):**
   Mereduksi derau (*sensor noise*) kamera ruang operasi dengan kernel Gaussian bobot spasial tanpa merusak ketajaman garis tepi kontur APD.
4. **Segmentasi Warna HSV & Morfologi Citra (Deteksi Penutup Kepala):**
   Penutup kepala bedah (*surgical cap*) dideteksi secara mandiri menggunakan transformasi ke ruang warna HSV (spektrum warna hijau toska, biru bedah, dan jaring putih bouffant cap) pada ROI (*Region of Interest*) kubah kepala di atas posisi masker yang terdeteksi, dilanjutkan dengan operasi morfologi *Opening* (eliminasi noise) dan *Closing* (penyatuan segmen kain).
5. **Pemetaan Koordinat Resolusi Asli (*Native HD Coordinate Mapping*):**
   Inferensi model AI dilakukan pada kanvas $640 \times 640$, namun koordinat *bounding box* diskalakan kembali ke resolusi asli sensor kamera (Full HD 1080p / 720p) dengan garis *anti-aliasing* (`cv2.LINE_AA`) sehingga tampilan video dan kamera real-time tetap jernih dan tajam tanpa distorsi buram akibat *upscaling*.
6. **Transcoding H.264 Web-Ready:**
   Otomatisasi pengonversian video hasil inferensi ke format standar web H.264 (`yuv420p` + `+faststart`) menggunakan `ffmpeg` agar video dapat diputar instan pada pemutar HTML5 peramban web modern tanpa perlu unduhan manual.

---

## 🏥 Standar SOP Multi-Zona Rumah Sakit

| Zona Ruangan | Tingkat Risiko | APD Wajib | Keterangan Klinis |
| :--- | :---: | :--- | :--- |
| **💉 Ruang Operasi** | Level 2 | Gaun Bedah, Sarung Tangan, Masker, Penutup Kepala | Goggles opsional agar tidak mengembun saat operasi presisi tinggi. |
| **☣️ Ruang Isolasi** | Level 3 | Baju Hazmat, Sarung Tangan, Kacamata Goggle, Masker, Penutup Kepala | Wajib proteksi total 5 APD terhadap penularan patogen aerosol/kontak. |
| **🩺 Ruang Tindakan** | Level 1 | Masker Medis, Sarung Tangan | Pemeriksaan fisik standar rawat jalan atau poliklinik. |

---

## 📁 Struktur Direktori Proyek

```text
Deteksi_APD_Medis/
│── app.py                    # Server Utama Aplikasi Web Flask (Routing, Model YOLO, Analisis Kepatuhan)
│── praproses.py              # Pipeline PCD (CLAHE LAB, Gaussian Blur) & Deteksi Penutup Kepala HSV
│── visualisasi_hud.py        # Modul Render Bounding Box HD, Heads-Up Display (HUD), & Konversi Web MP4
│── kamera_stream.py          # Modul Pengelola Thread Webcam HD, Orientasi Cermin (Mirror), & MJPEG Stream
│── best.pt                   # Bobot Terlatih Model YOLOv8
│── jalankan_web.bat          # Pintasan Cepat Menjalankan Web Portal (Double Click)
│── templates/
│   └── index.html            # Antarmuka Web Dashboard Modern (Tab Foto, Video, Webcam)
│── gambar_sampel/            # Koleksi Foto Sampel Uji
│── video_sampel/             # Koleksi Video Sampel Uji (.mp4)
│── hasil_video/              # Folder Penyimpanan Hasil Render Video Web-Ready
└── tangkapan_layar/          # Folder Penyimpanan Bukti Foto Pelanggaran / Kepatuhan
```

