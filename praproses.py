# Modul Praproses Citra Medis (Pengolahan Citra Digital)
# Sistem Deteksi Kepatuhan Penggunaan APD Medis di Area Steril Rumah Sakit

import cv2          # Library OpenCV untuk seluruh operasi Pengolahan Citra Digital (PCD)
import numpy as np  # Library NumPy untuk perhitungan matriks piksel citra


# Fungsi 1: Mengubah ukuran (resolusi) citra masukan ke ukuran target (640x640)
def ubah_ukuran(citra: np.ndarray, ukuran_target: tuple = (640, 640)) -> np.ndarray:
    # Validasi: pastikan citra masukan tidak kosong agar program tidak crash
    if citra is None:
        raise ValueError("Citra masukan tidak boleh kosong (None)!")
    # Ubah resolusi citra menjadi 640x640 dengan interpolasi linier (standar input YOLOv8)
    return cv2.resize(citra, ukuran_target, interpolation=cv2.INTER_LINEAR)


# Fungsi 2: Menerapkan CLAHE pada kanal L (Lightness) ruang warna LAB agar kontras naik tanpa ubah warna asli
def terapkan_clahe(citra: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    # Validasi: pastikan citra masukan valid (tidak None)
    if citra is None:
        raise ValueError("Citra masukan tidak boleh kosong (None)!")

    # 1. Ubah ruang warna dari BGR ke LAB (L = cahaya, A & B = warna)
    lab = cv2.cvtColor(citra, cv2.COLOR_BGR2LAB)

    # 2. Pisahkan matriks citra menjadi 3 kanal terpisah: L, A, dan B
    kanal_l, kanal_a, kanal_b = cv2.split(lab)

    # 3. Buat filter CLAHE (batas kontras 2.0, grid lokal 8x8) dan terapkan HANYA pada kanal L
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    kanal_l_clahe = clahe.apply(kanal_l)

    # 4. Gabungkan kembali kanal L yang sudah diperbaiki kontrasnya dengan kanal A dan B asli
    lab_gabungan = cv2.merge((kanal_l_clahe, kanal_a, kanal_b))

    # 5. Konversi balik dari ruang warna LAB ke BGR agar bisa diproses/ditampilkan
    citra_hasil = cv2.cvtColor(lab_gabungan, cv2.COLOR_LAB2BGR)
    # Kembalikan citra BGR hasil peningkatan kontras
    return citra_hasil


# Fungsi 3: Menerapkan Gaussian Blur 3x3 untuk mengurangi bintik noise kamera tanpa merusak tepi objek
def terapkan_gaussian_blur(citra: np.ndarray, ukuran_kernel: tuple = (3, 3), sigma_x: float = 0) -> np.ndarray:
    # Validasi: pastikan citra masukan tidak kosong
    if citra is None:
        raise ValueError("Citra masukan tidak boleh kosong (None)!")
    # Terapkan konvolusi Gaussian Blur 3x3 (sigma dihitung otomatis) untuk mengurangi bintik noise sensor
    return cv2.GaussianBlur(citra, ukuran_kernel, sigmaX=sigma_x)


# Fungsi 4: Pipeline utama praproses citra (Resize 640x640 -> CLAHE LAB -> Gaussian Blur 3x3)
def praproses_citra(citra: np.ndarray,
                    ukuran_target: tuple = (640, 640),
                    clip_limit: float = 2.0,
                    tile_grid_size: tuple = (8, 8),
                    ukuran_kernel_blur: tuple = (3, 3)) -> np.ndarray:
    # Tahap 1: Resize citra ke ukuran seragam 640x640 piksel
    citra_resize = ubah_ukuran(citra, ukuran_target=ukuran_target)

    # Tahap 2: Tingkatkan kontras secara adaptif dengan CLAHE pada kanal L (LAB)
    citra_clahe = terapkan_clahe(citra_resize, clip_limit=clip_limit, tile_grid_size=tile_grid_size)

    # Tahap 3: Haluskan noise kamera menggunakan Gaussian Blur ringan 3x3
    citra_siap = terapkan_gaussian_blur(citra_clahe, ukuran_kernel=ukuran_kernel_blur)

    # Kembalikan citra bersih yang sudah siap masuk ke model deteksi YOLOv8
    return citra_siap


# Fungsi 5: Deteksi Penutup Kepala medis berbasis PCD murni (ROI kepala di atas masker -> HSV -> Morfologi)
def deteksi_penutup_kepala_pcd(citra_bgr: np.ndarray, daftar_masker_boxes: list, ambang_rasio: float = 0.25) -> list:
    # Jika citra kosong atau tidak ada masker terdeteksi, kembalikan list kosong
    if citra_bgr is None or len(daftar_masker_boxes) == 0:
        return []

    # Ambil dimensi tinggi dan lebar citra untuk batas koordinat agar tidak keluar frame
    tinggi_citra, lebar_citra = citra_bgr.shape[:2]
    # Siapkan list kosong untuk menampung hasil deteksi penutup kepala
    hasil_deteksi = []

    # Lakukan pengecekan area kepala di atas setiap kotak masker yang terdeteksi
    for mb in daftar_masker_boxes:
        # Ambil koordinat sudut kotak masker (kiri-atas dan kanan-bawah) lalu hitung lebar & tingginya
        mx1, my1, mx2, my2 = int(mb[0]), int(mb[1]), int(mb[2]), int(mb[3])
        mw = mx2 - mx1  # Lebar kotak masker
        mh = my2 - my1  # Tinggi kotak masker

        # Estimasi ROI Kepala: perluas ke kiri/kanan 45% lebar masker, dan ke atas hingga 2.4x tinggi masker
        hx1 = max(0, mx1 - int(mw * 0.45))
        hx2 = min(lebar_citra, mx2 + int(mw * 0.45))
        hy1 = max(0, my1 - int(mh * 2.4))
        hy2 = min(tinggi_citra, my1 - int(mh * 0.05))

        # Potong (crop) bagian citra area kubah kepala sesuai koordinat ROI
        roi_kepala = citra_bgr[hy1:hy2, hx1:hx2]
        # Lewati jika area potongan kepala terlalu kecil (< 10 piksel) atau kosong
        if roi_kepala.size == 0 or (hy2 - hy1) < 10 or (hx2 - hx1) < 10:
            continue

        # Konversi potongan area kepala dari BGR ke ruang warna HSV (Hue, Saturation, Value) untuk segmentasi warna
        hsv = cv2.cvtColor(roi_kepala, cv2.COLOR_BGR2HSV)

        # 1. Mask warna penutup kepala medis hijau/toska (Hue 35-85)
        mask_hijau = cv2.inRange(hsv, np.array([35, 25, 25]), np.array([85, 255, 255]))
        # 2. Mask warna penutup kepala medis biru/cyan (Hue 86-135)
        mask_biru = cv2.inRange(hsv, np.array([86, 25, 25]), np.array([135, 255, 255]))
        # 3. Mask warna jaring putih / bouffant cap (Value terang >= 135, Saturasi rendah <= 60)
        mask_putih = cv2.inRange(hsv, np.array([0, 0, 135]), np.array([180, 60, 255]))

        # Gabungkan ketiga mask warna menjadi satu mask biner kain penutup kepala
        mask_kain = cv2.bitwise_or(mask_hijau, cv2.bitwise_or(mask_biru, mask_putih))

        # Operasi Morfologi PCD dengan kernel persegi 5x5:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        # Opening (erosi lalu dilasi) untuk menghapus bintik noise warna kecil di luar kain
        mask_bersih = cv2.morphologyEx(mask_kain, cv2.MORPH_OPEN, kernel)
        # Closing (dilasi lalu erosi) untuk menutup celah/lubang kecil pada serat kain topi
        mask_bersih = cv2.morphologyEx(mask_bersih, cv2.MORPH_CLOSE, kernel)

        # Hitung rasio jumlah piksel putih (kain terdeteksi) dibagi total luas piksel ROI kepala
        rasio_cakupan = float(np.count_nonzero(mask_bersih) / mask_bersih.size)

        # Jika cakupan kain >= 25% (ambang_rasio), validasi sebagai Penutup Kepala terpasang
        if rasio_cakupan >= ambang_rasio:
            # Konversi rasio cakupan menjadi skor keyakinan (maksimal 0.95)
            skor_conf = round(min(0.95, 0.55 + (rasio_cakupan * 0.40)), 2)
            # Simpan koordinat kotak, skor, dan label ke daftar hasil
            hasil_deteksi.append({
                'box': [hx1, hy1, hx2, hy2],
                'conf': skor_conf,
                'label': 'Penutup Kepala'
            })

    # Kembalikan daftar seluruh penutup kepala yang terdeteksi via PCD
    return hasil_deteksi


# Fungsi 6: Menggambar kotak pembatas (bounding box) dan label untuk Penutup Kepala hasil PCD
def gambar_box_penutup_kepala(citra_bgr: np.ndarray, daftar_penutup: list) -> np.ndarray:
    # Salin citra agar tidak menimpa data gambar asli secara langsung
    citra_out = citra_bgr.copy()
    warna_box = (200, 50, 180)  # Warna Magenta / Ungu cerah dalam format BGR
    warna_teks = (255, 255, 255)  # Warna teks putih

    # Gambar kotak dan label untuk setiap penutup kepala yang ditemukan
    for item in daftar_penutup:
        x1, y1, x2, y2 = item['box']          # Koordinat kotak ROI kepala
        conf = item['conf']                   # Skor keyakinan deteksi PCD
        label = f"Penutup Kepala {conf:.2f}"  # Teks yang ditampilkan di atas kotak

        # Gambar garis kotak pembatas dengan ketebalan 2 piksel
        cv2.rectangle(citra_out, (x1, y1), (x2, y2), warna_box, 2)

        # Hitung ukuran teks label agar kotak background label pas ukurannya
        (w_text, h_text), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        # Pastikan posisi Y label tidak terpotong di tepi atas gambar
        y_label = max(y1, h_text + 4)
        # Gambar kotak solid di belakang teks label
        cv2.rectangle(citra_out, (x1, y_label - h_text - 4), (x1 + w_text + 6, y_label + baseline), warna_box, -1)
        # Tulis teks label dengan anti-aliasing (cv2.LINE_AA) agar halus
        cv2.putText(citra_out, label, (x1 + 3, y_label - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, warna_teks, 1, cv2.LINE_AA)

    # Kembalikan citra yang sudah digambar kotak penutup kepala
    return citra_out


# Alias fungsi untuk kemudahan kompatibilitas
preprocess_image = praproses_citra


if __name__ == "__main__":
    print("[INFO] Menjalankan uji modul praproses.py...")
    gambar_dummy = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    hasil = praproses_citra(gambar_dummy)
    print(f"[OK] Ukuran citra awal   : {gambar_dummy.shape}")
    print(f"[OK] Ukuran citra akhir  : {hasil.shape}")
    print("[SUKSES] Modul praproses.py berjalan dengan baik!")

