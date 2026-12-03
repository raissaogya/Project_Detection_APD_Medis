# Modul Visualisasi Heads-Up Display (HUD), Render Kotak HD, & Konversi Web MP4
# Praktikum Pengolahan Citra Digital & YOLOv8

import os                       # Modul operasi sistem/direktori
import cv2                      # OpenCV untuk menggambar kotak, teks, dan overlay transparan
import time                     # Modul pencatatan waktu
import numpy as np              # NumPy untuk array citra
from datetime import datetime   # Untuk membuat stempel waktu nama file tangkapan layar
from pathlib import Path        # Untuk mengelola path file lintas folder secara rapi

# Warna Khas tiap Kelas APD (format BGR)
WARNA_KELAS_APD = {
    'Baju Hazmat': (246, 130, 59),       # Biru elektrik (#3b82f6 BGR)
    'Sarung Tangan': (235, 206, 0),     # Cyan/Toska (#00ceeb BGR)
    'Kacamata Goggle': (30, 144, 255),   # Oranye cerah (#ff901e BGR)
    'Masker': (94, 197, 34),             # Hijau cerah (#22c55e BGR)
    'Penutup Kepala': (200, 50, 220)     # Magenta bedah (#dc32c8 BGR)
}


# Fungsi 1: Menggambar bounding box & label APD langsung pada frame resolusi asli (HD) agar tidak buram
def gambar_bounding_boxes_hd(
    frame_hd: np.ndarray,
    pred_boxes,
    deteksi_topi: list,
    label_kelas_indo: dict,
    ukuran_inferensi: tuple = (640, 640)
) -> np.ndarray:
    # Validasi: jika frame kosong langsung kembalikan
    if frame_hd is None:
        return frame_hd

    # Salin frame asli resolusi tinggi agar frame sumber tidak berubah
    canvas = frame_hd.copy()
    # Ambil dimensi tinggi dan lebar frame HD asli (misal 1080p atau 720p)
    h_hd, w_hd = canvas.shape[:2]
    # Ambil dimensi kanvas tempat inferensi dijalankan (default: 640x640)
    w_inf, h_inf = ukuran_inferensi

    # Hitung rasio skala pembesaran agar koordinat 640x640 tepat jatuh di frame HD asli
    scale_x = w_hd / float(w_inf)
    scale_y = h_hd / float(h_inf)

    # 1. Gambar Bounding Box dari model AI YOLOv8
    if pred_boxes is not None and len(pred_boxes) > 0:
        for box in pred_boxes:
            cls_id = int(box.cls[0].item())                           # Ambil ID kelas (0-3)
            skor = float(box.conf[0].item())                          # Ambil skor keyakinan (0.0-1.0)
            nama_kelas = label_kelas_indo.get(cls_id, f"Kelas_{cls_id}")  # Terjemahkan ke nama Bahasa Indonesia
            warna = WARNA_KELAS_APD.get(nama_kelas, (0, 255, 0))      # Pilih warna khas kelas APD

            # Ambil koordinat asli kotak pada skala 640x640 lalu konversi ke koordinat frame HD
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1 = max(0, min(w_hd - 1, int(xyxy[0] * scale_x)))
            y1 = max(0, min(h_hd - 1, int(xyxy[1] * scale_y)))
            x2 = max(0, min(w_hd - 1, int(xyxy[2] * scale_x)))
            y2 = max(0, min(h_hd - 1, int(xyxy[3] * scale_y)))

            # Gambar kotak bounding box tajam ber-antialiasing (cv2.LINE_AA) pada frame HD
            cv2.rectangle(canvas, (x1, y1), (x2, y2), warna, 2, cv2.LINE_AA)

            # Siapkan teks badge label dan sesuaikan ukuran font dengan lebar layar HD
            label = f"{nama_kelas} {skor:.2f}"
            skala_font = max(0.42, min(0.60, w_hd / 1300.0))
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, skala_font, 1)

            # Hitung posisi Y background label agar tidak kepotong di bagian atas frame
            top_label_y = max(th + 6, y1)
            # Gambar kotak background solid di belakang teks label
            cv2.rectangle(
                canvas,
                (x1, top_label_y - th - 6),
                (x1 + tw + 6, top_label_y + 2),
                warna,
                -1
            )
            # Tulis teks nama APD dan skor di atas background label
            cv2.putText(
                canvas,
                label,
                (x1 + 3, top_label_y - 3),
                cv2.FONT_HERSHEY_DUPLEX,
                skala_font,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    # 2. Gambar Bounding Box Penutup Kepala (hasil algoritma PCD murni)
    if deteksi_topi:
        warna_topi = WARNA_KELAS_APD['Penutup Kepala']  # Warna magenta bedah
        for item in deteksi_topi:
            bx = item['box']
            conf = item['conf']
            # Skalakan koordinat kotak topi dari 640x640 ke resolusi HD asli
            x1 = max(0, min(w_hd - 1, int(bx[0] * scale_x)))
            y1 = max(0, min(h_hd - 1, int(bx[1] * scale_y)))
            x2 = max(0, min(w_hd - 1, int(bx[2] * scale_x)))
            y2 = max(0, min(h_hd - 1, int(bx[3] * scale_y)))

            # Gambar kotak magenta tajam di frame HD
            cv2.rectangle(canvas, (x1, y1), (x2, y2), warna_topi, 2, cv2.LINE_AA)

            # Siapkan teks label dengan penanda (PCD)
            label = f"Penutup Kepala {conf:.2f} (PCD)"
            skala_font = max(0.42, min(0.60, w_hd / 1300.0))
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, skala_font, 1)

            # Gambar kotak background label & teks putih
            top_label_y = max(th + 6, y1)
            cv2.rectangle(
                canvas,
                (x1, top_label_y - th - 6),
                (x1 + tw + 6, top_label_y + 2),
                warna_topi,
                -1
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 3, top_label_y - 3),
                cv2.FONT_HERSHEY_DUPLEX,
                skala_font,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    # Kembalikan frame HD yang sudah ditempeli semua bounding box
    return canvas


# Fungsi 2: Menggambar panel HUD (Heads-Up Display) transparan di atas dan bawah frame video/kamera
def gambar_overlay_hud(
    frame: np.ndarray,
    is_patuh: bool,
    zona_nama: str,
    apd_wajib: list,
    apd_kurang: list,
    rekap_deteksi: dict,
    fps: float = 0.0,
    info_bawah: str = "",
    is_mirror: bool = False
) -> np.ndarray:
    # Validasi: pastikan frame ada
    if frame is None:
        return frame

    # Ambil dimensi frame dan buat salinan untuk digambari HUD
    h, w = frame.shape[:2]
    canvas = frame.copy()

    # ==============================================================
    # 1. HEADER ATAS (Panel Transparan Status Kepatuhan)
    # ==============================================================
    # Tentukan tinggi banner atas proporsional (minimal 75px atau 12% tinggi video)
    header_h = max(75, int(h * 0.12))
    overlay = canvas.copy()
    # Gambar kotak gelap di bagian atas pada layer overlay
    cv2.rectangle(overlay, (0, 0), (w, header_h), (15, 23, 42), -1)  # Biru gelap (#0f172a)
    # Gabungkan overlay (78%) dengan frame asli (22%) agar menghasilkan efek transparan
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    # Garis pemisah bawah header: hijau jika patuh, merah jika tidak patuh
    warna_garis = (34, 197, 94) if is_patuh else (68, 68, 239)
    cv2.line(canvas, (0, header_h - 1), (w, header_h - 1), warna_garis, 2)

    # Tulis judul aplikasi dan nama zona ruangan aktif (huruf kapital)
    skala_teks = max(0.48, min(0.75, w / 1100.0))
    cv2.putText(
        canvas,
        f"SISTEM APD MEDIS - {zona_nama.upper()}",
        (16, int(header_h * 0.36)),
        cv2.FONT_HERSHEY_DUPLEX,
        skala_teks,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    # Tentukan teks dan warna badge status kepatuhan
    if is_patuh:
        teks_status = "[ STATUS: LENGKAP / PATUH ]"
        warna_status_bg = (34, 197, 94)    # Hijau terang
        warna_status_txt = (0, 0, 0)       # Teks hitam agar kontras
    else:
        # Tampilkan maksimal 2 nama APD yang kurang, sisanya diringkas (+N)
        teks_kurang = ", ".join(apd_kurang[:2])
        if len(apd_kurang) > 2:
            teks_kurang += f" (+{len(apd_kurang)-2})"
        teks_status = f"[ TIDAK PATUH - Kurang: {teks_kurang} ]"
        warna_status_bg = (37, 99, 235)    # Merah/Oranye BGR
        warna_status_txt = (255, 255, 255)

    # Hitung ukuran kotak badge status lalu gambar kotak dan teksnya
    (tw, th), baseline = cv2.getTextSize(teks_status, cv2.FONT_HERSHEY_DUPLEX, skala_teks * 0.95, 2)
    pos_y_status = int(header_h * 0.76)
    cv2.rectangle(
        canvas,
        (14, pos_y_status - th - 6),
        (18 + tw + 10, pos_y_status + 6),
        warna_status_bg,
        -1
    )
    cv2.putText(
        canvas,
        teks_status,
        (20, pos_y_status),
        cv2.FONT_HERSHEY_DUPLEX,
        skala_teks * 0.95,
        warna_status_txt,
        2,
        cv2.LINE_AA
    )

    # Tampilkan indikator FPS dan status Cermin ON (jika aktif) di pojok kanan atas
    teks_fps = f"FPS: {fps:.1f}" if fps > 0 else "FPS: --"
    if is_mirror:
        teks_fps += " | Cermin: ON"
    (fps_w, fps_h), _ = cv2.getTextSize(teks_fps, cv2.FONT_HERSHEY_DUPLEX, skala_teks * 0.85, 1)
    cv2.putText(
        canvas,
        teks_fps,
        (w - fps_w - 18, int(header_h * 0.45)),
        cv2.FONT_HERSHEY_DUPLEX,
        skala_teks * 0.85,
        (0, 240, 255),  # Kuning/Emas
        1,
        cv2.LINE_AA
    )

    # ==============================================================
    # 2. FOOTER BAWAH (Checklist APD & Info Tambahan)
    # ==============================================================
    # Buat panel footer gelap semi-transparan di bagian bawah video/kamera
    footer_h = max(36, int(h * 0.065))
    overlay_footer = canvas.copy()
    cv2.rectangle(overlay_footer, (0, h - footer_h), (w, h), (15, 23, 42), -1)
    cv2.addWeighted(overlay_footer, 0.82, canvas, 0.18, 0, canvas)
    cv2.line(canvas, (0, h - footer_h), (w, h - footer_h), (71, 85, 105), 1)

    # Daftar singkatan nama APD untuk ditampilkan berjajar di footer bawah
    daftar_singkat = [
        ('Hazmat', 'Baju Hazmat'),
        ('Sarung Tangan', 'Sarung Tangan'),
        ('Goggles', 'Kacamata Goggle'),
        ('Masker', 'Masker'),
        ('Topi', 'Penutup Kepala')
    ]

    skala_footer = max(0.40, min(0.60, w / 1300.0))
    pos_x = 16
    pos_y_footer = h - int(footer_h * 0.32)

    # Cek status masing-masing dari 5 APD: [V] hijau jika ada, [X] merah jika wajib tapi hilang, [-] abu jika opsional
    for nama_tampil, nama_asli in daftar_singkat:
        terdeteksi = (nama_asli in rekap_deteksi) and (len(rekap_deteksi[nama_asli]) > 0)
        is_wajib = nama_asli in apd_wajib

        if terdeteksi:
            jumlah = len(rekap_deteksi[nama_asli])
            label_item = f"[V] {nama_tampil}({jumlah})"
            warna_item = (34, 197, 94)  # Hijau
        elif is_wajib:
            label_item = f"[X] {nama_tampil}"
            warna_item = (68, 68, 239)  # Merah
        else:
            label_item = f"[-] {nama_tampil}"
            warna_item = (148, 163, 184)  # Abu-abu (Opsional)

        # Tulis item checklist jika ruang lebar masih cukup agar tidak bertabrakan dengan teks kanan
        (item_w, _), _ = cv2.getTextSize(label_item, cv2.FONT_HERSHEY_SIMPLEX, skala_footer, 1)
        if pos_x + item_w + 14 < w - 240:
            cv2.putText(canvas, label_item, (pos_x, pos_y_footer), cv2.FONT_HERSHEY_SIMPLEX, skala_footer, warna_item, 1, cv2.LINE_AA)
            pos_x += item_w + 16

    # Tampilkan informasi tambahan (nomor frame / status monitor) di pojok kanan bawah
    if info_bawah:
        (ib_w, _), _ = cv2.getTextSize(info_bawah, cv2.FONT_HERSHEY_SIMPLEX, skala_footer, 1)
        cv2.putText(canvas, info_bawah, (w - ib_w - 16, pos_y_footer), cv2.FONT_HERSHEY_SIMPLEX, skala_footer, (203, 213, 225), 1, cv2.LINE_AA)

    # Kembalikan frame yang sudah dilengkapi HUD atas dan bawah
    return canvas


# Fungsi 3: Menyimpan tangkapan layar (bukti kepatuhan/pelanggaran) ke folder tangkapan_layar/
def simpan_tangkapan_layar(frame: np.ndarray, zona: str = "umum", status_patuh: bool = False, folder: str = "tangkapan_layar") -> str:
    # Pastikan folder tujuan tangkapan layar tersedia
    os.makedirs(folder, exist_ok=True)
    # Buat stempel waktu saat ini (YYYYMMDD_HHMMSS) dan tag status PATUH/PELANGGARAN
    stempel_waktu = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_status = "PATUH" if status_patuh else "PELANGGARAN"
    # Susun nama file dan path lengkapnya lalu simpan gambar sebagai file .jpg
    nama_file = f"bukti_{zona}_{tag_status}_{stempel_waktu}.jpg"
    path_simpan = Path(folder) / nama_file
    cv2.imwrite(str(path_simpan), frame)
    return str(path_simpan)


# Fungsi 4: Mengonversi video keluaran OpenCV menjadi MP4 H.264 Web-Ready (yuv420p + faststart) via ffmpeg
def konversi_ke_web_mp4(path_input: str, path_output: str = None) -> str:
    import subprocess
    from pathlib import Path

    # Ambil lokasi executable ffmpeg dari paket imageio_ffmpeg (atau ffmpeg global)
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = "ffmpeg"

    path_in = Path(path_input)
    # Jika file input tidak ditemukan, kembalikan path input apa adanya
    if not path_in.exists():
        return str(path_input)

    # Jika path output tidak diisi, beri awalan 'web_' pada nama file hasil
    if path_output is None:
        path_out = path_in.parent / f"web_{path_in.name}"
    else:
        path_out = Path(path_output)

    # Susun perintah CLI ffmpeg:
    # -c:v libx264 (codec H.264), -pix_fmt yuv420p (kompatibel semua browser), -movflags +faststart (putar instan)
    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(path_in),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(path_out)
    ]

    # Jalankan perintah ffmpeg di subprocess dan kembalikan path output web-ready jika berhasil
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and path_out.exists():
            return str(path_out)
        else:
            print(f"[PERINGATAN] Konversi ffmpeg returncode={res.returncode}: {res.stderr.decode('utf-8', errors='ignore')[:200]}")
    except Exception as e:
        print(f"[PERINGATAN] Gagal menjalankan ffmpeg: {e}")

    return str(path_input)
