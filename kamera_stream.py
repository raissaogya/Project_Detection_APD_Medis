# Pengelola Streaming Kamera Real-Time (Webcam HD) untuk Aplikasi Web Flask
# Praktikum Pengolahan Citra Digital & YOLOv8

import os                       # Modul operasi sistem
import cv2                      # OpenCV untuk menangkap frame webcam, membalik gambar, & encode JPEG
import time                     # Modul pengatur jeda & penghitung FPS
import threading                # Modul threading agar pembacaan webcam berjalan di latar belakang
import numpy as np              # NumPy untuk array frame
from pathlib import Path        # Mengelola path file gambar simulasi
from datetime import datetime   # Modul waktu

# Import fungsi PCD & visualisasi HUD dari modul lokal
from praproses import praproses_citra, deteksi_penutup_kepala_pcd
from visualisasi_hud import gambar_overlay_hud, gambar_bounding_boxes_hd, simpan_tangkapan_layar


# Kelas Manager untuk mengontrol streaming webcam HD di background thread secara asinkron
class KameraRealtimeManager:

    def __init__(self, model_yolo, label_kelas_indo, zona_rumah_sakit):
        # Simpan referensi model YOLOv8, kamus nama kelas, dan aturan zona rumah sakit
        self.model = model_yolo
        self.label_kelas = label_kelas_indo
        self.zona_dict = zona_rumah_sakit

        # Variabel pengelola objek kamera, status aktif, thread latar belakang, dan pengunci data (Lock)
        self.cap = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

        # Konfigurasi aktif kamera
        self.kamera_id = 0              # Indeks webcam default (0 = kamera bawaan/utama)
        self.kode_zona = 'operasi'      # Zona SOP default saat mulai
        self.conf_threshold = 0.25      # Ambang batas keyakinan deteksi AI (25%)
        self.skip_frames = 2            # Jalankan inferensi AI tiap 2 frame agar FPS ringan
        self.is_mirror = False          # Default: TIDAK mirror (Normal sesuai permintaan)

        # Variabel penyimpan frame terbaru & status kepatuhan untuk diakses oleh web
        self.current_frame_jpeg = None  # Frame siap stream (format byte JPEG)
        self.current_frame_raw = None   # Frame HD ber-HUD terbaru untuk kebutuhan snapshot bukti
        self.fps = 0.0
        self.is_patuh = False
        self.apd_wajib = []
        self.apd_kurang = []
        self.rekap_deteksi = {k: [] for k in ['Baju Hazmat', 'Sarung Tangan', 'Kacamata Goggle', 'Masker', 'Penutup Kepala']}
        self.total_terdeteksi = 0
        self.pesan_error = ""
        self.is_simulasi = False        # Bernilai True jika komputer tidak punya webcam fisik

    # Memulai streaming kamera dalam background thread
    def mulai(self, kamera_id=0, kode_zona='operasi', conf=0.25):
        with self.lock:
            # Jika kamera sudah menyala, cukup perbarui zona & confidence tanpa restart
            if self.running:
                self.kode_zona = kode_zona if kode_zona in self.zona_dict else 'operasi'
                self.conf_threshold = conf
                return True

            # Simpan pengaturan awal kamera
            self.kamera_id = kamera_id
            self.kode_zona = kode_zona if kode_zona in self.zona_dict else 'operasi'
            self.conf_threshold = conf
            self.pesan_error = ""

            # Buka kamera dengan DirectShow (CAP_DSHOW) agar respon cepat di Windows; fallback ke default jika gagal
            self.cap = cv2.VideoCapture(self.kamera_id, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.kamera_id)

            # Jika webcam tetap tidak ditemukan, aktifkan mode simulasi agar web tetap bisa didemokan
            if not self.cap.isOpened():
                print(f"[INFO KameraManager] Webcam #{self.kamera_id} tidak tersedia. Mengaktifkan mode simulasi.")
                self.is_simulasi = True
            else:
                self.is_simulasi = False
                # KUNCI KEJERNIHAN: Set codec hardware MJPG, minta resolusi Full HD 1920x1080, & buffer minimal
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Nyalakan flag berjalan dan mulai thread latar belakang _loop_kamera (daemon=True)
            self.running = True
            self.thread = threading.Thread(target=self._loop_kamera, daemon=True)
            self.thread.start()
            return True

    # Menghentikan streaming dan melepaskan hardware webcam
    def berhenti(self):
        # Matikan flag loop kamera terlebih dahulu
        with self.lock:
            self.running = False

        # Tunggu thread kamera berhenti maksimal 1.5 detik
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)

        # Lepaskan perangkat keras webcam (release) dan kosongkan frame di memori
        with self.lock:
            if self.cap and self.cap.isOpened():
                self.cap.release()
            self.cap = None
            self.current_frame_jpeg = None
            print("[INFO KameraManager] Kamera berhasil dihentikan.")

    # Mengubah profil zona ruangan aktif secara real-time
    def set_zona(self, kode_zona):
        # Perbarui zona aktif secara thread-safe
        with self.lock:
            if kode_zona in self.zona_dict:
                self.kode_zona = kode_zona

    # Mengubah ambang batas keyakinan (confidence threshold) deteksi
    def set_conf(self, conf):
        # Perbarui threshold confidence secara thread-safe
        with self.lock:
            self.conf_threshold = float(conf)

    # Mengalihkan mode cermin kamera (mirror on/off)
    def toggle_mirror(self):
        # Balik nilai boolean is_mirror (True <-> False) secara thread-safe
        with self.lock:
            self.is_mirror = not self.is_mirror
            print(f"[INFO KameraManager] Mode Cermin diubah: {'AKTIF' if self.is_mirror else 'NONAKTIF'}")
            return self.is_mirror

    # Loop internal yang membaca frame webcam dan menjalankan deteksi secara HD
    def _loop_kamera(self):
        frame_counter = 0     # Penghitung urutan frame untuk pengaturan skip_frames
        t_prev = time.time()  # Pencatat waktu frame sebelumnya untuk hitung FPS
        fps_smooth = 0.0      # Nilai FPS yang dihaluskan agar angkanya tidak melompat-lompat

        # Siapkan gambar pengganti jika sistem berjalan dalam mode simulasi tanpa webcam fisik
        simulasi_img = None
        if self.is_simulasi:
            path_sampel = Path("gambar_sampel/sample1.jpg")
            if path_sampel.exists():
                simulasi_img = cv2.imread(str(path_sampel))
            if simulasi_img is None:
                simulasi_img = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Variabel cache hasil deteksi terakhir (dipakai ulang saat frame di-skip untuk efisiensi CPU)
        last_pred_boxes = []
        last_deteksi_topi = []
        last_rekap = {k: [] for k in ['Baju Hazmat', 'Sarung Tangan', 'Kacamata Goggle', 'Masker', 'Penutup Kepala']}
        last_is_patuh = False
        last_apd_kurang = []

        # Loop utama selama kamera berstatus aktif (running == True)
        while self.running:
            frame_counter += 1
            # Hitung selisih waktu antar-frame untuk mendapatkan FPS real-time yang halus
            t_now = time.time()
            dt = t_now - t_prev
            t_prev = t_now
            fps_instan = 1.0 / dt if dt > 0 else 30.0
            fps_smooth = (0.85 * fps_smooth) + (0.15 * fps_instan) if fps_smooth > 0 else fps_instan

            # Ambil frame: dari animasi gambar simulasi, atau baca langsung dari webcam fisik
            if self.is_simulasi:
                h_s, w_s = simulasi_img.shape[:2]
                dx = int(4 * np.sin(frame_counter / 8.0))
                dy = int(2 * np.cos(frame_counter / 8.0))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                frame = cv2.warpAffine(simulasi_img, M, (w_s, h_s))
                time.sleep(0.04)
            else:
                if self.cap is None or not self.cap.isOpened():
                    break
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.02)
                    continue

            # Baca pengaturan terbaru (mirror, zona aktif, & confidence) dengan thread lock
            with self.lock:
                is_mirror_active = self.is_mirror
                zona_info = self.zona_dict[self.kode_zona]
                conf = self.conf_threshold

            # Terapkan pembalikan horizontal (flip 1) jika mode cermin diaktifkan pengguna
            if is_mirror_active:
                frame = cv2.flip(frame, 1)

            # Tentukan apakah frame ini perlu diproses AI (tiap kelipatan skip_frames atau frame ke-1)
            perlu_inferensi = (frame_counter % self.skip_frames == 0) or (frame_counter == 1)

            if perlu_inferensi:
                # 1. Jalankan pipeline praproses PCD (Resize 640x640 -> CLAHE LAB -> Gaussian Blur 3x3)
                frame_prep = praproses_citra(
                    frame,
                    ukuran_target=(640, 640),
                    clip_limit=2.0,
                    tile_grid_size=(8, 8),
                    ukuran_kernel_blur=(3, 3)
                )

                # 2. Jalankan inferensi model YOLOv8 pada citra hasil praproses
                pred = self.model.predict(source=frame_prep, conf=conf, verbose=False)[0]
                pred.names = self.label_kelas

                # Siapkan penampung hasil deteksi frame ini
                daftar_terdeteksi = []
                rekap_deteksi = {k: [] for k in ['Baju Hazmat', 'Sarung Tangan', 'Kacamata Goggle', 'Masker', 'Penutup Kepala']}
                kotak_masker_640 = []

                # Kumpulkan kelas APD terdeteksi, skor keyakinan, & koordinat kotak masker
                if pred.boxes is not None and len(pred.boxes) > 0:
                    for box in pred.boxes:
                        id_kelas = int(box.cls[0].item())
                        skor = float(box.conf[0].item())
                        nama_kelas = self.label_kelas.get(id_kelas, f"Kelas_{id_kelas}")
                        daftar_terdeteksi.append(nama_kelas)
                        if nama_kelas in rekap_deteksi:
                            rekap_deteksi[nama_kelas].append(round(skor * 100, 1))

                        if nama_kelas == 'Masker':
                            kotak_masker_640.append(box.xyxy[0].cpu().numpy().tolist())

                # 3. Jalankan deteksi Penutup Kepala berbasis PCD murni (HSV + Morfologi di atas masker)
                deteksi_topi = deteksi_penutup_kepala_pcd(frame_prep, kotak_masker_640, ambang_rasio=0.25)
                for item_topi in deteksi_topi:
                    daftar_terdeteksi.append('Penutup Kepala')
                    rekap_deteksi['Penutup Kepala'].append(round(item_topi['conf'] * 100, 1))

                # 4. Evaluasi kepatuhan SOP: cek apakah semua APD wajib zona sudah terdeteksi
                set_terdeteksi = set(daftar_terdeteksi)
                apd_kurang = [item for item in zona_info['wajib'] if item not in set_terdeteksi]
                is_patuh = (len(apd_kurang) == 0)

                # Simpan ke variabel cache untuk dipakai frame berikutnya jika di-skip
                last_pred_boxes = pred.boxes
                last_deteksi_topi = deteksi_topi
                last_rekap = rekap_deteksi
                last_is_patuh = is_patuh
                last_apd_kurang = apd_kurang
            else:
                # Jika frame di-skip, gunakan status kepatuhan dari inferensi terakhir
                is_patuh = last_is_patuh
                rekap_deteksi = last_rekap
                apd_kurang = last_apd_kurang

            # KUNCI KEJERNIHAN: Skalakan & gambar bounding box langsung pada frame HD asli kamera
            frame_hd_boxes = gambar_bounding_boxes_hd(
                frame_hd=frame,
                pred_boxes=last_pred_boxes,
                deteksi_topi=last_deteksi_topi,
                label_kelas_indo=self.label_kelas,
                ukuran_inferensi=(640, 640)
            )

            # 5. Pasang panel HUD transparan (banner status, checklist bawah, FPS, status cermin)
            tag_sim = " (Simulasi)" if self.is_simulasi else ""
            info_bawah = f"{'Cermin ON' if is_mirror_active else 'Normal'} | Live APD Monitor"
            frame_final = gambar_overlay_hud(
                frame=frame_hd_boxes,
                is_patuh=is_patuh,
                zona_nama=zona_info['nama'] + tag_sim,
                apd_wajib=zona_info['wajib'],
                apd_kurang=apd_kurang,
                rekap_deteksi=rekap_deteksi,
                fps=fps_smooth,
                info_bawah=info_bawah,
                is_mirror=is_mirror_active
            )

            # KUNCI KEJERNIHAN: Encode frame akhir ke JPEG kualitas 92% untuk streaming web
            encode_ok, buffer = cv2.imencode('.jpg', frame_final, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if encode_ok:
                # Simpan frame JPEG, frame HD mentah, dan rekap status secara aman dengan thread lock
                with self.lock:
                    self.current_frame_jpeg = buffer.tobytes()
                    self.current_frame_raw = frame_final.copy()
                    self.fps = round(fps_smooth, 1)
                    self.is_patuh = is_patuh
                    self.apd_wajib = zona_info['wajib']
                    self.apd_kurang = apd_kurang
                    self.rekap_deteksi = rekap_deteksi
                    self.total_terdeteksi = sum(len(v) for v in rekap_deteksi.values())

    # Generator frame multipart MJPEG untuk dikirim ke rute Flask /video_feed
    def ambil_frame_generator(self):
        # Selama kamera aktif, kirimkan byte JPEG terbaru terus-menerus dalam format multipart stream
        while self.running:
            with self.lock:
                frame_bytes = self.current_frame_jpeg

            if frame_bytes is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            # Beri jeda singkat ~35ms agar CPU tidak terbebani
            time.sleep(0.035)

    # Mengembalikan status deteksi terkini dalam bentuk dictionary JSON untuk dashboard web
    def ambil_status(self):
        # Kembalikan seluruh informasi live webcam untuk ditampilkan pada dashboard sebelah kanan di web
        with self.lock:
            return {
                'aktif': self.running,
                'is_simulasi': self.is_simulasi,
                'is_mirror': self.is_mirror,
                'zona': self.kode_zona,
                'zona_nama': self.zona_dict.get(self.kode_zona, {}).get('nama', ''),
                'fps': self.fps,
                'is_patuh': self.is_patuh,
                'apd_wajib': self.apd_wajib,
                'apd_kurang': self.apd_kurang,
                'rekap_deteksi': self.rekap_deteksi,
                'total_terdeteksi': self.total_terdeteksi
            }

    # Mengambil dan menyimpan tangkapan layar HD saat ini sebagai foto bukti
    def ambil_snapshot(self):
        # Salin frame HD terbaru beserta statusnya lalu simpan ke folder tangkapan_layar/
        with self.lock:
            if self.current_frame_raw is None:
                return None
            frame_simpan = self.current_frame_raw.copy()
            kode_zona = self.kode_zona
            is_patuh = self.is_patuh

        path_simpan = simpan_tangkapan_layar(frame_simpan, kode_zona, is_patuh)
        return path_simpan
