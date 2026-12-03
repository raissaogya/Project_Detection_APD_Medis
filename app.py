# Aplikasi Web Sistem Deteksi Kepatuhan Penggunaan APD Medis (Flask + PCD + YOLOv8)
# Mendukung 3 mode pengujian: Foto (3-Panel), Video (Web MP4), & Kamera Real-Time (Webcam HD)

# Import library standar Python, OpenCV, NumPy, Flask, dan YOLOv8
import os
import io
import cv2
import uuid
import base64
import time
import webbrowser
import threading
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory, Response
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# Import modul lokal: PCD (praproses.py), HUD & Web MP4 (visualisasi_hud.py), & Webcam (kamera_stream.py)
from praproses import praproses_citra, deteksi_penutup_kepala_pcd, gambar_box_penutup_kepala
from visualisasi_hud import gambar_overlay_hud, gambar_bounding_boxes_hd, simpan_tangkapan_layar, konversi_ke_web_mp4
from kamera_stream import KameraRealtimeManager


# Pastikan seluruh direktori input/output yang diperlukan sudah tersedia
for d in ['gambar_sampel', 'video_sampel', 'hasil_video', 'tangkapan_layar']:
    Path(d).mkdir(exist_ok=True)

# Inisialisasi aplikasi server Flask & batasi ukuran upload maksimal 100 MB
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # Maksimum 100MB upload (video/gambar)

# 1. Pemetaan Nama Kelas Model ke Bahasa Indonesia
LABEL_KELAS_INDO = {
    0: 'Baju Hazmat',        # Coverall / Gaun Bedah
    1: 'Sarung Tangan',      # Gloves
    2: 'Kacamata Goggle',    # Goggles
    3: 'Masker'              # Mask
}

SEMUA_KELAS_APD = ['Baju Hazmat', 'Sarung Tangan', 'Kacamata Goggle', 'Masker', 'Penutup Kepala']

# 2. Definisi SOP APD berdasarkan Zona / Ruangan Rumah Sakit
ZONA_RUMAH_SAKIT = {
    'operasi': {
        'nama': 'Ruang Operasi / Kamar Bedah (Level 2)',
        'wajib': ['Baju Hazmat', 'Sarung Tangan', 'Masker', 'Penutup Kepala'],
        'keterangan': 'Wajib Gaun Bedah/Hazmat, Sarung Tangan Steril, Masker, & Penutup Kepala. Kacamata goggle opsional agar tidak mengembun.',
        'badge': 'Surgical / Bedah'
    },
    'isolasi': {
        'nama': 'Ruang Isolasi Infeksius (Level 3)',
        'wajib': ['Baju Hazmat', 'Sarung Tangan', 'Kacamata Goggle', 'Masker', 'Penutup Kepala'],
        'keterangan': 'Wajib 5 APD Lengkap: Baju Hazmat, Sarung Tangan, Kacamata Goggle, Masker N95, & Penutup Kepala untuk proteksi total.',
        'badge': 'High Risk / Infeksius'
    },
    'tindakan': {
        'nama': 'Ruang Periksa / Tindakan Medis (Level 1)',
        'wajib': ['Masker', 'Sarung Tangan'],
        'keterangan': 'Wajib Masker dan Sarung Tangan Medis untuk pemeriksaan rutin atau rawat jalan.',
        'badge': 'Standar / Rawat Jalan'
    }
}

# 3. Muat Model YOLOv8 sekali saja ke memori saat server pertama kali dinyalakan
MODEL_PATH = "best.pt"
print(f"[INFO] Memuat model YOLOv8 dari '{MODEL_PATH}'...")
model = YOLO(MODEL_PATH)
model.model.names = LABEL_KELAS_INDO
print("[OK] Model YOLOv8 siap digunakan.")

# 4. Inisialisasi Pengelola Kamera Real-Time (singleton manager)
kamera_manager = KameraRealtimeManager(model, LABEL_KELAS_INDO, ZONA_RUMAH_SAKIT)

# 5. Dictionary penyimpan status & progres task pemrosesan video latar belakang
video_tasks = {}


# Mengonversi array gambar OpenCV (BGR) menjadi string data URL Base64 JPEG
def encode_image_base64(image_bgr: np.ndarray, quality: int = 90) -> str:
    # Kompres array gambar BGR menjadi byte JPEG di memori dengan kualitas 90%
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, buffer = cv2.imencode('.jpg', image_bgr, encode_params)
    if not success:
        return ""
    # Encode byte JPEG menjadi teks Base64 agar bisa langsung ditampilkan tag <img> di browser
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64_str}"


# ==============================================================
# RUTE HALAMAN & STATIK
# ==============================================================

# Halaman utama aplikasi web
@app.route('/')
def index():
    # Render halaman templates/index.html sambil mengirim daftar aturan zona
    return render_template('index.html', zona_list=ZONA_RUMAH_SAKIT)


# Rute statik agar browser dapat mengakses file di folder sampel, hasil video, dan tangkapan layar
@app.route('/gambar_sampel/<path:filename>')
def serve_gambar_sampel(filename):
    return send_from_directory('gambar_sampel', filename)


@app.route('/video_sampel/<path:filename>')
def serve_video_sampel(filename):
    return send_from_directory('video_sampel', filename)


@app.route('/hasil_video/<path:filename>')
def serve_hasil_video(filename):
    return send_from_directory('hasil_video', filename)


@app.route('/tangkapan_layar/<path:filename>')
def serve_tangkapan_layar(filename):
    return send_from_directory('tangkapan_layar', filename)


# ==============================================================
# API 1: DETEKSI GAMBAR (FOTO)
# ==============================================================

# API untuk memproses upload foto dan menjalankan deteksi APD + 3-panel visualisasi
@app.route('/api/deteksi', methods=['POST'])
def api_deteksi_gambar():
    # Catat waktu mulai untuk menghitung total durasi pemrosesan
    waktu_mulai = time.time()

    # Ambil parameter zona ruangan (default: 'operasi') dan ambil aturan SOP-nya
    kode_zona = request.form.get('zona', 'operasi')
    if kode_zona not in ZONA_RUMAH_SAKIT:
        kode_zona = 'operasi'
    aturan_zona = ZONA_RUMAH_SAKIT[kode_zona]

    # Ambil parameter ambang batas keyakinan / confidence (default: 0.25)
    try:
        conf_threshold = float(request.form.get('conf', 0.25))
    except ValueError:
        conf_threshold = 0.25

    citra_bgr = None
    nama_sumber = ""

    # Baca gambar dari file yang diupload pengguna (atau dari folder gambar_sampel jika dipilih)
    if 'file' in request.files and request.files['file'].filename != '':
        file_upload = request.files['file']
        nama_sumber = secure_filename(file_upload.filename)
        file_bytes = np.frombuffer(file_upload.read(), np.uint8)
        citra_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif 'nama_sampel' in request.form and request.form['nama_sampel'] != '':
        nama_sampel = request.form['nama_sampel']
        path_sampel = Path("gambar_sampel") / nama_sampel
        if path_sampel.exists():
            nama_sumber = nama_sampel
            citra_bgr = cv2.imread(str(path_sampel))

    # Kembalikan error HTTP 400 jika gambar gagal dibaca
    if citra_bgr is None:
        return jsonify({
            'status': 'error',
            'pesan': 'Gagal membaca gambar. Silakan upload file gambar yang valid (.jpg, .png, .jpeg).'
        }), 400

    # Catat resolusi asli gambar sebelum di-resize
    tinggi_asli, lebar_asli = citra_bgr.shape[:2]

    # Tahap 1: Jalankan Pipeline Praproses PCD (Resize 640x640 -> CLAHE LAB -> Gaussian Blur 3x3)
    waktu_pcd_start = time.time()
    citra_praproses_bgr = praproses_citra(
        citra_bgr,
        ukuran_target=(640, 640),
        clip_limit=2.0,
        tile_grid_size=(8, 8),
        ukuran_kernel_blur=(3, 3)
    )
    waktu_pcd = (time.time() - waktu_pcd_start) * 1000  # Hitung durasi PCD (milidetik)

    # Tahap 2: Jalankan Inferensi YOLOv8 pada citra hasil praproses
    waktu_yolo_start = time.time()
    hasil_prediksi = model.predict(source=citra_praproses_bgr, conf=conf_threshold, verbose=False)
    hasil = hasil_prediksi[0]
    hasil.names = LABEL_KELAS_INDO
    waktu_yolo = (time.time() - waktu_yolo_start) * 1000  # Hitung durasi AI YOLO (milidetik)

    # Siapkan list dan dictionary untuk merekap seluruh APD yang terdeteksi
    daftar_terdeteksi = []
    rekap_deteksi = {k: [] for k in SEMUA_KELAS_APD}
    kotak_masker = []

    # Loop setiap bounding box hasil YOLOv8, simpan skor (%) & koordinat masker
    if hasil.boxes is not None and len(hasil.boxes) > 0:
        for box in hasil.boxes:
            id_kelas = int(box.cls[0].item())
            skor = float(box.conf[0].item())
            nama_kelas = LABEL_KELAS_INDO.get(id_kelas, f"Kelas_{id_kelas}")
            daftar_terdeteksi.append(nama_kelas)
            if nama_kelas in rekap_deteksi:
                rekap_deteksi[nama_kelas].append(round(skor * 100, 1))

            if nama_kelas == 'Masker':
                kotak_masker.append(box.xyxy[0].cpu().numpy().tolist())

    # Tahap 3: Jalankan Deteksi Penutup Kepala berbasis PCD Murni (HSV + Morfologi di atas masker)
    deteksi_topi = deteksi_penutup_kepala_pcd(citra_praproses_bgr, kotak_masker, ambang_rasio=0.25)
    for item_topi in deteksi_topi:
        daftar_terdeteksi.append('Penutup Kepala')
        rekap_deteksi['Penutup Kepala'].append(round(item_topi['conf'] * 100, 1))

    # Tahap 4: Evaluasi Kepatuhan SOP Zona (bandingkan APD terdeteksi vs daftar APD wajib)
    apd_wajib = aturan_zona['wajib']
    set_terdeteksi = set(daftar_terdeteksi)
    apd_kurang = [item for item in apd_wajib if item not in set_terdeteksi]
    is_patuh = len(apd_kurang) == 0

    # Tahap 5: Gambar kotak deteksi YOLOv8 dan tambahkan kotak Penutup Kepala (magenta)
    citra_deteksi_bgr = hasil.plot()
    if deteksi_topi:
        citra_deteksi_bgr = gambar_box_penutup_kepala(citra_deteksi_bgr, deteksi_topi)

    # Tahap 6: Konversi ke-3 gambar (Asli, Praproses, Deteksi) menjadi Base64 untuk 3-panel tampilan web
    img_asli_b64 = encode_image_base64(citra_bgr)
    img_praproses_b64 = encode_image_base64(citra_praproses_bgr)
    img_deteksi_b64 = encode_image_base64(citra_deteksi_bgr)
    waktu_total = (time.time() - waktu_mulai) * 1000

    # Kirim seluruh hasil analisis & 3 gambar Base64 dalam format JSON ke frontend
    return jsonify({
        'status': 'success',
        'nama_file': nama_sumber,
        'resolusi_asli': f"{lebar_asli} x {tinggi_asli}",
        'is_patuh': is_patuh,
        'zona_nama': aturan_zona['nama'],
        'zona_keterangan': aturan_zona['keterangan'],
        'total_terdeteksi': len(daftar_terdeteksi),
        'apd_wajib': apd_wajib,
        'apd_kurang': apd_kurang,
        'rekap_deteksi': rekap_deteksi,
        'img_asli': img_asli_b64,
        'img_praproses': img_praproses_b64,
        'img_deteksi': img_deteksi_b64,
        'waktu_pcd_ms': round(waktu_pcd, 1),
        'waktu_yolo_ms': round(waktu_yolo, 1),
        'waktu_total_ms': round(waktu_total, 1)
    })


# ==============================================================
# API 2: DETEKSI FILE VIDEO (BACKGROUND PROCESSING)
# ==============================================================

# Fungsi pekerja yang memproses video frame demi frame di background thread
def worker_proses_video(task_id, path_input, path_output, kode_zona, conf, skip_frames):
    global video_tasks
    aturan_zona = ZONA_RUMAH_SAKIT.get(kode_zona, ZONA_RUMAH_SAKIT['operasi'])

    # Buka file video masukan dengan OpenCV
    cap = cv2.VideoCapture(str(path_input))
    if not cap.isOpened():
        video_tasks[task_id]['status'] = 'gagal'
        video_tasks[task_id]['pesan'] = 'Gagal membuka video masukan.'
        return

    # Baca properti video asli: FPS, total frame, lebar, dan tinggi
    fps_asli = cap.get(cv2.CAP_PROP_FPS)
    if fps_asli <= 0 or np.isnan(fps_asli):
        fps_asli = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lebar_asli = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    tinggi_asli = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Siapkan VideoWriter untuk menulis video hasil beresolusi asli (mp4v, fallback ke XVID .avi)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path_output), fourcc, fps_asli, (lebar_asli, tinggi_asli))
    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        path_output = str(Path(path_output).with_suffix('.avi'))
        out = cv2.VideoWriter(path_output, fourcc, fps_asli, (lebar_asli, tinggi_asli))

    # Variabel penghitung statistik kepatuhan & cache antar-frame
    frame_ke = 0
    jumlah_patuh = 0
    rekap_pelanggaran = {k: 0 for k in aturan_zona['wajib']}  # Hitung berapa frame tiap APD wajib tidak tampak
    waktu_mulai = time.time()

    last_rekap = {k: [] for k in SEMUA_KELAS_APD}
    last_is_patuh = False
    last_apd_kurang = aturan_zona['wajib'].copy()

    try:
        # Loop membaca seluruh frame video dari awal sampai habis
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_ke += 1

            # Jalankan inferensi hanya pada frame ke-1 atau kelipatan skip_frames agar proses cepat
            perlu_inferensi = (frame_ke % skip_frames == 0) or (frame_ke == 1)

            if perlu_inferensi:
                # 1. Praproses PCD (Resize 640x640 -> CLAHE LAB -> Gaussian Blur)
                frame_prep = praproses_citra(frame, ukuran_target=(640, 640))
                # 2. Prediksi YOLOv8
                pred = model.predict(source=frame_prep, conf=conf, verbose=False)[0]
                pred.names = LABEL_KELAS_INDO

                daftar_terdeteksi = []
                rekap_deteksi = {k: [] for k in SEMUA_KELAS_APD}
                kotak_masker_640 = []

                if pred.boxes is not None and len(pred.boxes) > 0:
                    for box in pred.boxes:
                        id_kelas = int(box.cls[0].item())
                        skor = float(box.conf[0].item())
                        nama_kelas = LABEL_KELAS_INDO.get(id_kelas, f"Kelas_{id_kelas}")
                        daftar_terdeteksi.append(nama_kelas)
                        if nama_kelas in rekap_deteksi:
                            rekap_deteksi[nama_kelas].append(round(skor * 100, 1))
                        if nama_kelas == 'Masker':
                            kotak_masker_640.append(box.xyxy[0].cpu().numpy().tolist())

                # 3. Deteksi Penutup Kepala PCD (HSV + Morfologi)
                deteksi_topi = deteksi_penutup_kepala_pcd(frame_prep, kotak_masker_640, ambang_rasio=0.25)
                for item_topi in deteksi_topi:
                    daftar_terdeteksi.append('Penutup Kepala')
                    rekap_deteksi['Penutup Kepala'].append(round(item_topi['conf'] * 100, 1))

                # 4. Evaluasi kepatuhan APD wajib untuk frame ini
                set_terdeteksi = set(daftar_terdeteksi)
                apd_kurang = [item for item in aturan_zona['wajib'] if item not in set_terdeteksi]
                is_patuh = (len(apd_kurang) == 0)

                # 5. Gambar bounding box tajam langsung pada frame video resolusi HD asli
                frame_hasil = gambar_bounding_boxes_hd(
                    frame_hd=frame,
                    pred_boxes=pred.boxes,
                    deteksi_topi=deteksi_topi,
                    label_kelas_indo=LABEL_KELAS_INDO,
                    ukuran_inferensi=(640, 640)
                )
                # Simpan hasil ke cache untuk frame yang di-skip
                last_frame_hasil = frame_hasil
                last_rekap = rekap_deteksi
                last_is_patuh = is_patuh
                last_apd_kurang = apd_kurang
            else:
                # Jika frame di-skip, gunakan visual & status dari hasil deteksi sebelumnya
                frame_hasil = last_frame_hasil if 'last_frame_hasil' in locals() else frame.copy()
                is_patuh = last_is_patuh
                rekap_deteksi = last_rekap
                apd_kurang = last_apd_kurang

            # Akumulasi jumlah frame patuh dan frame pelanggaran per jenis APD
            if is_patuh:
                jumlah_patuh += 1
            else:
                for a in apd_kurang:
                    if a in rekap_pelanggaran:
                        rekap_pelanggaran[a] += 1

            # Hitung FPS pemrosesan saat ini
            durasi_jalan = time.time() - waktu_mulai
            fps_proses = frame_ke / durasi_jalan if durasi_jalan > 0 else 0

            # Tempelkan panel HUD transparan pada frame lalu tulis ke file video output
            info_bawah = f"Frame: {frame_ke}/{total_frames}"
            frame_final = gambar_overlay_hud(
                frame=frame_hasil,
                is_patuh=is_patuh,
                zona_nama=aturan_zona['nama'],
                apd_wajib=aturan_zona['wajib'],
                apd_kurang=apd_kurang,
                rekap_deteksi=rekap_deteksi,
                fps=fps_proses,
                info_bawah=info_bawah
            )

            out.write(frame_final)

            # Perbarui progres persentase agar dapat dibaca oleh halaman web (polling)
            persen = round((frame_ke / total_frames) * 100, 1) if total_frames > 0 else 0
            video_tasks[task_id].update({
                'persen': persen,
                'frame_ke': frame_ke,
                'total_frame': total_frames,
                'fps': round(fps_proses, 1),
                'jumlah_patuh': jumlah_patuh
            })

    finally:
        # Pastikan file reader & writer video selalu ditutup rapi walaupun terjadi error
        cap.release()
        out.release()

    # KUNCI PEMUTARAN LANGSUNG: Konversi ke Web-Ready MP4 (H.264 YUV420P) via ffmpeg agar autoplay di browser
    path_video_final = konversi_ke_web_mp4(str(path_output))
    nama_file_final = Path(path_video_final).name

    # Hitung persentase kepatuhan total sepanjang durasi video dan tandai task selesai
    waktu_total = time.time() - waktu_mulai
    compliance_rate = round((jumlah_patuh / frame_ke * 100), 1) if frame_ke > 0 else 0

    video_tasks[task_id].update({
        'status': 'selesai',
        'persen': 100.0,
        'compliance_rate': compliance_rate,
        'waktu_total_detik': round(waktu_total, 1),
        'fps_rata2': round(frame_ke / waktu_total, 1) if waktu_total > 0 else 0,
        'rekap_pelanggaran': rekap_pelanggaran,
        'nama_file_hasil': nama_file_final,
        'url_hasil': f"/hasil_video/{nama_file_final}"
    })


# API untuk memulai task pemrosesan file video di latar belakang
@app.route('/api/video/mulai', methods=['POST'])
def api_video_mulai():
    # Ambil zona, ambang batas confidence, dan nilai skip frame dari form web
    kode_zona = request.form.get('zona', 'operasi')
    if kode_zona not in ZONA_RUMAH_SAKIT:
        kode_zona = 'operasi'

    try:
        conf = float(request.form.get('conf', 0.25))
    except ValueError:
        conf = 0.25

    try:
        skip_frames = int(request.form.get('skip', 2))
    except ValueError:
        skip_frames = 2

    path_video_input = None

    # Simpan video upload ke folder video_sampel/ dengan awalan ID acak agar nama tidak bentrok
    if 'file' in request.files and request.files['file'].filename != '':
        f = request.files['file']
        nama_bersih = secure_filename(f.filename)
        path_simpan = Path("video_sampel") / f"upload_{uuid.uuid4().hex[:6]}_{nama_bersih}"
        f.save(str(path_simpan))
        path_video_input = path_simpan
    elif 'nama_sampel' in request.form and request.form['nama_sampel'] != '':
        nama_sampel = request.form['nama_sampel']
        path_cek = Path("video_sampel") / nama_sampel
        if path_cek.exists():
            path_video_input = path_cek

    if path_video_input is None:
        return jsonify({'status': 'error', 'pesan': 'File video tidak ditemukan.'}), 400

    # Buat task_id unik (8 karakter) dan tentukan path file video keluaran di hasil_video/
    task_id = uuid.uuid4().hex[:8]
    path_video_output = Path("hasil_video") / f"deteksi_{task_id}_{path_video_input.stem}.mp4"

    # Daftarkan status awal task di kamus global video_tasks
    video_tasks[task_id] = {
        'status': 'berjalan',
        'task_id': task_id,
        'persen': 0.0,
        'frame_ke': 0,
        'total_frame': 0,
        'fps': 0.0,
        'zona_nama': ZONA_RUMAH_SAKIT[kode_zona]['nama']
    }

    # Jalankan worker_proses_video di background thread agar request HTTP langsung merespons tanpa timeout
    t = threading.Thread(
        target=worker_proses_video,
        args=(task_id, path_video_input, path_video_output, kode_zona, conf, skip_frames),
        daemon=True
    )
    t.start()

    return jsonify({
        'status': 'success',
        'task_id': task_id,
        'pesan': 'Pemrosesan video dimulai.'
    })


# API untuk mengecek status dan persentase kemajuan pemrosesan video
@app.route('/api/video/status/<task_id>', methods=['GET'])
def api_video_status(task_id):
    # Kembalikan JSON status terkini (persen, frame_ke, fps, atau hasil akhir) untuk task_id terkait
    if task_id not in video_tasks:
        return jsonify({'status': 'error', 'pesan': 'Task ID tidak valid.'}), 404
    return jsonify(video_tasks[task_id])


# ==============================================================
# API 3: KAMERA REAL-TIME (WEBCAM)
# ==============================================================

# Streaming video MJPEG real-time untuk elemen <img> di browser
@app.route('/video_feed')
def video_feed():
    # Alirkan byte gambar JPEG secara kontinu menggunakan generator MJPEG
    return Response(
        kamera_manager.ambil_frame_generator(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# API untuk menyalakan kamera webcam
@app.route('/api/kamera/mulai', methods=['POST'])
def api_kamera_mulai():
    # Ambil pengaturan zona & confidence lalu nyalakan kamera_manager
    kode_zona = request.form.get('zona', 'operasi')
    try:
        conf = float(request.form.get('conf', 0.25))
    except ValueError:
        conf = 0.25

    sukses = kamera_manager.mulai(kamera_id=0, kode_zona=kode_zona, conf=conf)
    return jsonify({
        'status': 'success' if sukses else 'error',
        'pesan': 'Kamera berhasil dinyalakan.' if sukses else 'Gagal menyalakan kamera.',
        'is_simulasi': kamera_manager.is_simulasi
    })


# API untuk mematikan kamera webcam
@app.route('/api/kamera/berhenti', methods=['POST'])
def api_kamera_berhenti():
    # Hentikan streaming dan lepaskan hardware webcam
    kamera_manager.berhenti()
    return jsonify({'status': 'success', 'pesan': 'Kamera dihentikan.'})


# API untuk mengambil status kepatuhan terkini dari kamera real-time
@app.route('/api/kamera/status', methods=['GET'])
def api_kamera_status():
    # Kembalikan JSON status FPS dan checklist APD terkini untuk polling frontend
    return jsonify(kamera_manager.ambil_status())


# API untuk mengubah zona ruangan pada streaming kamera aktif
@app.route('/api/kamera/ubah_zona', methods=['POST'])
def api_kamera_ubah_zona():
    # Ubah zona SOP kamera secara real-time saat streaming berlangsung
    kode_zona = request.form.get('zona', 'operasi')
    kamera_manager.set_zona(kode_zona)
    return jsonify({'status': 'success', 'zona': kode_zona})


# API untuk mengalihkan mode cermin kamera (mirror on/off)
@app.route('/api/kamera/toggle_mirror', methods=['POST'])
def api_kamera_toggle_mirror():
    # Balik orientasi kamera (normal <-> cermin) dan kembalikan status barunya
    status_mirror = kamera_manager.toggle_mirror()
    return jsonify({
        'status': 'success',
        'is_mirror': status_mirror,
        'pesan': f"Mode cermin {'diaktifkan' if status_mirror else 'dinonaktifkan'}."
    })


# API untuk mengambil snapshot frame kamera saat ini dan menyimpannya sebagai foto bukti
@app.route('/api/kamera/snapshot', methods=['POST'])
def api_kamera_snapshot():
    # Simpan tangkapan layar frame HD terbaru lalu kembalikan URL gambar ke galeri web
    path_simpan = kamera_manager.ambil_snapshot()
    if path_simpan is None:
        return jsonify({'status': 'error', 'pesan': 'Kamera belum aktif atau belum ada frame.'}), 400

    nama_file = Path(path_simpan).name
    return jsonify({
        'status': 'success',
        'pesan': 'Tangkapan layar berhasil disimpan.',
        'nama_file': nama_file,
        'url': f"/tangkapan_layar/{nama_file}"
    })


# ==============================================================
# MAIN RUNNER & AUTO-BROWSER
# ==============================================================

# Fungsi untuk membuka browser otomatis setelah server Flask siap
def buka_browser_otomatis():
    # Beri jeda 1.2 detik agar server Flask selesai startup sebelum membuka browser
    time.sleep(1.2)
    try:
        webbrowser.open("http://127.0.0.1:5000")
        print("[OK] Browser berhasil dibuka otomatis ke http://127.0.0.1:5000")
    except Exception as e:
        print(f"[INFO] Buka browser manual di: http://127.0.0.1:5000 ({e})")


if __name__ == '__main__':
    print("=" * 70)
    print("APLIKASI WEB SISTEM DETEKSI KEPATUHAN APD MEDIS")
    print("Praktikum Pengolahan Citra Digital & YOLOv8")
    print("======================================================================")
    print(" [INFO] Sedang membuka browser otomatis ke: http://127.0.0.1:5000")
    print(" [PENTING] JANGAN TUTUP TERMINAL INI!")
    print(" [PENTING] JANGAN TEKAN CTRL+C! Biarkan terminal ini tetap menyala")
    print("           agar aplikasi web dapat terus melayani di browser.")
    print("======================================================================")

    # Jalankan thread pembuka browser otomatis, lalu aktifkan server Flask di localhost port 5000
    threading.Thread(target=buka_browser_otomatis, daemon=True).start()
    app.run(host='127.0.0.1', port=5000, debug=False)
