# Folder Gambar Sampel (`gambar_sampel/`)

Folder ini digunakan untuk menaruh foto atau gambar uji coba sistem deteksi kepatuhan APD medis.

### Cara Penggunaan:
1. Masukkan foto tenaga medis (dokter, perawat, atau staf laboratorium) ke dalam folder ini dalam format `.jpg`, `.jpeg`, atau `.png`.
2. Contoh nama file:
   - `petugas_lengkap.jpg` (memakai Coverall, Gloves, Goggles, dan Mask)
   - `petugas_tanpa_masker.jpg`
   - `dokter_operasi.png`
3. Jika Anda menjalankan program tanpa argumen:
   ```bash
   python deteksi_gambar.py
   ```
   Program akan otomatis mendeteksi gambar pertama yang ada di dalam folder ini.
4. Jika ingin menguji gambar tertentu secara spesifik:
   ```bash
   python deteksi_gambar.py --gambar gambar_sampel/nama_foto.jpg
   ```

