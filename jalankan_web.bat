@echo off
REM Menonaktifkan tampilan ulang perintah di jendela CMD agar terlihat rapi
title Server Deteksi Kepatuhan APD Medis
REM Menampilkan informasi pembuka dan alamat URL aplikasi web
echo ======================================================================
echo Membuka Aplikasi Web Deteksi Kepatuhan APD Medis...
echo Browser akan otomatis terbuka ke: http://127.0.0.1:5000
echo ======================================================================
echo PENTING: JANGAN TUTUP JENDELA INI SELAMA MENGGUNAKAN WEBSITE!
echo ======================================================================
REM Menjalankan file server utama Flask (app.py) menggunakan Python
python app.py
REM Menahan jendela CMD agar tidak langsung tertutup jika terjadi error/selesai
pause

