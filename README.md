# Monitoring Kepatuhan APD & Identifikasi Karyawan (YOLOv8n ONNX + Face Recognition)

Aplikasi web *real-time* berbasis **ONNX Runtime Web** dan **Face Recognition** yang berjalan 100% di peramban (*client-side static web*) sehingga dapat di-deploy secara gratis dan permanen di **Vercel**.

## Fitur Utama
1. **Deteksi Keberadaan Karyawan & 3 APD Wajib (`best.onnx`):** Helm keselamatan, rompi keselamatan, dan sepatu keselamatan secara *real-time* di browser.
2. **Identifikasi Karyawan (*Face Recognition*):** Ekstraksi *embedding* wajah 128-D secara lokal di browser (model terbundel di `models/faceapi/`), pendaftaran/penghapusan wajah tanpa *training* ulang, serta fitur **Ekspor/Impor Data Wajah (`.json`)** untuk pindah perangkat saat presentasi.
3. **Logika Kepatuhan Multi-Frame:** Asosiasi spasial *person–wajah–APD*, jendela analisis *multi-frame*, penanganan kaki terpotong *frame* (`BELUM TERVERIFIKASI`), dan mode cakupan area (`Area Kerja` vs `Hanya Terdaftar`).
4. **Peringatan Visual & Audio Bahasa Indonesia:** Banner status merah/hijau/kuning dan suara peringatan otomatis Bahasa Indonesia (Web Speech API `id-ID`) dengan kontrol *Mute* instan dan *cooldown* 15 detik.
5. **Riwayat Pelanggaran & Ekspor Excel 5 Sheet (`.xlsx`):** Foto bukti *snapshot* dan ekspor laporan Excel 5 *sheet* (`Ringkasan`, `Semua Log`, `Helm`, `Rompi`, `Sepatu`) lengkap dengan *thumbnail* foto bukti.

- **Peneliti:** Juniar Akhsan (NIM 20220040085) — Program Studi Teknik Informatika, Universitas Nusa Putra
- **Studi Kasus:** PT PLN (Persero) UP3 Kota Sukabumi
