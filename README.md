# Monitoring Kepatuhan APD & Identifikasi Karyawan (YOLOv8n ONNX + ArcFace 512-D)

Aplikasi web *real-time* berbasis **ONNX Runtime Web** dan **InsightFace ArcFace 512-D** yang berjalan 100% di peramban (*client-side static web*) dengan antarmuka **IBM Plex Sans & Mono** bertema PLN K3 *Operate-mode*, sehingga dapat di-deploy secara gratis dan permanen di **Vercel**.

- **URL Live (Vercel):** https://apdmonitoring-ten.vercel.app/
- **Peneliti:** Juniar Akhsan (NIM 20220040085), Program Studi Teknik Informatika, Universitas Nusa Putra
- **Studi Kasus:** PT PLN (Persero) UP3 Kota Sukabumi

## Fitur Utama
1. **Deteksi Keberadaan Karyawan & 3 APD Wajib (`models/best.onnx`, 12,2 MB):** Hasil pelatihan Google Colab GPU NVIDIA Tesla T4 selama 100 *epoch* untuk kelas `person`, `safety_helmet`, `safety_vest`, dan `safety_shoes` via **ONNX Runtime Web (WebGPU / WASM)**.
2. **Identifikasi Karyawan ArcFace 512-D (`models/arcface_w600k_mbf.onnx`, 13,0 MB):** Ekstraksi *embedding* wajah 512 dimensi berbasis InsightFace MobileFaceNet dengan deteksi dan penyelarasan 5 titik wajah via `@vladmandic/face-api` serta pencocokan *Cosine Similarity* (`>= 0,40`) di browser, lengkap dengan fitur **Ekspor/Impor Data Wajah (`.json`)**.
3. **Logika Kepatuhan Multi-Frame & Siluet 3 Zona APD:** Asosiasi spasial *person-wajah-APD*, jendela analisis *multi-frame* (`>= 5 frame` & `>= 1,5 detik`), penanganan kaki terpotong *frame* (`BELUM VERIFIKASI`), indikator siluet pekerja 3 zona APD, serta kontrol mode cakupan area (`Area Kerja` vs `Hanya Terdaftar`).
4. **Peringatan Visual & Audio Bahasa Indonesia:** Banner status visual, daftar status per individu, serta suara peringatan otomatis Bahasa Indonesia (Web Speech API `id-ID`) dengan kontrol *Suara aktif/mati* instan dan *cooldown* 15 detik.
5. **Riwayat Pelanggaran & Ekspor Excel 5 Sheet (`.xlsx`):** Penyimpanan otomatis foto bukti *snapshot* dan ekspor laporan ExcelJS lima *sheet* (`Ringkasan`, `Semua Log`, `Helm`, `Rompi`, `Sepatu`) lengkap dengan *thumbnail* foto bukti serta tombol *Reset log*.
