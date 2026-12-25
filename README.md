# Aplikasi Python: Album Firestore + YOLO

Aplikasi web Flask yang:
- Mengakses gambar dari Firestore (koleksi `camera_foto`, `camera_ocr`, `camera_face`, `camera_qr`, `camera_barcode`).
- Menampilkan gambar sebagai album per mode.
- Menjalankan deteksi YOLO (ONNX) pada gambar di folder server.

## Menjalankan

1. Salin `.env` dari proyek (root) atau set variabel:
   - `GOOGLE_CLOUD_PROJECT`
   - `GOOGLE_APPLICATION_CREDENTIALS` (path service account)
   - `FIRESTORE_DATABASE_ID`
   - `SERVER_IMAGE_DIR` (opsional, default `./server_images`)
   - `YOLO_MODEL_PATH` (opsional, default `./models/yolov8n.onnx`)
   - `PYAPP_PORT` (opsional, default `5000`)

2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan:
   ```bash
   python3 app.py
   ```

4. Buka `http://localhost:5000`.

## Struktur
- `app.py` - server Flask.
- `firestore_access.py` - akses Firestore.
- `yolo_detector.py` - deteksi YOLO ONNX.
- `templates/` - halaman HTML.
- `server_images/` - folder gambar server (YOLO).
- `models/yolov8n.onnx` - model YOLO.
