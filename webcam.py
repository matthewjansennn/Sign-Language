import json
import os
import time
import threading
from collections import deque, Counter

import cv2
import numpy as np

try:
    import keras
except ImportError:
    from tensorflow import keras


# ==============================================================================
# 1. PENGATURAN PARAMETER (MUDAH DIUBAH)
# ==============================================================================
MODEL_PATH = "saved_models/asl_best_model.keras"
CLASSES_PATH = "saved_models/classes.json"

CAMERA_INDEX = 0               # 0 untuk webcam bawaan, 1/2 untuk webcam eksternal
MIRROR_FRAME = True            # True agar tampilan webcam seperti cermin

PREDICTION_INTERVAL = 0.2      # Interval prediksi dalam detik (0.2s = 5 prediksi/detik)
CONFIDENCE_THRESHOLD = 0.80    # Ambang batas confidence minimal (80%)

STABILITY_WINDOW = 3           # Jumlah riwayat prediksi terakhir yang dicek
STABILITY_MIN_COUNT = 2        # Minimal kemunculan kelas yang sama agar dianggap stabil

USE_ROI = True                 # True: deteksi di dalam kotak area tangan (lebih akurat)
ROI_SIZE = 300                 # Ukuran kotak area tangan (300x300 piksel)


# ==============================================================================
# 2. KELAS UTAMA KLASIFIKASI ASL REAL-TIME
# ==============================================================================
class ASLRealtimeClassifier:
    def __init__(self):
        # Load model terbaik & daftar nama kelas
        print(f"[INFO] Memuat model dari: {MODEL_PATH}")
        self.model = keras.models.load_model(MODEL_PATH)

        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            self.classes = json.load(f)

        # Otomatis membaca ukuran input & channel warna dari arsitektur model
        # sehingga langsung kompatibel jika model diganti dengan versi baru
        _, self.img_height, self.img_width, self.img_channels = self.model.input_shape
        self.has_rescaling_layer = any(
            isinstance(layer, keras.layers.Rescaling) for layer in self.model.layers
        )

        print(
            f"[INFO] Model siap | Input: {self.img_width}x{self.img_height} "
            f"| Channels: {self.img_channels} | Kelas: {len(self.classes)}"
        )

        # State untuk Stability Check & Register Letter
        self.prediction_history = deque(maxlen=STABILITY_WINDOW)
        self.last_registered_class = None
        self.registered_text = ""

        # State tampilan & sinkronisasi thread
        self.current_prediction = "Menunggu..."
        self.current_confidence = 0.0
        self.stability_status = "Inisialisasi"
        self.is_stable = False

        self.latest_roi = None
        self.frame_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.running = False

    def preprocess_frame(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Menyesuaikan format warna, resolusi, dan skala piksel dengan model."""
        if self.img_channels == 1:
            processed = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        else:
            processed = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

        processed = cv2.resize(
            processed,
            (self.img_width, self.img_height),
            interpolation=cv2.INTER_AREA
        )

        # Bentuk tensor (1, height, width, channels)
        tensor = np.expand_dims(processed, axis=0).astype("float32")
        if self.img_channels == 1:
            tensor = np.expand_dims(tensor, axis=-1)

        # Jika model belum memiliki layer Rescaling(1./255), normalisasi manual
        if not self.has_rescaling_layer:
            tensor = tensor / 255.0

        return tensor

    def update_state(self, raw_label: str, confidence: float):
        """Logika Threshold, Stability Check (2/3), Register Letter, & Kelas Khusus."""
        with self.state_lock:
            self.current_confidence = confidence

            # 1. Confidence Threshold Check
            if confidence < CONFIDENCE_THRESHOLD:
                pred_label = "Unknown"
            else:
                pred_label = raw_label

            self.current_prediction = pred_label
            self.prediction_history.append(pred_label)

            # 2. Stability Check (minimal 2 dari 3 prediksi terakhir sama)
            counts = Counter(self.prediction_history)
            most_common_label, count = counts.most_common(1)[0]

            if most_common_label != "Unknown" and count >= STABILITY_MIN_COUNT:
                stable_class = most_common_label
                self.is_stable = True
            else:
                stable_class = None
                self.is_stable = False

            # Jika belum stabil atau Unknown, jangan daftarkan huruf apa pun
            if stable_class is None:
                if pred_label == "Unknown":
                    self.stability_status = f"Unknown (< {int(CONFIDENCE_THRESHOLD * 100)}%)"
                else:
                    self.stability_status = f"Menunggu Stabil ({count}/{STABILITY_WINDOW})"
                return

            # 3. Penanganan Kelas Khusus & Register Letter
            stable_key = stable_class.lower()

            if stable_key == "nothing":
                # Reset pengunci agar huruf yang sama (double letter) bisa didaftarkan lagi
                self.last_registered_class = None
                self.stability_status = "Siap Input (Nothing - Gestur Dilepas)"

            elif stable_key != self.last_registered_class:
                # Daftarkan karakter/aksi hanya satu kali per gestur stabil
                if stable_key == "space":
                    self.registered_text += " "
                    self.stability_status = "STABIL: [SPACE] Ditambahkan"
                elif stable_key == "del":
                    self.registered_text = self.registered_text[:-1]
                    self.stability_status = "STABIL: [DEL] Karakter Dihapus"
                else:
                    self.registered_text += stable_class
                    self.stability_status = f"TERDAFTAR: '{stable_class}'"

                self.last_registered_class = stable_key

            else:
                # Gestur masih sama dengan yang terakhir didaftarkan (cegah duplikasi)
                self.stability_status = f"Stabil: '{stable_class}' (Gestur Ditahan)"

    def _inference_worker(self):
        """Thread terpisah untuk inferensi CNN agar video webcam tetap mulus."""
        while self.running:
            start_time = time.time()

            with self.frame_lock:
                roi_copy = None if self.latest_roi is None else self.latest_roi.copy()

            if roi_copy is not None:
                input_tensor = self.preprocess_frame(roi_copy)
                preds = self.model.predict(input_tensor, verbose=0)[0]

                max_idx = int(np.argmax(preds))
                confidence = float(preds[max_idx])
                raw_label = self.classes[max_idx]

                self.update_state(raw_label, confidence)

            # Jaga jeda antar prediksi sesuai PREDICTION_INTERVAL
            elapsed = time.time() - start_time
            sleep_time = max(0.0, PREDICTION_INTERVAL - elapsed)
            time.sleep(sleep_time)

    def draw_ui(self, frame: np.ndarray, roi_coords: tuple):
        """Menggambar kotak ROI, status prediksi, dan hasil teks ke layar."""
        h, w, _ = frame.shape
        x1, y1, x2, y2 = roi_coords

        with self.state_lock:
            pred = self.current_prediction
            conf = self.current_confidence * 100
            status = self.stability_status
            stable = self.is_stable
            text_out = self.registered_text

        # Warna kotak ROI: Hijau jika stabil, Kuning jika transisi, Merah jika Unknown
        if pred == "Unknown":
            box_color = (0, 0, 255)
        elif stable:
            box_color = (0, 220, 0)
        else:
            box_color = (0, 215, 255)

        if USE_ROI:
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(
                frame, "Area Tangan", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2
            )

        # Panel Informasi Atas (Semi-transparan)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 115), (20, 20, 20), -1)
        cv2.rectangle(overlay, (0, h - 75), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Informasi Prediksi, Confidence, dan Status Kestabilan
        cv2.putText(
            frame, f"Prediksi   : {pred}", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
        )
        cv2.putText(
            frame, f"Confidence : {conf:.1f}%", (15, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 230, 255), 2
        )
        cv2.putText(
            frame, f"Status     : {status}", (15, 94),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2
        )

        # Panel Hasil Teks Terdaftar di Bawah
        display_text = text_out[-45:] if len(text_out) > 45 else text_out
        cv2.putText(
            frame, "Hasil Teks:", (15, h - 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1
        )
        cv2.putText(
            frame, f"{display_text}_", (15, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2
        )

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka webcam pada index {CAMERA_INDEX}.")

        # Jalankan thread prediksi di latar belakang
        self.running = True
        worker_thread = threading.Thread(target=self._inference_worker, daemon=True)
        worker_thread.start()

        print("[INFO] Webcam aktif. Tekan 'C' untuk hapus teks, 'Q' atau 'ESC' untuk keluar.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if MIRROR_FRAME:
                    frame = cv2.flip(frame, 1)

                h, w, _ = frame.shape

                # Tentukan area ROI di sisi kanan layar agar nyaman untuk tangan
                if USE_ROI:
                    x2 = w - 40
                    x1 = max(0, x2 - ROI_SIZE)
                    y1 = max(125, (h - ROI_SIZE) // 2)
                    y2 = min(h - 85, y1 + ROI_SIZE)
                    roi = frame[y1:y2, x1:x2]
                else:
                    x1, y1, x2, y2 = 0, 0, w, h
                    roi = frame

                # Kirim frame terbaru ke thread inferensi tanpa memblokir tampilan
                with self.frame_lock:
                    self.latest_roi = roi

                self.draw_ui(frame, (x1, y1, x2, y2))
                cv2.imshow("ASL Real-Time Alphabet Classifier", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q atau ESC
                    break
                elif key in (ord("c"), ord("C")):    # C untuk reset teks
                    with self.state_lock:
                        self.registered_text = ""
                        self.last_registered_class = None
                elif key == 8:                        # Backspace manual
                    with self.state_lock:
                        self.registered_text = self.registered_text[:-1]

        finally:
            self.running = False
            worker_thread.join(timeout=1.0)
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    app = ASLRealtimeClassifier()
    app.run()