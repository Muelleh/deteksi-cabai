"""Ekstraksi fitur cabai: dipakai SAMA PERSIS di Colab (training) dan di aplikasi Streamlit.

Satu foto potongan cabai (RGB, uint8) diubah menjadi satu baris angka:
- 16 fitur warna (dihitung dari piksel yang berwarna, sehingga latar abu-abu diabaikan)
- 1280 fitur CNN dari MobileNetV2 pralatih (format ONNX)
"""
import cv2
import numpy as np
import onnxruntime as ort

UKURAN_CNN = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NAMA_WARNA = [
    'porsi_berwarna',
    'porsi_merah', 'porsi_oranye', 'porsi_kuning', 'porsi_hijau', 'porsi_lain',
    'hue_sin', 'hue_cos',
    'sat_rata', 'sat_std', 'val_rata', 'val_std',
    'lab_a_rata', 'lab_a_std', 'lab_b_rata', 'lab_b_std',
]
JUMLAH_CNN = 1280
NAMA_CNN = [f'cnn_{i:04d}' for i in range(JUMLAH_CNN)]
NAMA_KOLOM = NAMA_WARNA + NAMA_CNN


def siapkan(rgb, maks_sisi=256):
    """Samakan ukuran foto masukan dengan potongan data latih (sisi terpanjang maks. 256 px)."""
    rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
    s = min(1.0, maks_sisi / max(rgb.shape[:2]))
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return rgb


def fitur_warna(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    berwarna = (s >= 60) & (v >= 50)
    porsi_berwarna = float(berwarna.mean())
    if berwarna.sum() < 20:          # hampir tidak ada piksel berwarna: pakai semua piksel
        berwarna = np.ones_like(berwarna)
    h, s, v, lab = h[berwarna], s[berwarna], v[berwarna], lab[berwarna]

    # Hue OpenCV berskala 0-179 (setengah derajat)
    merah = (h < 8) | (h >= 170)
    oranye = (h >= 8) & (h < 20)
    kuning = (h >= 20) & (h < 35)
    hijau = (h >= 35) & (h < 85)
    lain = ~(merah | oranye | kuning | hijau)

    sudut = h.astype(np.float64) * 2 * np.pi / 180
    return np.array([
        porsi_berwarna,
        merah.mean(), oranye.mean(), kuning.mean(), hijau.mean(), lain.mean(),
        np.sin(sudut).mean(), np.cos(sudut).mean(),
        s.mean() / 255, s.std() / 255, v.mean() / 255, v.std() / 255,
        (lab[:, 1].mean() - 128) / 128, lab[:, 1].std() / 128,
        (lab[:, 2].mean() - 128) / 128, lab[:, 2].std() / 128,
    ], dtype=np.float32)


class Ekstraktor:
    def __init__(self, path_onnx):
        self.sesi = ort.InferenceSession(str(path_onnx), providers=['CPUExecutionProvider'])
        self.input = self.sesi.get_inputs()[0].name

    @staticmethod
    def _tensor(rgb):
        x = cv2.resize(rgb, (UKURAN_CNN, UKURAN_CNN), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    def fitur_cnn(self, daftar_rgb, batch=32):
        keluar = []
        for i in range(0, len(daftar_rgb), batch):
            x = np.stack([self._tensor(r) for r in daftar_rgb[i:i + batch]]).astype(np.float32)
            keluar.append(self.sesi.run(None, {self.input: x})[0].reshape(len(x), -1))
        return np.concatenate(keluar).astype(np.float32)

    def ekstrak(self, daftar_rgb, batch=32):
        """daftar_rgb: list gambar RGB uint8. Hasil: array (n, 1296) sesuai urutan NAMA_KOLOM."""
        daftar_rgb = [siapkan(r) for r in daftar_rgb]
        warna = np.stack([fitur_warna(r) for r in daftar_rgb])
        return np.hstack([warna, self.fitur_cnn(daftar_rgb, batch)])
