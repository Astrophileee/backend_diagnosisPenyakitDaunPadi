import os
import json
import io
import numpy as np
import joblib
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray

# ==============================================================================
# KONFIGURASI PATH
# ==============================================================================
# Asumsi: API dijalankan dari dalam folder api/
MODEL_PATH = '../training/output/svm_model.pkl'
SCALER_PATH = '../training/output/scaler.pkl'
CLASS_NAMES_PATH = '../training/output/class_names.json'

# Harus sama dengan parameter yang digunakan saat preprocessing
IMG_SIZE = (128, 128)
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_ORIENTATIONS = 9

# Mapping label ke Bahasa Indonesia
LABEL_INDONESIA_MAP = {
    'Healthy':    'Sehat',
    'Hawar_Daun': 'Hawar Daun Bakteri',
    'Blast':      'Blas',
    'Tungro':     'Tungro',
}

# Informasi singkat per penyakit untuk response API
DISEASE_INFO_MAP = {
    'Healthy': 'Daun padi dalam kondisi sehat. Tidak terdeteksi gejala penyakit.',
    'Hawar_Daun': (
        'Hawar Daun Bakteri (Bacterial Leaf Blight) disebabkan oleh bakteri '
        'Xanthomonas oryzae pv. oryzae. Gejala: daun mengering dari ujung atau tepi, '
        'berwarna kuning hingga coklat keabuan.'
    ),
    'Blast': (
        'Blas (Rice Blast) disebabkan oleh jamur Magnaporthe oryzae. '
        'Gejala: bercak berbentuk belah ketupat dengan tepi coklat kemerahan pada daun, '
        'buku batang, dan malai.'
    ),
    'Tungro': (
        'Tungro disebabkan oleh dua virus (RTBV dan RTSV) yang ditularkan oleh wereng hijau. '
        'Gejala: daun berwarna kuning kemerahan dan pertumbuhan tanaman terhambat.'
    ),
}

# Solusi penanganan penyakit
SOLUTION_MAP = {
    'Healthy': 'Pertahankan perawatan saat ini. Pastikan tanaman mendapatkan air dan pupuk berimbang.',
    'Hawar_Daun': (
        '1. Gunakan varietas padi yang tahan penyakit.\n'
        '2. Atur pengairan agar lahan tidak tergenang terus-menerus.\n'
        '3. Hindari pemupukan Nitrogen (Urea) berlebih, gunakan pupuk berimbang (N, P, K).\n'
        '4. Semprotkan bakterisida berbahan aktif tembaga jika serangan meluas.'
    ),
    'Blast': (
        '1. Gunakan benih bersertifikat dan varietas tahan blas.\n'
        '2. Hindari jarak tanam terlalu rapat untuk menjaga sirkulasi udara.\n'
        '3. Jangan gunakan pupuk Nitrogen secara berlebihan dan aplikasi harus bertahap.\n'
        '4. Gunakan fungisida sistemik berbahan aktif trisiklazol atau difenokonazol saat gejala awal muncul.'
    ),
    'Tungro': (
        '1. Lakukan penanaman serempak untuk memutus siklus hama.\n'
        '2. Kendalikan serangga vektor (wereng hijau) menggunakan insektisida anjuran.\n'
        '3. Segera cabut dan musnahkan tanaman yang menunjukkan gejala awal tungro agar tidak menular.\n'
        '4. Hindari penanaman pada saat puncak populasi wereng hijau.'
    ),
}

# State global untuk model (lazy loading saat startup)
_model = None
_scaler = None
_class_names = None


# ==============================================================================
# LOAD ARTIFACTS
# ==============================================================================
def load_artifacts():
    """
    Memuat model SVM, scaler, dan class_names dari file.
    Dipanggil sekali saat server startup.
    """
    global _model, _scaler, _class_names

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model tidak ditemukan di '{MODEL_PATH}'. "
            f"Jalankan training/train_svm.py terlebih dahulu!"
        )
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler tidak ditemukan di '{SCALER_PATH}'."
        )
    if not os.path.exists(CLASS_NAMES_PATH):
        raise FileNotFoundError(
            f"class_names.json tidak ditemukan di '{CLASS_NAMES_PATH}'."
        )

    _model = joblib.load(MODEL_PATH)
    _scaler = joblib.load(SCALER_PATH)
    with open(CLASS_NAMES_PATH, 'r') as f:
        _class_names = json.load(f)

    print(f"[Startup] Model SVM berhasil dimuat dari: {MODEL_PATH}")
    print(f"[Startup] Kelas: {_class_names}")


# ==============================================================================
# PREPROCESSING GAMBAR
# ==============================================================================
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Memproses bytes gambar menjadi vektor fitur HOG yang siap diprediksi.

    Langkah:
    1. Buka gambar dari bytes menggunakan PIL
    2. Konversi ke RGB (handle grayscale / RGBA)
    3. Resize ke IMG_SIZE (128x128)
    4. Normalisasi nilai piksel ke [0, 1]
    5. Konversi ke grayscale
    6. Ekstraksi fitur HOG
    7. Normalisasi fitur menggunakan StandardScaler

    Args:
        image_bytes: Bytes mentah dari gambar yang di-upload.

    Returns:
        Vektor fitur HOG yang sudah dinormalisasi, shape (1, n_features).
    """
    # Buka dan preproses gambar
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = image.resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0

    # Konversi ke grayscale untuk HOG
    image_gray = rgb2gray(image_array)

    # Ekstraksi fitur HOG
    features = hog(
        image_gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
    )

    # Normalisasi menggunakan scaler yang sudah di-fit saat training
    features_scaled = _scaler.transform(features.reshape(1, -1))
    return features_scaled


# ==============================================================================
# FUNGSI PREDIKSI
# ==============================================================================
def predict_image(image_bytes: bytes) -> dict:
    """
    Melakukan prediksi penyakit daun padi dari bytes gambar menggunakan SVM.

    Args:
        image_bytes: Bytes mentah dari gambar yang di-upload.

    Returns:
        dict: Hasil prediksi berisi class_name, confidence, label_indonesia, dll.
    """
    if _model is None or _scaler is None or _class_names is None:
        load_artifacts()

    # Preprocess gambar → vektor fitur HOG
    features_scaled = preprocess_image(image_bytes)

    # Prediksi kelas
    predicted_idx = int(_model.predict(features_scaled)[0])
    predicted_class = _class_names[predicted_idx]

    # Dapatkan confidence score menggunakan probability (aktif saat SVC(probability=True))
    proba = _model.predict_proba(features_scaled)[0]
    confidence = round(float(np.max(proba)) * 100, 2)

    # Confidence per kelas (dalam persen)
    all_scores = {
        _class_names[i]: round(float(proba[i]) * 100, 2)
        for i in range(len(_class_names))
    }

    label_id = LABEL_INDONESIA_MAP.get(predicted_class, predicted_class)
    disease_info = DISEASE_INFO_MAP.get(predicted_class, '')
    solution = SOLUTION_MAP.get(predicted_class, '')

    return {
        'predicted_class': predicted_class,
        'predicted_class_id': predicted_idx,
        'label_indonesia': label_id,
        'confidence': confidence,
        'all_scores': all_scores,
        'disease_info': disease_info,
        'solution': solution,
    }
