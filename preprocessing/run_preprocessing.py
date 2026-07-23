import os
import pandas as pd
import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog
from skimage.color import rgb2gray

# ==============================================================================
# KONFIGURASI
# ==============================================================================
# Path ke folder dataset (relatif dari dalam folder preprocessing/)
DATASET_DIR = 'Leaf Disease Dataset'
OUTPUT_DIR = 'output'

# Ukuran gambar yang akan di-resize sebelum ekstraksi fitur
IMG_SIZE = (128, 128)

# Ukuran minimum gambar yang dianggap valid (piksel)
MIN_IMAGE_SIZE = (32, 32)

# Parameter HOG (Histogram of Oriented Gradients)
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_ORIENTATIONS = 9

# Mapping nama folder -> label kelas yang dinormalisasi (4 kelas target)
# Folder yang tidak ada di sini akan DIABAIKAN (misal: Brownspot)
LABEL_MAP = {
    'Healthy':                  'Healthy',
    'Mild Bacterial blight':    'Hawar_Daun',
    'Severe Bacterial blight':  'Hawar_Daun',
    'Mild Blast':               'Blast',
    'Severe Blast':             'Blast',
    'Mild Tungro':              'Tungro',
    'Severe Tungro':            'Tungro',
}

# Label dalam Bahasa Indonesia untuk laporan
LABEL_INDONESIA_MAP = {
    'Healthy':      'Sehat',
    'Hawar_Daun':   'Hawar Daun Bakteri',
    'Blast':        'Blas',
    'Tungro':       'Tungro',
}


# ==============================================================================
# FUNGSI VALIDASI GAMBAR
# ==============================================================================
def validate_image(filepath: str) -> bool:
    """
    Memvalidasi apakah sebuah file gambar dapat dibuka dan tidak korup.
    Mengembalikan True jika valid, False jika tidak.
    """
    try:
        with Image.open(filepath) as img:
            if img.size[0] < MIN_IMAGE_SIZE[0] or img.size[1] < MIN_IMAGE_SIZE[1]:
                return False
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, Exception):
        return False


# ==============================================================================
# FUNGSI EKSTRAKSI FITUR HOG
# ==============================================================================
def extract_hog_features(filepath: str) -> np.ndarray:
    """
    Membuka gambar, melakukan resize, dan mengekstrak fitur HOG.

    Args:
        filepath: Path ke file gambar.

    Returns:
        Vektor fitur HOG sebagai numpy array 1D.
    """
    with Image.open(filepath) as img:
        img = img.convert('RGB')
        img = img.resize(IMG_SIZE)
        img_array = np.array(img, dtype=np.float32) / 255.0  # Normalisasi ke [0, 1]

    # Konversi ke grayscale untuk HOG
    img_gray = rgb2gray(img_array)

    features = hog(
        img_gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
    )
    return features


# ==============================================================================
# FUNGSI UTAMA PREPROCESSING
# ==============================================================================
def run_preprocessing():
    print("=" * 60)
    print("Memulai proses Preprocessing Dataset (SVM)...")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    splits = ['train', 'validation']

    for split in splits:
        split_dir = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_dir):
            print(f"[PERINGATAN] Folder split '{split_dir}' tidak ditemukan, dilewati.")
            continue

        print(f"\n{'=' * 60}")
        print(f"Memproses split: '{split}'")
        print(f"{'=' * 60}")

        records = []
        features_list = []
        labels_list = []
        stats_valid = {}
        stats_skipped = {}
        stats_ignored = {}

        folder_names = sorted(os.listdir(split_dir))

        for folder_name in folder_names:
            folder_path = os.path.join(split_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue

            # Cek apakah folder ada di LABEL_MAP (4 kelas target)
            if folder_name not in LABEL_MAP:
                ignored_count = len(os.listdir(folder_path))
                stats_ignored[folder_name] = ignored_count
                print(f"  [ABAIKAN] Folder '{folder_name}' ({ignored_count} file) - bukan kelas target.")
                continue

            label = LABEL_MAP[folder_name]
            label_id = LABEL_INDONESIA_MAP.get(label, label)
            all_files = os.listdir(folder_path)
            valid_count = 0
            skipped_count = 0

            print(f"\n  Memproses: '{folder_name}' -> Label: '{label}'")

            for filename in all_files:
                ext = os.path.splitext(filename)[1]
                if ext not in VALID_EXTENSIONS:
                    skipped_count += 1
                    continue

                filepath = os.path.join(folder_path, filename)

                if not validate_image(filepath):
                    print(f"    [SKIP] File tidak valid: {filename}")
                    skipped_count += 1
                    continue

                # Ekstraksi fitur HOG
                try:
                    features = extract_hog_features(filepath)
                except Exception as e:
                    print(f"    [SKIP] Gagal ekstraksi fitur '{filename}': {e}")
                    skipped_count += 1
                    continue

                features_list.append(features)
                labels_list.append(label)

                records.append({
                    'filepath': filepath.replace('\\', '/'),
                    'folder_asal': folder_name,
                    'label': label,
                    'label_indonesia': label_id,
                })
                valid_count += 1

            stats_valid[folder_name] = valid_count
            stats_skipped[folder_name] = skipped_count
            print(f"    -> Valid: {valid_count} | Diskip: {skipped_count}")

        # Encode label ke integer
        unique_labels = sorted(list(set(labels_list)))
        label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        labels_encoded = np.array([label_to_idx[lbl] for lbl in labels_list], dtype=np.int32)
        features_array = np.array(features_list, dtype=np.float32)

        # Simpan fitur ke .npz
        npz_path = os.path.join(OUTPUT_DIR, f'features_{split}.npz')
        np.savez_compressed(
            npz_path,
            X=features_array,
            y=labels_encoded,
            class_names=np.array(unique_labels),
        )

        # Simpan manifest CSV
        df = pd.DataFrame(records)
        manifest_path = os.path.join(OUTPUT_DIR, f'dataset_manifest_{split}.csv')
        df.to_csv(manifest_path, index=False)

        # Laporan per split
        print(f"\n  {'-' * 50}")
        print(f"  LAPORAN SPLIT: {split.upper()}")
        print(f"  {'-' * 50}")
        print(f"  Total gambar valid : {len(df)}")
        print(f"  Dimensi fitur HOG  : {features_array.shape[1]} dimensi")
        print(f"  Output fitur       : {npz_path}")
        print(f"  Output manifest    : {manifest_path}")
        print(f"\n  Distribusi per kelas (setelah merge):")
        labels_array = np.array(labels_list)
        for lbl in unique_labels:
            count = np.sum(labels_array == lbl)
            print(f"    [{lbl}] ({LABEL_INDONESIA_MAP.get(lbl, lbl)}): {count} gambar")

        # Periksa class imbalance
        label_counts = {lbl: np.sum(labels_array == lbl) for lbl in unique_labels}
        counts = list(label_counts.values())
        if counts and min(counts) > 0:
            ratio = max(counts) / min(counts)
            if ratio > 1.5:
                print(
                    f"\n  [PERINGATAN] Class imbalance terdeteksi (rasio max/min = {ratio:.2f}x). "
                    f"Script training akan menggunakan class_weight='balanced'."
                )

    print("\n" + "=" * 60)
    print("PREPROCESSING SELESAI!")
    print("Langkah selanjutnya: jalankan training/train_svm.py")
    print("=" * 60)


if __name__ == "__main__":
    run_preprocessing()
