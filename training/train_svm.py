import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend agar bisa menyimpan plot tanpa display
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# ==============================================================================
# KONFIGURASI
# ==============================================================================
PREPROCESSING_OUTPUT_DIR = '../preprocessing/output'
OUTPUT_DIR = 'output'

# Hyperparameter grid untuk GridSearchCV
PARAM_GRID = {
    'C':      [0.1, 1, 10, 100],
    'kernel': ['rbf', 'linear'],
    'gamma':  ['scale', 'auto'],
}

# Cross-validation
CV_FOLDS = 5
RANDOM_SEED = 42

# Label dalam Bahasa Indonesia untuk laporan
LABEL_INDONESIA_MAP = {
    'Healthy':    'Sehat',
    'Hawar_Daun': 'Hawar Daun Bakteri',
    'Blast':      'Blas',
    'Tungro':     'Tungro',
}


# ==============================================================================
# FUNGSI PEMBANTU
# ==============================================================================
def load_features(split: str) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Memuat fitur HOG dan label dari file .npz hasil preprocessing.

    Args:
        split: Nama split dataset ('train' atau 'validation').

    Returns:
        Tuple (X, y, class_names).
    """
    npz_path = os.path.join(PREPROCESSING_OUTPUT_DIR, f'features_{split}.npz')
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"File fitur tidak ditemukan: '{npz_path}'. "
            f"Jalankan preprocessing/run_preprocessing.py terlebih dahulu!"
        )

    data = np.load(npz_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    class_names = data['class_names'].tolist()
    print(f"[Load] Split '{split}': {X.shape[0]} sampel, {X.shape[1]} fitur, kelas: {class_names}")
    return X, y, class_names


def compute_class_weights(y: np.ndarray) -> dict:
    """Menghitung class weight untuk mengatasi class imbalance."""
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    class_weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    print("\nClass Weights (untuk mengatasi imbalance):")
    for cls_idx, weight in class_weight_dict.items():
        print(f"  Class {cls_idx}: {weight:.4f}")
    return class_weight_dict


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    save_path: str = None,
):
    """Menyimpan plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    display_names = [LABEL_INDONESIA_MAP.get(c, c) for c in class_names]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Greens',
        xticklabels=display_names, yticklabels=display_names, ax=ax,
    )
    ax.set_xlabel('Prediksi')
    ax.set_ylabel('Label Asli')
    ax.set_title('Confusion Matrix — Validation Set')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix disimpan di: {save_path}")
    plt.close()


# ==============================================================================
# FUNGSI UTAMA TRAINING
# ==============================================================================
def run_training():
    print("=" * 60)
    print("Memulai proses Training Model SVM...")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Load fitur hasil preprocessing ──
    print("\n[1/6] Memuat fitur dari hasil preprocessing...")
    X_train, y_train, class_names_train = load_features('train')
    X_val, y_val, class_names_val = load_features('validation')

    # Pastikan class_names konsisten antara train dan val
    class_names = class_names_train
    print(f"\nKelas: {class_names}")
    print(f"Jumlah kelas: {len(class_names)}")

    # ── 2. Simpan class_names.json ──
    class_names_path = os.path.join(OUTPUT_DIR, 'class_names.json')
    with open(class_names_path, 'w') as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)
    print(f"\nclass_names.json disimpan di: {class_names_path}")

    # ── 3. Normalisasi fitur menggunakan StandardScaler ──
    # Wajib dilakukan sebelum SVM agar fitur berskala seragam
    print("\n[2/6] Normalisasi fitur dengan StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    scaler_path = os.path.join(OUTPUT_DIR, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler disimpan di: {scaler_path}")

    # ── 4. Hitung class weights ──
    print("\n[3/6] Menghitung class weights...")
    class_weight_dict = compute_class_weights(y_train)

    # ── 5. GridSearchCV untuk mencari hyperparameter terbaik ──
    print(f"\n[4/6] Memulai GridSearchCV...")
    print(f"  Parameter grid : {PARAM_GRID}")
    print(f"  Cross-validation: {CV_FOLDS} fold (StratifiedKFold)")
    print(f"  Scoring         : accuracy")
    print(f"  (Proses ini bisa memakan waktu beberapa menit...)\n")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    base_svm = SVC(
        class_weight='balanced',
        probability=True,   # Aktifkan agar bisa mendapat confidence score
        random_state=RANDOM_SEED,
    )

    grid_search = GridSearchCV(
        estimator=base_svm,
        param_grid=PARAM_GRID,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,          # Gunakan semua core CPU
        verbose=2,
        refit=True,         # Retrain dengan param terbaik pada seluruh data train
    )

    grid_search.fit(X_train_scaled, y_train)

    print(f"\nHasil GridSearchCV:")
    print(f"  Hyperparameter terbaik : {grid_search.best_params_}")
    print(f"  Skor CV terbaik        : {grid_search.best_score_:.4f} ({grid_search.best_score_ * 100:.2f}%)")

    best_model = grid_search.best_estimator_

    # ── 6. Simpan model terbaik ──
    model_path = os.path.join(OUTPUT_DIR, 'svm_model.pkl')
    joblib.dump(best_model, model_path)
    print(f"\nModel SVM terbaik disimpan di: {model_path}")

    # Simpan juga detail GridSearch untuk analisis
    cv_results_df = pd.DataFrame(grid_search.cv_results_)
    cv_results_path = os.path.join(OUTPUT_DIR, 'grid_search_results.csv')
    cv_results_df.to_csv(cv_results_path, index=False)
    print(f"Hasil GridSearch disimpan di: {cv_results_path}")

    # ── 7. Evaluasi pada Validation Set ──
    print(f"\n[5/6] Evaluasi pada Validation Set...")
    y_pred = best_model.predict(X_val_scaled)

    acc = accuracy_score(y_val, y_pred)
    print(f"\n  Akurasi Validation Set: {acc:.4f} ({acc * 100:.2f}%)")

    display_names = [LABEL_INDONESIA_MAP.get(c, c) for c in class_names]
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=display_names))

    # ── 8. Simpan plot confusion matrix ──
    print(f"\n[6/6] Menyimpan plot Confusion Matrix...")
    cm_plot_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(y_val, y_pred, class_names, save_path=cm_plot_path)

    # ── Laporan akhir ──
    print("\n" + "=" * 60)
    print("TRAINING SELESAI!")
    print("=" * 60)
    print(f"  Model SVM     : {model_path}")
    print(f"  Scaler        : {scaler_path}")
    print(f"  Class names   : {class_names_path}")
    print(f"  Confusion mat : {cm_plot_path}")
    print(f"\nLangkah selanjutnya: jalankan API dengan")
    print(f"  cd ../api && uvicorn main:app --reload --host 0.0.0.0 --port 8000")
    print("=" * 60)


if __name__ == "__main__":
    run_training()
