from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Dict
from predict import predict_image, load_artifacts

# ==============================================================================
# INISIALISASI APLIKASI FASTAPI
# ==============================================================================
app = FastAPI(
    title="API Diagnosis Penyakit Daun Padi",
    description=(
        "API untuk mengklasifikasikan penyakit daun tanaman padi dari gambar "
        "menggunakan model SVM (Support Vector Machine) dengan ekstraksi fitur HOG. "
        "Kelas yang dapat dideteksi: "
        "Healthy (Sehat), Hawar_Daun (Hawar Daun Bakteri), Blast (Blas), Tungro."
    ),
    version="1.0.0",
)


# ==============================================================================
# EVENT: LOAD MODEL SAAT STARTUP
# ==============================================================================
@app.on_event("startup")
def startup_event():
    """Memuat model SVM, scaler, dan class_names saat server pertama kali dijalankan."""
    try:
        load_artifacts()
        print("Model SVM berhasil dimuat. API siap menerima request.")
    except FileNotFoundError as e:
        print(f"[PERINGATAN] {e}")
        print("Endpoint /predict tidak akan berfungsi sampai model tersedia.")


# ==============================================================================
# SCHEMA RESPONSE (Pydantic)
# ==============================================================================
class DiagnosisResponse(BaseModel):
    status: str
    predicted_class: str
    predicted_class_id: int
    label_indonesia: str
    confidence: float
    all_scores: Dict[str, float]
    disease_info: str
    solution: str
    message: str


# ==============================================================================
# ENDPOINTS
# ==============================================================================
@app.get("/", tags=["Info"])
def read_root():
    """Endpoint health check dan informasi dasar API."""
    return {
        "message": "Selamat datang di API Diagnosis Penyakit Daun Padi.",
        "model": "SVM (Support Vector Machine) + HOG Features",
        "kelas": ["Healthy", "Hawar_Daun", "Blast", "Tungro"],
        "info": "Gunakan endpoint POST /predict untuk mendiagnosis penyakit dari gambar daun padi.",
        "docs": "Buka /docs untuk dokumentasi interaktif Swagger UI.",
    }


@app.post("/predict", response_model=DiagnosisResponse, tags=["Prediksi"])
async def predict_endpoint(file: UploadFile = File(...)):
    """
    Menerima upload gambar daun padi dan mengembalikan hasil prediksi penyakit.

    - **file**: File gambar dalam format JPG, JPEG, atau PNG.

    Contoh respons sukses:
    ```json
    {
        "status": "success",
        "predicted_class": "Blast",
        "predicted_class_id": 1,
        "label_indonesia": "Blas",
        "confidence": 87.43,
        "all_scores": { "Blast": 87.43, "Hawar_Daun": 6.12, "Healthy": 4.21, "Tungro": 2.24 },
        "disease_info": "Blas disebabkan oleh jamur Magnaporthe oryzae...",
        "message": "Daun padi terdeteksi mengidap penyakit Blas dengan tingkat kepercayaan 87.43%."
    }
    ```
    """
    # Validasi tipe file
    allowed_content_types = {'image/jpeg', 'image/jpg', 'image/png'}
    if file.content_type not in allowed_content_types:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Tipe file tidak didukung: '{file.content_type}'. "
                f"Gunakan format JPG atau PNG."
            ),
        )

    try:
        # Baca bytes dari file yang di-upload
        image_bytes = await file.read()

        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="File gambar kosong.")

        # Lakukan prediksi
        result = predict_image(image_bytes)

        predicted_class = result['predicted_class']
        label_id = result['label_indonesia']
        confidence = result['confidence']

        # Buat pesan hasil diagnosis
        if predicted_class == 'Healthy':
            message = (
                f"Daun padi terdeteksi dalam kondisi SEHAT "
                f"dengan tingkat kepercayaan {confidence:.2f}%."
            )
        else:
            message = (
                f"Daun padi terdeteksi mengidap penyakit '{label_id}' "
                f"dengan tingkat kepercayaan {confidence:.2f}%."
            )

        return DiagnosisResponse(
            status="success",
            predicted_class=predicted_class,
            predicted_class_id=result['predicted_class_id'],
            label_indonesia=label_id,
            confidence=confidence,
            all_scores=result['all_scores'],
            disease_info=result['disease_info'],
            solution=result['solution'],
            message=message,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Terjadi kesalahan saat memproses gambar: {str(e)}",
        )
