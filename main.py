import pandas as pd
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from catboost import CatBoostRegressor

# =========================================================
# 1. UYGULAMA AYARLARI VE DOSYA YOLLARI
# =========================================================

app = FastAPI(
    title="HbA1c Prediction API (v3 - CatBoost)",
    version="3.0",
    description="5 kritik özellik ile çalışan Yüksek Performanslı CatBoost Modeli."
)

# Dosya isimleri son eğitim loguna göre güncellendi
MODEL_PATH = "hba1chigh_finalv3.cbm"
COLUMNS_PATH = "hba1chigh_finalv3_columns.json"

model = None
model_columns = []

# =========================================================
# 2. MODEL YÜKLEME (SERVER BAŞLANGICI)
# =========================================================

try:
    # CatBoost modelini yükle
    model = CatBoostRegressor()
    model.load_model(MODEL_PATH)
    print(f"✅ Model ({MODEL_PATH}) başarıyla yüklendi.")

    # Sütun sırasını yükle
    with open(COLUMNS_PATH, "r") as f:
        model_columns = json.load(f)
    
    # JSON içinde hedef değişken 'hba1c' varsa onu listeden çıkarıyoruz
    if 'hba1c' in model_columns:
        model_columns.remove('hba1c')
        
    print(f"✅ Sütun bilgisi yüklendi. Beklenen özellikler: {model_columns}")

except Exception as e:
    print(f"❌ KRİTİK HATA: Model dosyaları yüklenemedi.\nDetay: {e}")
    # Hata olsa bile API açılır ama tahmin yapmaz

# =========================================================
# 3. YARDIMCI FONKSİYONLAR
# =========================================================

def risk_level(hba1c_value: float) -> int:
    if hba1c_value < 5.7:
        return 0
    elif 5.7 <= hba1c_value < 6.5:
        return 1
    else:
        return 2

def risk_level_str(code: int) -> str:
    return {
        0: "Normal",
        1: "Prediyabet",
        2: "Diyabet"
    }.get(code, "Bilinmiyor")

# =========================================================
# 4. VERİ MODELİ (SADECE 5 ÖZELLİK)
# =========================================================

class PatientData(BaseModel):
    glucose_postprandial: int  # Tokluk Kan Şekeri (mg/dL)
    glucose_fasting: int       # Açlık Kan Şekeri (mg/dL)
    bmi: float                 # Vücut Kitle İndeksi
    heart_rate: int            # Nabız (bpm)
    age: int                   # Yaş

    class Config:
        json_schema_extra = {
            "example": {
                "glucose_postprandial": 200,
                "glucose_fasting": 126,
                "bmi": 29.5,
                "heart_rate": 75,
                "age": 52
            }
        }

# =========================================================
# 5. API ENDPOINTS
# =========================================================

@app.get("/")
def home():
    return {
        "message": "HbA1c CatBoost Tahmin Servisi (v3) Çalışıyor",
        "model_status": "Loaded" if model else "Failed",
        "required_features": model_columns,
        "docs_url": "/docs"
    }

@app.post("/hba1cestimation")
def hba1c_estimation(data: PatientData):
    if not model:
        raise HTTPException(status_code=500, detail="Model sunucuda yüklü değil.")

    try:
        # 1. Gelen veriyi Sözlük -> DataFrame'e çevir
        input_data = data.dict()
        df = pd.DataFrame([input_data])

        # 2. Sütun sırasının eğitimdeki ile birebir aynı olduğundan emin ol
        # (Eksik sütun varsa hata verir, fazla varsa atar)
        df = df[model_columns]

        # 3. Tahmin Yap (CatBoost ham veriyi sever, Scaling yapmıyoruz)
        hba1c_pred = float(model.predict(df)[0])
        hba1c_pred = round(hba1c_pred, 2)

        # 4. Risk Analizi
        risk_code = risk_level(hba1c_pred)
        risk_text = risk_level_str(risk_code)

        return {
            "prediction_hba1c": hba1c_pred,
            "risk_code": risk_code,
            "risk_level": risk_text,
            "timestamp": datetime.now().isoformat(),
            "model_version": "v3_catboost_5_features"
        }

    except KeyError as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Veri hatası: Sütun eşleşmedi -> {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Tahmin hatası: {str(e)}"
        )
    

if __name__ == "__main__":
    import uvicorn
    print("🚀 Server 8002 portunda başlatılıyor...")
    uvicorn.run(app, host="0.0.0.0", port=8002)