from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = YOLO("best.pt")
MAX_SIZE = 5 * 1024 * 1024  # 5MB

LABELS = {
    "donate": "صالح للتبرع",
    "biogas": "تحول حيوي",
}

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(400, "صيغة الصورة غير مدعومة")
    data = await file.read()
    if len(data) > MAX_SIZE:
        raise HTTPException(413, "الصورة كبيرة جدًا")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "الملف تالف أو ليس صورة")

    r = model(img)[0]
    probs = r.probs
    key = r.names[int(probs.top1)]
    confidence = round(float(probs.top1conf), 3)

    return {
        "success": True,
        "category": key,
        "category_ar": LABELS.get(key, key),
        "confidence": confidence,
        "all": {r.names[i]: round(float(p), 3)
                for i, p in enumerate(probs.data.tolist())},
        "note": "تقييم مبدئي، القرار النهائي لمراجعة بشرية"
    }