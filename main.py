import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import io
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from preprocess import preprocess_rice, preprocess_rice_quality, extract_grains

VARIETY_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
QUALITY_NAMES = ['broken', 'full', 'mixed']   # same order as Colab class_names

app = FastAPI(title="Rice Classifier")

# allow the React dev server (Vite, port 5173) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# load both models ONCE at startup, not on every request
variety_model = tf.keras.models.load_model('models/rice_variety_cnn.keras')
quality_model = tf.keras.models.load_model('models/rice_quality_cnn.keras')


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(file.file.read()))
        image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Not a valid image file")

    # variety: crop single grains, classify each, average
    crops = extract_grains(image)
    grains_found = int(len(crops))
    if grains_found == 0:
        crops = preprocess_rice(image)       # fallback: whole image
    v_probs = variety_model.predict(crops, verbose=0).mean(axis=0)
    v_best = int(np.argmax(v_probs))

    # quality: whole image
    q_probs = quality_model.predict(preprocess_rice_quality(image), verbose=0)[0]
    q_best = int(np.argmax(q_probs))

    return {
        "variety": VARIETY_NAMES[v_best],
        "variety_confidence": round(float(v_probs[v_best]), 4),
        "variety_scores": {n: round(float(p), 4) for n, p in zip(VARIETY_NAMES, v_probs)},
        "grains_found": grains_found,
        "quality": QUALITY_NAMES[q_best],
        "quality_confidence": round(float(q_probs[q_best]), 4),
        "quality_scores": {n: round(float(p), 4) for n, p in zip(QUALITY_NAMES, q_probs)},
        "low_confidence": bool(v_probs[v_best] < 0.6 or q_probs[q_best] < 0.6),
    }


# Optional: after `npm run build`, FastAPI can serve the React app itself.
# Must stay LAST, so it doesn't override the routes above.
if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")