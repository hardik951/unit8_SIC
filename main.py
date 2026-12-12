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

from preprocess import (preprocess_rice, preprocess_rice_quality,
                        extract_grains, measure_grains)

VARIETY_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
QUALITY_NAMES = ['broken', 'full', 'mixed']   # same order as Colab class_names

MIN_GRAINS_FOR_MEASURE = 10     # fewer grains than this: % broken is not reliable
BROKEN_BELOW = 0.75             # a grain shorter than 75% of a whole grain is "broken"

# Grade thresholds on % broken: indicative only, change to suit your market
GRADES = [
    (5,   "A", "Premium"),
    (15,  "B", "Good"),
    (30,  "C", "Standard"),
    (101, "D", "Low"),
]
# used only when too few grains are measurable
GRADE_FROM_QUALITY_MODEL = {"full": "A", "mixed": "C", "broken": "D"}
GRADE_LABELS = {g[1]: g[2] for g in GRADES}

app = FastAPI(title="Rice Classifier")

# Allowed websites: local dev + your deployed frontend.
# On Render, set the environment variable FRONTEND_URL to your Vercel address,
# e.g. https://grainsight.vercel.app  (no trailing slash)
FRONTEND_URL = os.environ.get("FRONTEND_URL")
origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
if FRONTEND_URL:
    origins.append(FRONTEND_URL.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load both models ONCE at startup
variety_model = tf.keras.models.load_model('models/rice_variety_cnn.keras')
quality_model = tf.keras.models.load_model('models/rice_quality_cnn.keras')


def percent_broken(lengths):
    """% of grains shorter than 75% of a whole grain (None if too few grains)."""
    if len(lengths) < MIN_GRAINS_FOR_MEASURE:
        return None
    whole = np.percentile(lengths, 90)          # length of the longer, unbroken grains
    broken = sum(1 for l in lengths if l < BROKEN_BELOW * whole)
    return round(100.0 * broken / len(lengths), 1)


def grade_from_percent(pct):
    for limit, letter, label in GRADES:
        if pct <= limit:
            return letter, label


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

    # quality model: whole image
    q_probs = quality_model.predict(preprocess_rice_quality(image), verbose=0)[0]
    q_best = int(np.argmax(q_probs))

    # % broken from measured grain lengths -> grade
    lengths = measure_grains(image)
    pct = percent_broken(lengths)
    if pct is not None:
        letter, label = grade_from_percent(pct)
        grade_source = "measured"
    else:
        letter = GRADE_FROM_QUALITY_MODEL[QUALITY_NAMES[q_best]]
        label = GRADE_LABELS[letter]
        grade_source = "estimated"

    return {
        "variety": VARIETY_NAMES[v_best],
        "variety_confidence": round(float(v_probs[v_best]), 4),
        "variety_scores": {n: round(float(p), 4) for n, p in zip(VARIETY_NAMES, v_probs)},
        "grains_found": grains_found,
        "quality": QUALITY_NAMES[q_best],
        "quality_confidence": round(float(q_probs[q_best]), 4),
        "quality_scores": {n: round(float(p), 4) for n, p in zip(QUALITY_NAMES, q_probs)},
        "grade": letter,
        "grade_label": label,
        "grade_source": grade_source,
        "percent_broken": pct,
        "grains_measured": len(lengths),
        "low_confidence": bool(v_probs[v_best] < 0.6 or q_probs[q_best] < 0.6),
    }


# serves the built React app (after `npm run build`); must stay LAST
if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")