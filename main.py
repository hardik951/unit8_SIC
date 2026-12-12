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
                        extract_grains, crop_grains_for_quality)

VARIETY_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
QUALITY_NAMES = ['broken', 'full', 'mixed']   # same order as Colab class_names

# ---- sample verdict settings (starting values, change to suit) ----
MIN_GRAINS_FOR_VERDICT = 10   # fewer grains than this: result is flagged as a rough estimate
FULL_SHARE = 0.90             # this share of grains (or more) full   -> sample is "full"
BROKEN_SHARE = 0.90           # this share of grains (or more) broken -> sample is "broken"
KEEP_SCALE = True             # keep each grain's real size inside its frame (see notes)
QUALITY_BATCH = 32

# Grade thresholds on % broken: indicative only, change to suit your market
GRADES = [
    (5,   "A", "Premium"),
    (15,  "B", "Good"),
    (30,  "C", "Standard"),
    (101, "D", "Low"),
]
# used only when no individual grains could be found
GRADE_FROM_VERDICT = {"full": "A", "mixed": "C", "broken": "D"}
GRADE_LABELS = {g[1]: g[2] for g in GRADES}

app = FastAPI(title="Rice Classifier")

# Allowed websites: local dev + your deployed frontend (set FRONTEND_URL on Render)
FRONTEND_URL = os.environ.get("FRONTEND_URL")
origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
if FRONTEND_URL:
    origins.append(FRONTEND_URL.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https://grainsight[a-z0-9-]*-hardik951s-projects\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

# load both models ONCE at startup
variety_model = tf.keras.models.load_model('models/rice_variety_cnn.keras')
quality_model = tf.keras.models.load_model('models/rice_quality_cnn.keras')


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

    # ---------- variety: crop single grains, classify each, average ----------
    crops = extract_grains(image)
    grains_found = int(len(crops))
    if grains_found == 0:
        crops = preprocess_rice(image)       # fallback: whole image
    v_probs = variety_model.predict(crops, verbose=0).mean(axis=0)
    v_best = int(np.argmax(v_probs))

    # ---------- quality: judge every grain, then summarise ----------
    q_crops = crop_grains_for_quality(image, size=128, keep_scale=KEEP_SCALE)
    n_assessed = int(len(q_crops))

    if n_assessed > 0:
        g_probs = quality_model.predict(q_crops, batch_size=QUALITY_BATCH, verbose=0)
        g_pred = np.argmax(g_probs, axis=1)
        counts = np.bincount(g_pred, minlength=len(QUALITY_NAMES))
        shares = counts / n_assessed
        full_share = float(shares[QUALITY_NAMES.index('full')])
        broken_share = float(shares[QUALITY_NAMES.index('broken')])

        if full_share >= FULL_SHARE:
            verdict = 'full'
        elif broken_share >= BROKEN_SHARE:
            verdict = 'broken'
        else:
            verdict = 'mixed'

        certainty = float(g_probs.max(axis=1).mean())   # how sure the model is, per grain
        pct = round(100.0 * broken_share, 1)
    else:
        # no separate grains found: fall back to the whole photo
        q_probs = quality_model.predict(preprocess_rice_quality(image), verbose=0)[0]
        counts = np.zeros(len(QUALITY_NAMES), dtype=int)
        shares = q_probs
        verdict = QUALITY_NAMES[int(np.argmax(q_probs))]
        certainty = float(q_probs.max())
        pct = None

    # ---------- grade comes from the same counts ----------
    if pct is not None:
        letter, label = grade_from_percent(pct)
    else:
        letter = GRADE_FROM_VERDICT[verdict]
        label = GRADE_LABELS[letter]
    grade_source = "measured" if n_assessed >= MIN_GRAINS_FOR_VERDICT else "estimated"

    return {
        "variety": VARIETY_NAMES[v_best],
        "variety_confidence": round(float(v_probs[v_best]), 4),
        "variety_scores": {n: round(float(p), 4) for n, p in zip(VARIETY_NAMES, v_probs)},
        "grains_found": grains_found,
        # quality: one verdict for the whole sample
        "quality": verdict,
        "quality_confidence": round(certainty, 4),
        "quality_scores": {n: round(float(s), 4) for n, s in zip(QUALITY_NAMES, shares)},
        "grains_assessed": n_assessed,
        "grains_full": int(counts[QUALITY_NAMES.index('full')]),
        "grains_broken": int(counts[QUALITY_NAMES.index('broken')]),
        "grains_mixed": int(counts[QUALITY_NAMES.index('mixed')]),
        "grade": letter,
        "grade_label": label,
        "grade_source": grade_source,
        "percent_broken": pct,
        "grains_measured": n_assessed,
        "low_confidence": bool(v_probs[v_best] < 0.6 or certainty < 0.6),
    }


# serves the built React app (after `npm run build`); must stay LAST
if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")