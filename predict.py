import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from preprocess import preprocess_rice, preprocess_rice_quality, extract_grains

VARIETY_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
QUALITY_NAMES = ['broken', 'full', 'mixed']   # must match Colab class_names order

variety_model = tf.keras.models.load_model('models/rice_variety_cnn.keras')
quality_model = tf.keras.models.load_model('models/rice_quality_cnn.keras')

image = Image.open(sys.argv[1])

# --- variety: find single grains, classify each, average ---
crops = extract_grains(image)
print(f"\nImage: {sys.argv[1]}")
print(f"Grains found: {len(crops)}")
if len(crops) == 0:
    crops = preprocess_rice(image)          # fallback: whole image

v_probs = variety_model.predict(crops, verbose=0).mean(axis=0)
v_best = int(np.argmax(v_probs))

# save what the variety model actually saw, to check it
n = min(len(crops), 16)
sheet = np.concatenate(list(crops[:n].astype('uint8')), axis=1)
Image.fromarray(sheet).save('debug_grains.png')

# --- quality: whole image ---
q_probs = quality_model.predict(preprocess_rice_quality(image), verbose=0)[0]
q_best = int(np.argmax(q_probs))

print(f"\nVariety : {VARIETY_NAMES[v_best]}  ({v_probs[v_best]*100:.1f}%)")
for i in np.argsort(v_probs)[::-1][:3]:
    print(f"    {VARIETY_NAMES[i]:10s} {v_probs[i]*100:5.1f}%")

print(f"\nQuality : {QUALITY_NAMES[q_best]}  ({q_probs[q_best]*100:.1f}%)")
for i in np.argsort(q_probs)[::-1]:
    print(f"    {QUALITY_NAMES[i]:10s} {q_probs[i]*100:5.1f}%")

if v_probs[v_best] < 0.6 or q_probs[q_best] < 0.6:
    print("\nLow confidence: this photo may look different from the training data.")