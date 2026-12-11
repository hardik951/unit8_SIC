import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from preprocess import preprocess_image_v4        # was: from preprocess_v4 import ...

# MUST be the same list, in the same order, as CLASSES in Colab
CLASS_NAMES = ['Tshirts', 'Shirts', 'Jeans', 'Casual Shoes', 'Heels',
               'Flip Flops', 'Handbags', 'Backpacks', 'Watches', 'Sunglasses']

model = tf.keras.models.load_model('models/cnn_v4_color.keras')

image = Image.open(sys.argv[1])
x = preprocess_image_v4(image)

probs = model.predict(x, verbose=0)[0]
top3 = np.argsort(probs)[::-1][:3]

print(f"\nImage: {sys.argv[1]}")
for i in top3:
    print(f"  {CLASS_NAMES[i]:14s} {probs[i]*100:5.1f}%")