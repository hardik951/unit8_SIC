import sys
import numpy as np
from PIL import Image
from preprocess import preprocess_image

image = Image.open(sys.argv[1])
x = preprocess_image(image)                         # (1, 28, 28, 1), values 0–1

arr = (x[0, :, :, 0] * 255).astype('uint8')         # back to a viewable 28×28 image
Image.fromarray(arr).resize((280, 280), Image.NEAREST).save('debug_view.png')

print("min/max:", x.min(), x.max(), " mean:", round(float(x.mean()), 3))
print("Saved debug_view.png — open it and compare to a Fashion-MNIST image")