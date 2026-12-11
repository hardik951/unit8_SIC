import numpy as np
from PIL import Image, ImageOps


# ───────────── v3: Fashion-MNIST model (grayscale 28×28) ─────────────
def preprocess_image(image: Image.Image) -> np.ndarray:
    # 1. Color → grayscale (model trained on 1 channel)
    img = image.convert('L')

    # 2. Invert if background is light (Fashion-MNIST = light object on black)
    if np.array(img).mean() > 127:
        img = ImageOps.invert(img)

    # 3. Crop to the object — estimate background from the border pixels
    arr = np.array(img).astype('float32')
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg = np.median(border)
    mask = np.abs(arr - bg) > 40
    if mask.sum() > 0.01 * mask.size:
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        img = img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))

    # 4. Pad to square + 10% border
    side = int(max(img.size) * 1.1)
    img = ImageOps.pad(img, (side, side), color=0)

    # 5. Resize to 28×28
    img = img.resize((28, 28), Image.LANCZOS)

    # 6. Normalize + reshape
    arr = np.array(img).astype('float32') / 255.0
    return arr.reshape(1, 28, 28, 1)


# ───────────── v4: Product-images model (color 64×64) ─────────────
def preprocess_image_v4(image: Image.Image) -> np.ndarray:
    # Must match Colab training EXACTLY: RGB → resize 64×64 → /255
    img = image.convert('RGB')                         # keep color (3 channels)
    img = img.resize((64, 64))                         # direct resize, same as training
    arr = np.array(img).astype('float32') / 255.0      # normalize 0–1
    return arr.reshape(1, 64, 64, 3)                   # batch of 1