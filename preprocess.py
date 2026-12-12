import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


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
    img = image.convert('RGB')
    img = img.resize((64, 64))
    arr = np.array(img).astype('float32') / 255.0
    return arr.reshape(1, 64, 64, 3)


# ───────────── Rice variety model (color 64×64) ─────────────
def preprocess_rice(image: Image.Image) -> np.ndarray:
    # NO /255 here: the rice model has a Rescaling(1/255) layer inside it
    img = image.convert('RGB')
    img = img.resize((64, 64), Image.BILINEAR)
    arr = np.array(img).astype('float32')
    return arr.reshape(1, 64, 64, 3)


# ───────────── Rice quality model (color 128×128) ─────────────
def preprocess_rice_quality(image: Image.Image) -> np.ndarray:
    # NO /255 here: the quality model has a Rescaling(1/255) layer inside it
    img = image.convert('RGB').resize((128, 128), Image.BILINEAR)
    return np.array(img).astype('float32').reshape(1, 128, 128, 3)


# ───────────── Grain finder: photo → single-grain crops for variety model ─────────────
def _otsu(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    wB, sumB, best, thr = 0, 0.0, 0.0, 0
    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += t * hist[t]
        mB, mF = sumB / wB, (sum_all - sumB) / wF
        var = wB * wF * (mB - mF) ** 2
        if var > best:
            best, thr = var, t
    return thr

# ───────────── Grain measurement: lengths of every grain, for % broken ─────────────
def measure_grains(image: Image.Image) -> list:
    """Return the length (in pixels) of every grain-sized blob in the photo."""
    gray = np.array(image.convert('L'))
    mask = gray > _otsu(gray)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:                      # background is the bright part -> flip
        mask = ~mask
    mask = ndimage.binary_fill_holes(mask)
    labels, n = ndimage.label(mask)
    if n == 0:
        return []

    areas = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    big = areas[areas > 30]
    if len(big) == 0:
        return []
    ref_area = np.percentile(big, 75)            # size of a typical whole grain

    lengths = []
    for lab, area in enumerate(areas, start=1):
        # skip specks, and clumps of touching grains
        if area < 0.15 * ref_area or area > 1.8 * ref_area:
            continue
        ys, xs = np.nonzero(labels == lab)
        cov = np.cov(np.stack([xs, ys]).astype('float64'))
        longest_var = np.linalg.eigvalsh(cov)[-1]        # variance along the long axis
        lengths.append(4 * np.sqrt(max(longest_var, 0)))  # length of the grain's long axis
    return lengths


def extract_grains(image: Image.Image, size: int = 64) -> np.ndarray:
    """Find single grains in a photo -> (N, 64, 64, 3) crops on black. No /255."""
    rgb = np.array(image.convert('RGB'))
    gray = np.array(image.convert('L'))

    # 1. Separate grains from background (Otsu threshold)
    mask = gray > _otsu(gray)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:                 # background is the bright part -> flip
        mask = ~mask
    mask = ndimage.binary_fill_holes(mask)

    # 2. Label each connected blob = one grain
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros((0, size, size, 3), dtype='float32')

    # 3. Keep blobs of normal grain size (drops specks and merged clumps)
    areas = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    med = np.median(areas[areas > 30]) if (areas > 30).any() else areas.max()
    keep = [i + 1 for i, a in enumerate(areas) if 0.4 * med <= a <= 1.8 * med]

    # 4. Crop each grain onto a black square, resize to 64×64
    slices = ndimage.find_objects(labels)
    crops = []
    for lab in keep:
        sl = slices[lab - 1]
        m = (labels[sl] == lab)[..., None]
        grain = (rgb[sl] * m).astype('uint8')       # everything else -> black
        h, w = grain.shape[:2]
        side = int(max(h, w) * 1.1)
        canvas = np.zeros((side, side, 3), dtype='uint8')
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = grain
        crop = Image.fromarray(canvas).resize((size, size), Image.BILINEAR)
        crops.append(np.array(crop).astype('float32'))

    if not crops:
        return np.zeros((0, size, size, 3), dtype='float32')
    return np.array(crops)

# ───────────── Quality: cut out every grain (whole or broken) for the quality model ─────────────
def crop_grains_for_quality(image: Image.Image, size: int = 128,
                            keep_scale: bool = True, max_grains: int = 300) -> np.ndarray:
    """Cut every grain out of the photo onto a black square.
    Returns (N, size, size, 3). No /255 (the model rescales inside)."""
    rgb = np.array(image.convert('RGB'))
    gray = np.array(image.convert('L'))

    mask = gray > _otsu(gray)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:                      # background is the bright part -> flip
        mask = ~mask
    mask = ndimage.binary_fill_holes(mask)

    empty = np.zeros((0, size, size, 3), dtype='float32')
    labels, n = ndimage.label(mask)
    if n == 0:
        return empty

    areas = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    big = areas[areas > 30]
    if len(big) == 0:
        return empty
    ref = np.percentile(big, 75)                 # size of a typical whole grain

    # keep small pieces too (broken grains), but drop specks and clumps
    keep = [i + 1 for i, a in enumerate(areas) if 0.12 * ref <= a <= 1.8 * ref]
    if not keep:
        return empty
    if len(keep) > max_grains:                   # spread the pick evenly
        pick = np.linspace(0, len(keep) - 1, max_grains).astype(int)
        keep = [keep[i] for i in pick]

    slices = ndimage.find_objects(labels)
    dims = [max(slices[l - 1][0].stop - slices[l - 1][0].start,
                slices[l - 1][1].stop - slices[l - 1][1].start) for l in keep]
    common = int(np.percentile(dims, 90) * 1.15)  # one shared frame size for all grains

    crops = []
    for lab in keep:
        sl = slices[lab - 1]
        m = (labels[sl] == lab)[..., None]
        grain = (rgb[sl] * m).astype('uint8')     # everything else -> black
        h, w = grain.shape[:2]
        # keep_scale=True: same frame for every grain, so a broken piece looks small
        side = max(common, int(max(h, w) * 1.05)) if keep_scale else int(max(h, w) * 1.1)
        canvas = np.zeros((side, side, 3), dtype='uint8')
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = grain
        crop = Image.fromarray(canvas).resize((size, size), Image.BILINEAR)
        crops.append(np.array(crop).astype('float32'))
    return np.array(crops)