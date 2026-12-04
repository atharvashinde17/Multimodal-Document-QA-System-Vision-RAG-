"""OpenCV clean-up of page images before the vision model reads them."""
import cv2
import numpy as np
from PIL import Image

from . import config


def remove_shadows_and_boost_contrast(image: Image.Image) -> Image.Image:
    """Grayscale page with uneven lighting removed (background division) and local contrast boosted (CLAHE)."""
    gray = np.array(image.convert("L"))
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    flattened = 255 - cv2.absdiff(gray, background)
    normalised = cv2.normalize(flattened, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalised)
    return Image.fromarray(enhanced)


def limit_size(image: Image.Image, max_side: int = config.MAX_IMAGE_SIDE) -> Image.Image:
    """Downscales so that the longest side is at most max_side (keeps the model fast on small GPUs)."""
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


def prepare_for_model(image: Image.Image) -> Image.Image:
    image = limit_size(image.convert("RGB"))
    return remove_shadows_and_boost_contrast(image) if config.ENHANCE_IMAGES else image
