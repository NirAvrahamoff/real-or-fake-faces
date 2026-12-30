"""Classify face images with the trained CNN.

Usage: python predict.py image1.jpg [image2.png ...]
"""
import argparse
import io
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path(__file__).parent / "models" / "real_or_fake_cnn.keras"
IMG = 180  # input size of the network


def load_image(path):
    """Center crop, resize to 256x256 and re-encode as JPEG, like the images in the dataset."""
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((256, 256), Image.LANCZOS)
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=95)
    pixels = tf.io.decode_image(buffer.getvalue(), channels=3, expand_animations=False)
    return tf.image.resize(pixels, (IMG, IMG)).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    model = keras.models.load_model(MODEL_PATH, compile=False)
    batch = np.stack([load_image(p) for p in args.images])
    for path, p in zip(args.images, model.predict(batch, verbose=0).ravel()):
        print(f"{path}: {'FAKE' if p > 0.5 else 'REAL'} (p_fake = {p:.3f})")


if __name__ == "__main__":
    main()
