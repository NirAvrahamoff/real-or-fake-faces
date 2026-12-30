"""Quick checks of predict.py. Run from the repository root: python -m pytest"""
import sys
from pathlib import Path

import keras
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import MODEL_PATH, load_image


@pytest.fixture(scope="module")
def model():
    return keras.models.load_model(MODEL_PATH, compile=False)


@pytest.mark.parametrize("size,mode", [((256, 256), "RGB"), ((640, 480), "RGB"), ((90, 200), "L"), ((300, 300), "RGBA")])
def test_any_size_and_mode_gives_a_probability(model, tmp_path, size, mode):
    path = tmp_path / "image.png"
    Image.effect_noise(size, 50).convert(mode).save(path)
    x = load_image(path)
    assert x.shape == (180, 180, 3)
    assert 0 <= x.min() and x.max() <= 255
    assert 0 <= float(model.predict(x[None], verbose=0)[0, 0]) <= 1


def test_same_image_alone_or_in_a_batch(model):
    x = np.stack([load_image(ROOT / "notebooks" / n) for n in ("quiz_a.png", "quiz_b.png")])
    together = model.predict(x, verbose=0).ravel()
    alone = [model.predict(x[i:i + 1], verbose=0)[0, 0] for i in range(2)]
    np.testing.assert_allclose(together, alone, atol=1e-3)


@pytest.mark.parametrize("name,expected", [("quiz_a.png", 0.0), ("quiz_b.png", 0.0)])
def test_known_images(model, name, expected):
    """quiz_b is a fake that the model misses, so 0 is the known (wrong) answer for it."""
    p = float(model.predict(load_image(ROOT / "notebooks" / name)[None], verbose=0)[0, 0])
    assert p == pytest.approx(expected, abs=0.02)
