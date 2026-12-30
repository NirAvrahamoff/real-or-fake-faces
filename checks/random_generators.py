"""Measure the published model on random images of two generators it never saw (seed 42).

StyleGAN2: 1,200 random images. Stable Diffusion XL: 250 random images from each of the 8 files.
Writes the chosen images and their probabilities to results/random_generators.csv.
Downloads about 4 GB, one file at a time.
"""
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import MODEL_PATH, load_image

SG2 = "javi22/this-person-does-not-exist-10k"
SDXL = "bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces"


def score(model, images):
    return np.concatenate([model.predict_on_batch(np.stack([load_image(io.BytesIO(b)) for b in images[i:i + 250]])).ravel()
                           for i in range(0, len(images), 250)])


def fetch(name):
    for attempt in range(6):
        try:
            return Path(hf_hub_download(SG2, name, repo_type="dataset", local_dir="hf_sg2")).read_bytes()
        except Exception:
            time.sleep(60)   # the site limits the number of requests
    raise RuntimeError(f"could not download {name}")


if __name__ == "__main__":
    model = keras.models.load_model(MODEL_PATH, compile=False)
    parts = []
    rng = np.random.default_rng(42)
    names = sorted(f for f in HfApi().list_repo_files(SG2, repo_type="dataset") if f.endswith(".jpg"))
    names = sorted(rng.choice(names, 1200, replace=False))
    with ThreadPoolExecutor(3) as pool:
        images = list(pool.map(fetch, names))
    parts.append(pd.DataFrame(dict(source="StyleGAN2", image=names, p_fake=score(model, images))))

    for part in range(8):
        file = f"base_transforms/train-{part:05d}-of-00008.parquet"
        path = hf_hub_download(SDXL, file, repo_type="dataset", local_dir="hf_sdxl")
        column = pq.read_table(path, columns=["image"])["image"]
        rows = np.sort(rng.choice(len(column), 250, replace=False))
        images = [column[int(i)].as_py()["bytes"] for i in rows]
        parts.append(pd.DataFrame(dict(source="SDXL", image=[f"{file}#{i}" for i in rows], p_fake=score(model, images))))
        del column
        os.remove(path)
    df = pd.concat(parts)
    df.round(5).to_csv(ROOT / "results" / "random_generators.csv", index=False)
    for source, p in df.groupby("source").p_fake:
        share = (p > 0.5).mean()
        print(f"{source}: {len(p)} images, called fake {share:.4f} +- {1.96 * (share * (1 - share) / len(p)) ** 0.5:.4f}")
