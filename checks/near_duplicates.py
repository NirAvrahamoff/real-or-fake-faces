"""Look for test images that have an almost identical image in the training set.

Every image gets a 256-bit difference hash. A small distance between two hashes means
the pictures look almost the same, even when the files are different.
Downloads about 4 GB into hf/.
"""
import hashlib
import io
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "TheKernel01/140k-Real-and-Fake-Faces"
PARTS = {"train": 6, "validation": 2, "test": 2}


def fingerprint(data):
    im = Image.open(io.BytesIO(data))
    im.draft("L", (64, 64))
    gray = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return hashlib.md5(data).digest(), np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()


def read_split(split, pool):
    md5, dhash, labels = [], [], []
    for part in range(PARTS[split]):
        name = f"data/{split}-{part:05d}-of-{PARTS[split]:05d}.parquet"
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="hf")
        for batch in pq.ParquetFile(path).iter_batches(2000, columns=["image", "label"]):
            images = [row["bytes"] for row in batch["image"].to_pylist()]
            for a, b in pool.map(fingerprint, images, chunksize=100):
                md5.append(a)
                dhash.append(b)
            labels += batch["label"].to_pylist()
    bits = np.frombuffer(b"".join(dhash), np.uint8).reshape(-1, 32).view(np.uint64)
    return set(md5), bits, np.array(labels)


def nearest_distance(a, b):
    """For each row of a, the number of different bits to the closest row of b."""
    best = np.empty(len(a), int)
    for i in range(0, len(a), 200):
        dist = sum(np.bitwise_count(a[i:i + 200, w, None] ^ b[None, :, w]).astype(np.uint16) for w in range(4))
        best[i:i + 200] = dist.min(1)
    return best


if __name__ == "__main__":
    with Pool() as pool:
        data = {s: read_split(s, pool) for s in PARTS}
    for a, b in (("test", "train"), ("test", "validation"), ("validation", "train")):
        distance, labels = nearest_distance(data[a][1], data[b][1]), data[a][2]
        print(f"{a} vs {b}: identical files {len(data[a][0] & data[b][0])}", end="")
        for t in (10, 20, 30):
            real, fake = (100 * (distance[labels == c] <= t).mean() for c in (0, 1))
            print(f" | distance <= {t}: real {real:.1f}%, fake {fake:.1f}%", end="")
        print()
