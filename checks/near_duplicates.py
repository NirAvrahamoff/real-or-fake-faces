"""Look for test images that have an almost identical image of the same class in the training set.

Every image gets a 256-bit difference hash. A small distance between two hashes means the pictures
look almost the same, even when the files are different. Real images are compared only with real
images and fakes only with fakes. The script also saves random pairs to look at by eye, and measures
how the model does on fakes with and without a match (run evaluate_predict.py first).
Downloads about 4 GB into hf/.
"""
import hashlib
import io
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = "TheKernel01/140k-Real-and-Fake-Faces"
PARTS = {"train": 6, "validation": 2, "test": 2}
CLASSES = ["real", "fake"]
MATCH = 30      # at most this many different bits: almost the same picture
NO_MATCH = 45   # more than this: no similar picture. Between the two it is unclear.


def files(split):
    for part in range(PARTS[split]):
        name = f"data/{split}-{part:05d}-of-{PARTS[split]:05d}.parquet"
        yield hf_hub_download(REPO, name, repo_type="dataset", local_dir="hf")


def fingerprint(data):
    im = Image.open(io.BytesIO(data))
    im.draft("L", (64, 64))
    gray = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return hashlib.md5(data).digest(), np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()


def read_split(split, pool):
    md5, dhash, labels = [], [], []
    for path in files(split):
        for batch in pq.ParquetFile(path).iter_batches(2000, columns=["image", "label"]):
            for a, b in pool.map(fingerprint, [r["bytes"] for r in batch["image"].to_pylist()], chunksize=100):
                md5.append(a)
                dhash.append(b)
            labels += batch["label"].to_pylist()
    return set(md5), np.frombuffer(b"".join(dhash), np.uint8).reshape(-1, 32).view(np.uint64), np.array(labels)


def nearest(a, b):
    """For each row of a: the number of different bits to the closest row of b, and which row it is."""
    best, index = np.empty(len(a), int), np.empty(len(a), int)
    for i in range(0, len(a), 200):
        dist = sum(np.bitwise_count(a[i:i + 200, w, None] ^ b[None, :, w]).astype(np.uint16) for w in range(4))
        best[i:i + 200], index[i:i + 200] = dist.min(1), dist.argmin(1)
    return best, index


def nearest_same_class(a, b):
    distance, index = np.empty(len(a[2]), int), np.empty(len(a[2]), int)
    for c in range(2):
        ia, ib = np.where(a[2] == c)[0], np.where(b[2] == c)[0]
        distance[ia], k = nearest(a[1][ia], b[1][ib])
        index[ia] = ib[k]
    return distance, index


def pick_images(split, wanted):
    wanted, out, start = set(int(i) for i in wanted), {}, 0
    for path in files(split):
        column = pq.read_table(path, columns=["image"])["image"]
        for i in wanted:
            if start <= i < start + len(column):
                out[i] = Image.open(io.BytesIO(column[i - start].as_py()["bytes"])).convert("RGB")
        start += len(column)
    return out


def save_pairs(chosen, distance, index, path, cols=6):
    test, train = pick_images("test", chosen), pick_images("train", index[chosen])
    fig, axes = plt.subplots(-(-len(chosen) // cols), cols, figsize=(cols * 2.6, -(-len(chosen) // cols) * 1.55))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, chosen):
        both = np.hstack([np.asarray(im.resize((128, 128))) for im in (test[i], train[index[i]])])
        ax.imshow(both)
        ax.set_title(f"distance {distance[i]}", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=110, pil_kwargs={"quality": 85})


if __name__ == "__main__":
    with Pool() as pool:
        data = {s: read_split(s, pool) for s in PARTS}
    rows = []
    for a, b in (("test", "train"), ("test", "validation"), ("validation", "train")):
        distance, index = nearest_same_class(data[a], data[b])
        for c, name in enumerate(CLASSES):
            d = distance[data[a][2] == c]
            rows.append(dict(images=a, compared_with=b, label=name, identical_files=len(data[a][0] & data[b][0]),
                             **{f"distance<={t}": (d <= t).mean() for t in (10, 20, MATCH, NO_MATCH)}))
        if (a, b) == ("test", "train"):
            main_distance, main_index = distance, index
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "near_duplicates.csv", index=False)
    print(table.to_string(), "\n")

    fake = data["test"][2] == 1
    matched, unmatched = fake & (main_distance <= MATCH), fake & (main_distance > NO_MATCH)
    rng = np.random.default_rng(42)
    save_pairs(np.concatenate([rng.choice(np.where(fake & (main_distance > lo) & (main_distance <= hi))[0], 12, replace=False)
                               for lo, hi in ((-1, 20), (20, MATCH))]),
               main_distance, main_index, ROOT / "figures" / "near_duplicates.jpg")

    df = pd.read_csv(ROOT / "results" / "test_probabilities.csv")
    assert (df.label.to_numpy() == data["test"][2]).all()
    said_fake = (df.p_training_loading > 0.5).to_numpy()
    real_ok = 1 - said_fake[~fake].mean()
    effect = pd.DataFrame([dict(fakes=n, count=int(s.sum()), caught=said_fake[s].mean(),
                                balanced_accuracy=(said_fake[s].mean() + real_ok) / 2)
                           for n, s in (("all", fake), ("with a match", matched), ("without a match", unmatched))])
    effect.round(4).to_csv(ROOT / "results" / "near_duplicates_effect.csv", index=False)
    print(effect.round(4).to_string())
