"""Evaluate the published model on all 20,000 test images.

Each image is loaded twice: directly, as in training, and through load_image of predict.py.
Writes results/test_probabilities.csv, which near_duplicates.py uses.
"""
import io
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tensorflow as tf
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import IMG, MODEL_PATH, load_image


def load_as_in_training(data):
    return tf.image.resize(tf.io.decode_image(data, channels=3, expand_animations=False), (IMG, IMG)).numpy()


if __name__ == "__main__":
    model = keras.models.load_model(MODEL_PATH, compile=False)
    rows = []
    for part in range(2):
        path = hf_hub_download("TheKernel01/140k-Real-and-Fake-Faces", f"data/test-{part:05d}-of-00002.parquet",
                               repo_type="dataset", local_dir="hf")
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["image", "label"]):
            images = [row["bytes"] for row in batch["image"].to_pylist()]
            direct = model.predict_on_batch(np.stack([load_as_in_training(b) for b in images])).ravel()
            script = model.predict_on_batch(np.stack([load_image(io.BytesIO(b)) for b in images])).ravel()
            rows += zip(batch["label"].to_pylist(), direct, script)
    df = pd.DataFrame(rows, columns=["label", "p_training_loading", "p_predict_py"])
    df.round(5).to_csv(ROOT / "results" / "test_probabilities.csv", index_label="test_index")
    for col in df.columns[1:]:
        hat = df[col] > 0.5
        print(f"{col}: accuracy {accuracy_score(df.label, hat):.4f} | precision {precision_score(df.label, hat):.4f} "
              f"| recall {recall_score(df.label, hat):.4f} | AUC {roc_auc_score(df.label, df[col]):.4f}")
    print("different answers:", int(((df.p_training_loading > 0.5) != (df.p_predict_py > 0.5)).sum()))
