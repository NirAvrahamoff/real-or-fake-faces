"""Evaluate the published model on all 20,000 test images, through the image loading of predict.py."""
import io
import sys
from pathlib import Path

import keras
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import MODEL_PATH, load_image

if __name__ == "__main__":
    model = keras.models.load_model(MODEL_PATH, compile=False)
    y, p = [], []
    for part in range(2):
        path = hf_hub_download("TheKernel01/140k-Real-and-Fake-Faces", f"data/test-{part:05d}-of-00002.parquet",
                               repo_type="dataset", local_dir="hf")
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["image", "label"]):
            images = [load_image(io.BytesIO(row["bytes"])) for row in batch["image"].to_pylist()]
            p.append(model.predict_on_batch(np.stack(images)).ravel())
            y += batch["label"].to_pylist()
    y, p = np.array(y), np.concatenate(p)
    hat = p > 0.5
    print(f"images {len(y)} | accuracy {accuracy_score(y, hat):.4f} | precision {precision_score(y, hat):.4f} "
          f"| recall {recall_score(y, hat):.4f} | AUC {roc_auc_score(y, p):.4f}")
