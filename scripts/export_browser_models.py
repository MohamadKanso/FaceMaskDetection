#!/usr/bin/env python3
"""Export the coursework models into small, static browser artifacts.

The original CNN and MLP weights are preserved exactly. The coursework did not
retain deployable KNN/SVM joblib files, so those two browser artifacts are
reconstructed from the original notebook recipes and a compact bank of the
original training images. The generated files are consumed by docs/app.js.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import h5py
import joblib
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp" / "training_subset"
OUT = ROOT / "docs" / "models"
SAMPLES = ROOT / "docs" / "assets" / "samples"
CNN_EXTRACTED = ROOT / "tmp" / "original-models" / "cnn-extracted"


def load_training_bank() -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = list(csv.DictReader((SOURCE / "labels.csv").open()))
    images, labels, names = [], [], []
    for row in rows:
        path = SOURCE / row["filename"]
        image = Image.open(path).convert("RGB").resize((224, 224))
        images.append(np.asarray(image))
        labels.append(int(row["label"]))
        names.append(row["filename"])
    return np.asarray(images), np.asarray(labels, dtype=np.int32), names


def export_cnn() -> None:
    out = OUT / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((CNN_EXTRACTED / "config.json").read_text())
    h5_path = CNN_EXTRACTED / "model.weights.h5"
    specs = [
        ("conv2d_3/kernel", "_layer_checkpoint_dependencies/conv2d/vars/0"),
        ("conv2d_3/bias", "_layer_checkpoint_dependencies/conv2d/vars/1"),
        ("conv2d_4/kernel", "_layer_checkpoint_dependencies/conv2d_2/vars/0"),
        ("conv2d_4/bias", "_layer_checkpoint_dependencies/conv2d_2/vars/1"),
        ("conv2d_5/kernel", "_layer_checkpoint_dependencies/conv2d_4/vars/0"),
        ("conv2d_5/bias", "_layer_checkpoint_dependencies/conv2d_4/vars/1"),
        ("dense_2/kernel", "_layer_checkpoint_dependencies/dense/vars/0"),
        ("dense_2/bias", "_layer_checkpoint_dependencies/dense/vars/1"),
        ("dense_3/kernel", "_layer_checkpoint_dependencies/dense_2/vars/0"),
        ("dense_3/bias", "_layer_checkpoint_dependencies/dense_2/vars/1"),
    ]
    payload = bytearray()
    manifest = []
    with h5py.File(h5_path, "r") as handle:
        for name, source in specs:
            value = np.asarray(handle[source], dtype="<f4")
            payload.extend(value.tobytes(order="C"))
            manifest.append({"name": name, "shape": list(value.shape), "dtype": "float32"})

    shard_size = 4 * 1024 * 1024
    paths = []
    for index, start in enumerate(range(0, len(payload), shard_size), start=1):
        name = f"weights-{index:02d}.bin"
        (out / name).write_bytes(payload[start : start + shard_size])
        paths.append(name)

    model_json = {
        "format": "layers-model",
        "generatedBy": "Keras v2.12.0 coursework artifact",
        "convertedBy": "FaceMaskDetection browser exporter",
        "modelTopology": {
            "keras_version": "2.12.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": config["class_name"],
                "config": config["config"],
            },
        },
        "weightsManifest": [{"paths": paths, "weights": manifest}],
    }
    (out / "model.json").write_text(json.dumps(model_json, separators=(",", ":")))


def export_hog_models(images: np.ndarray, labels: np.ndarray, names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hog_mlp = np.asarray(
        [
            hog(
                image,
                orientations=8,
                pixels_per_cell=(16, 16),
                cells_per_block=(1, 1),
                channel_axis=2,
            )
            for image in images
        ],
        dtype=np.float32,
    )
    hog_classic = np.asarray(
        [
            hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(3, 3),
                channel_axis=2,
            )
            for image in images
        ],
        dtype=np.float32,
    )

    # The original notebook fitted StandardScaler before the MLP but saved only
    # the estimator. Rebuild the missing calibration from original train images.
    scaler = StandardScaler().fit(hog_mlp)
    mlp = joblib.load(ROOT / "Models" / "hog-mlp.joblib")
    parts, layers, offset = [], [], 0
    for index, (weights, bias) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        weights = np.asarray(weights, dtype="<f4")
        bias = np.asarray(bias, dtype="<f4")
        parts.extend([weights.ravel(), bias.ravel()])
        layers.append(
            {
                "index": index,
                "input": int(weights.shape[0]),
                "output": int(weights.shape[1]),
                "weightOffset": offset,
                "biasOffset": offset + weights.size,
            }
        )
        offset += weights.size + bias.size
    np.concatenate(parts).astype("<f4").tofile(OUT / "mlp.bin")
    mlp_meta = {
        "classes": [0, 1, 2],
        "features": int(hog_mlp.shape[1]),
        "layers": layers,
        "scalerMean": np.asarray(scaler.mean_, dtype=np.float32).tolist(),
        "scalerScale": np.asarray(scaler.scale_, dtype=np.float32).tolist(),
        "source": "Exact saved HOG-MLP weights; training scaler reconstructed from original images",
    }
    (OUT / "mlp.json").write_text(json.dumps(mlp_meta, separators=(",", ":")))

    # Quantized HOG bank for fast, zero-server KNN. The notebook used k=5.
    quant_scale = 512.0
    quantized = np.clip(np.rint(hog_classic * quant_scale), 0, 255).astype(np.uint8)
    quantized.tofile(OUT / "hog-bank.bin")
    bank_meta = {
        "count": int(len(labels)),
        "features": int(hog_classic.shape[1]),
        "labels": labels.tolist(),
        "names": names,
        "quantScale": quant_scale,
        "k": 5,
        "source": "Original HOG + KNN notebook recipe; compact original-training prototype bank",
    }
    (OUT / "hog-bank.json").write_text(json.dumps(bank_meta, separators=(",", ":")))

    # Rebuild the missing SVM artifact using the exact notebook parameters.
    svm = SVC(kernel="rbf", C=0.1, gamma=0.1).fit(hog_classic, labels)
    svm_meta = {
        "classes": svm.classes_.tolist(),
        "supportIndices": svm.support_.tolist(),
        "nSupport": svm.n_support_.tolist(),
        "dualCoef": np.asarray(svm.dual_coef_, dtype=np.float32).tolist(),
        "intercept": np.asarray(svm.intercept_, dtype=np.float32).tolist(),
        "gamma": 0.1,
        "source": "Reconstructed from the exact HOG + RBF SVM notebook recipe",
    }
    (OUT / "svm.json").write_text(json.dumps(svm_meta, separators=(",", ":")))

    report = {
        "prototypePredictions": {
            "knn": [],
            "svm": svm.predict(hog_classic).tolist(),
            "mlp": mlp.predict(scaler.transform(hog_mlp)).tolist(),
        }
    }
    (OUT / "export-check.json").write_text(json.dumps(report, indent=2))


def export_samples(names: list[str], labels: np.ndarray) -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    wanted = {0: "no-mask.jpeg", 1: "mask.jpeg", 2: "improper-mask.jpeg"}
    for label, target in wanted.items():
        index = int(np.flatnonzero(labels == label)[0])
        shutil.copy2(SOURCE / names[index], SAMPLES / target)


def main() -> None:
    images, labels, names = load_training_bank()
    export_cnn()
    export_hog_models(images, labels, names)
    export_samples(names, labels)
    print(f"Exported browser artifacts from {len(images)} original training images")


if __name__ == "__main__":
    main()
