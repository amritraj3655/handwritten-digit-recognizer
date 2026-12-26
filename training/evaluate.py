"""Measure the exported ONNX model on the MNIST test set.

Also re-renders test digits as large dark-on-light "photos" and sends them
through the real /predict endpoint, to check that image cleanup does not
throw accuracy away.
"""
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

from download_data import load_mnist

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
PIPELINE_SAMPLES = 1000


def confusion_matrix(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def fake_photo(digit: np.ndarray, rng: np.random.Generator) -> bytes:
    """Dark ink on unevenly lit, noisy paper, with the digit off centre."""
    ink = Image.fromarray(digit).resize((300, 300), Image.Resampling.BICUBIC)
    page = np.zeros((480, 640))
    top, left = rng.integers(0, 180), rng.integers(0, 340)
    page[top : top + 300, left : left + 300] = np.asarray(ink) / 255
    light = np.linspace(rng.uniform(150, 200), rng.uniform(210, 245), 640)[None, :]
    photo = light * (1 - 0.75 * page) + rng.normal(0, 4, page.shape)
    out = io.BytesIO()
    Image.fromarray(photo.clip(0, 255).astype(np.uint8)).save(out, "JPEG", quality=85)
    return out.getvalue()


def pipeline_check(images: np.ndarray, labels: np.ndarray, direct: np.ndarray) -> dict:
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(images), PIPELINE_SAMPLES, replace=False)
    correct = rejected = 0
    for i in chosen:
        response = client.post("/predict", content=fake_photo(images[i], rng))
        if response.status_code != 200:
            rejected += 1
        else:
            correct += response.json()["digit"] == labels[i]
    return {
        "samples": PIPELINE_SAMPLES,
        "accuracy": correct / PIPELINE_SAMPLES,
        "rejected": rejected,
        "raw_accuracy_same_digits": float((direct[chosen] == labels[chosen]).mean()),
    }


def plot(matrix: np.ndarray, accuracy: float) -> None:
    """Heatmap of row percentages, one hue from light to dark, counts in cells."""
    share = matrix / matrix.sum(1, keepdims=True)
    errors = np.where(np.eye(10, dtype=bool), 0, share)
    # Mistakes are rare, so the colour scale covers mistakes only; the
    # diagonal (correct answers) stays neutral.
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(np.ma.masked_where(np.eye(10, dtype=bool), errors), cmap="Blues", vmin=0)
    top = errors.max() or 1
    for row in range(10):
        for col in range(10):
            if matrix[row, col]:
                dark = row != col and errors[row, col] > 0.6 * top
                ax.text(col, row, matrix[row, col], ha="center", va="center",
                        color="white" if dark else "#222222", fontsize=9)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticks(np.arange(-0.5, 10), minor=True)
    ax.set_yticks(np.arange(-0.5, 10), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("Actual digit")
    ax.set_title(f"Test accuracy {accuracy:.2%}. Darker blue = more frequent mistake")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion_matrix.png", dpi=130)


def main() -> None:
    data = load_mnist()
    images, labels = data["test_images"], data["test_labels"]
    session = ort.InferenceSession(
        str(ARTIFACTS / "digit_cnn.onnx"), providers=["CPUExecutionProvider"]
    )
    logits = [
        session.run(None, {"image": batch.astype(np.float32)[:, None]})[0]
        for batch in np.split(images, 10)
    ]
    predicted = np.concatenate(logits).argmax(1)

    matrix = confusion_matrix(labels, predicted)
    accuracy = float((predicted == labels).mean())
    mistakes = [
        {"actual": a, "predicted": p, "count": int(matrix[a, p])}
        for a in range(10)
        for p in range(10)
        if a != p and matrix[a, p]
    ]
    mistakes.sort(key=lambda m: -m["count"])
    metrics = {
        "test_accuracy": accuracy,
        "test_errors": int((predicted != labels).sum()),
        "per_digit_accuracy": {
            str(d): round(float(matrix[d, d] / matrix[d].sum()), 4) for d in range(10)
        },
        "most_confused": mistakes[:5],
        "simulated_photos": pipeline_check(images, labels, predicted),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(matrix, accuracy)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
