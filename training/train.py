"""Train the CNN, keep the epoch with the best validation score, export to ONNX.

The test set is not touched here. Run evaluate.py for the test accuracy.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from download_data import load_mnist
from model import DigitCNN

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
SEED = 42


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random rotation (15 deg), scale (15%) and shift (2 px) for a whole batch."""
    n = len(x)
    angle = (torch.rand(n) * 2 - 1) * math.radians(15)
    scale = 1 + (torch.rand(n) * 2 - 1) * 0.15
    shift = (torch.rand(n, 2) * 2 - 1) * (2 / 14)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack(
        [
            torch.stack([cos, -sin, shift[:, 0]], dim=1),
            torch.stack([sin, cos, shift[:, 1]], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.no_grad()
def accuracy(model: DigitCNN, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    correct = sum(
        (model(xb).argmax(1) == yb).sum().item()
        for xb, yb in zip(x.split(1000), y.split(1000))
    )
    return correct / len(y)


def export(model: DigitCNN, sample: torch.Tensor) -> None:
    """Write the ONNX file and check it gives the same answers as PyTorch."""
    model.eval()
    path = ARTIFACTS / "digit_cnn.onnx"
    torch.onnx.export(
        model,
        (sample[:2],),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        external_data=False,
    )
    with torch.no_grad():
        expected = model(sample).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    print(f"ONNX matches PyTorch, {path.stat().st_size / 1024:.0f} KB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    ARTIFACTS.mkdir(exist_ok=True)

    data = load_mnist()
    x = torch.from_numpy(data["train_images"]).float().unsqueeze(1)
    y = torch.from_numpy(data["train_labels"]).long()
    order = torch.randperm(len(x))
    train_idx, val_idx = order[:55000], order[55000:]
    x_train, y_train, x_val, y_val = x[train_idx], y[train_idx], x[val_idx], y[val_idx]

    batch = 128
    steps = math.ceil(len(x_train) / batch)
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters())
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=4e-3, epochs=args.epochs, steps_per_epoch=steps
    )

    history, best_acc, best_state = [], 0.0, None
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for idx in torch.randperm(len(x_train)).split(batch):
            loss = F.cross_entropy(model(augment(x_train[idx])), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(idx)
        val_acc = accuracy(model, x_val, y_val)
        history.append(
            {"epoch": epoch, "train_loss": total / len(x_train), "val_accuracy": val_acc}
        )
        print(
            f"epoch {epoch}: loss {total / len(x_train):.4f}, "
            f"validation {val_acc:.2%}, {time.time() - start:.0f}s",
            flush=True,
        )
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    export(model, x_val[:256])
    (ARTIFACTS / "training.json").write_text(
        json.dumps({"seed": SEED, "best_val_accuracy": best_acc, "history": history}, indent=2)
    )


if __name__ == "__main__":
    main()
