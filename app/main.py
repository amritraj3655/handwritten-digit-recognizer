"""Web server: serves the page and predicts the digit in an uploaded image."""
import base64
import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.preprocess import ImageError, load_image, to_mnist

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MODEL = ROOT.parent / "artifacts" / "digit_cnn.onnx"
MAX_BYTES = 5 * 1024 * 1024
SURE_ABOVE = 0.6

app = FastAPI(title="Handwritten digit recognizer")
session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


async def read_limited(request: Request) -> bytes:
    """Read the raw body, stopping as soon as it passes the limit.

    The image is sent as the body, not as a form, because form parsing writes
    larger files to disk. This way uploads stay in memory.
    """
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "That image is over 5 MB. Try a smaller one.")
    if not data:
        raise HTTPException(400, "No image was sent.")
    return bytes(data)


def recognise(data: bytes) -> dict:
    pixels = to_mnist(load_image(data))
    logits = session.run(None, {"image": pixels.astype(np.float32)[None, None]})[0][0]
    odds = np.exp(logits - logits.max())
    probabilities = odds / odds.sum()
    digit = int(probabilities.argmax())

    png = io.BytesIO()
    Image.fromarray(pixels).save(png, "PNG")
    return {
        "digit": digit,
        "confidence": float(probabilities[digit]),
        "sure": bool(probabilities[digit] >= SURE_ABOVE),
        "probabilities": [float(p) for p in probabilities],
        "model_input": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
    }


@app.post("/predict")
async def predict(request: Request) -> dict:
    data = await read_limited(request)
    try:
        return await run_in_threadpool(recognise, data)
    except ImageError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
