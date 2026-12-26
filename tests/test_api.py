import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MAX_BYTES, app
from tests.test_preprocess import draw_seven, png

client = TestClient(app)


@pytest.mark.parametrize("kind", ["PNG", "JPEG", "WEBP"])
def test_predicts_seven(kind):
    out = io.BytesIO()
    draw_seven().save(out, kind)
    response = client.post("/predict", content=out.getvalue())
    assert response.status_code == 200
    body = response.json()
    assert body["digit"] == 7
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1, abs=1e-4)
    assert body["confidence"] == max(body["probabilities"])
    assert body["model_input"].startswith("data:image/png;base64,")


def test_blank_image():
    response = client.post("/predict", content=png(Image.new("L", (300, 300), 255)))
    assert response.status_code == 422
    assert "No digit" in response.json()["detail"]


@pytest.mark.parametrize("data", [b"hello", b"\x89PNG\r\n\x1a\nbroken", b"GIF89a"])
def test_wrong_or_damaged_file(data):
    response = client.post("/predict", content=data)
    assert response.status_code == 422
    assert "PNG, JPEG or WebP" in response.json()["detail"]


def test_truncated_png():
    data = png(draw_seven())
    assert client.post("/predict", content=data[: len(data) // 2]).status_code == 422


def test_empty_and_oversized():
    assert client.post("/predict", content=b"").status_code == 400
    assert client.post("/predict", content=b"0" * (MAX_BYTES + 1)).status_code == 413


def test_too_many_pixels():
    data = png(Image.new("1", (8000, 6000), 1))
    response = client.post("/predict", content=data)
    assert response.status_code == 422
    assert "too large" in response.json()["detail"]


def test_page_and_health():
    assert client.get("/health").json() == {"status": "ok"}
    assert "digit" in client.get("/").text.lower()
    for name in ("style.css", "app.js"):
        assert client.get(f"/static/{name}").status_code == 200
