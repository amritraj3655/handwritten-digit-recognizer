import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.preprocess import ImageError, load_image, to_mnist


def draw_seven(size=(400, 400), at=(120, 80), height=220, ink=20, paper=240, mode="L"):
    image = Image.new(mode, size, paper)
    x, y = at
    width = int(height * 0.6)
    points = [(x, y), (x + width, y), (x + width // 3, y + height)]
    ImageDraw.Draw(image).line(points, fill=ink, width=max(3, height // 10), joint="curve")
    return image


def png(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def overlap(a, b):
    a, b = a > 100, b > 100
    return (a & b).sum() / (a | b).sum()


def assert_mnist_style(pixels):
    assert pixels.shape == (28, 28) and pixels.dtype == np.uint8
    assert pixels.max() == 255
    assert pixels[0].max() == 0 and pixels[-1].max() == 0
    rows, cols = np.indices(pixels.shape)
    assert abs((rows * pixels.astype(float)).sum() / pixels.sum() - 13.5) < 1.5
    assert abs((cols * pixels.astype(float)).sum() / pixels.sum() - 13.5) < 1.5


def test_dark_on_light_and_light_on_dark_match():
    dark_ink = to_mnist(draw_seven())
    light_ink = to_mnist(draw_seven(ink=235, paper=15))
    assert_mnist_style(dark_ink)
    assert_mnist_style(light_ink)
    assert overlap(dark_ink, light_ink) > 0.9


@pytest.mark.parametrize("at", [(10, 10), (250, 10), (10, 170), (250, 170)])
def test_off_centre_digit_is_centred(at):
    assert overlap(to_mnist(draw_seven(at=at)), to_mnist(draw_seven())) > 0.8


def test_small_digit_on_big_page():
    page = draw_seven(size=(1600, 1200), at=(1100, 700), height=110)
    pixels = to_mnist(page)
    assert_mnist_style(pixels)
    assert overlap(pixels, to_mnist(draw_seven())) > 0.7


def test_uneven_light_is_removed():
    page = np.asarray(draw_seven(), dtype=float) * np.linspace(0.45, 1, 400)[None, :]
    pixels = to_mnist(Image.fromarray(page.astype(np.uint8)))
    assert overlap(pixels, to_mnist(draw_seven())) > 0.8


@pytest.mark.parametrize("ink", [(0, 0, 0, 255), (255, 255, 255, 255)])
def test_transparent_png(ink):
    image = draw_seven(ink=ink, paper=(0, 0, 0, 0), mode="RGBA")
    pixels = to_mnist(load_image(png(image)))
    assert overlap(pixels, to_mnist(draw_seven())) > 0.8


def test_phone_rotation_is_applied():
    turned = draw_seven().rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to view"
    out = io.BytesIO()
    turned.save(out, "JPEG", exif=exif, quality=95)
    assert overlap(to_mnist(load_image(out.getvalue())), to_mnist(draw_seven())) > 0.8


def test_blank_images_are_rejected():
    noise = np.random.default_rng(0).normal(200, 4, (400, 400)).astype(np.uint8)
    for image in (Image.new("L", (400, 400), 255), Image.fromarray(noise)):
        with pytest.raises(ImageError, match="No digit"):
            to_mnist(image)


@pytest.mark.parametrize("size", [(1, 1), (3000, 2), (28, 28)])
def test_odd_sizes_do_not_crash(size):
    with pytest.raises(ImageError):
        to_mnist(Image.new("L", size, 255))
