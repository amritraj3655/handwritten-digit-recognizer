"""Turn a photo or drawing of one digit into an MNIST-style 28x28 image.

MNIST digits are white on black, scaled to fit 20x20, then centred by mass in
28x28. The closer an upload gets to that, the better the model does.
"""
import io

import numpy as np
from PIL import Image, ImageFilter, ImageOps

WORK_SIZE = 256  # longest side while looking for the digit
MAX_PIXELS = 40_000_000
MIN_CONTRAST = 25  # out of 255; below this the image counts as blank
MIN_AREA = 12  # ink pixels at working size


class ImageError(ValueError):
    """The upload cannot be used. The message is shown to the user."""


NO_DIGIT = "No digit found. Try a clearer image with a dark pen on plain paper."


def load_image(data: bytes) -> Image.Image:
    """Decode the upload to upright greyscale."""
    try:
        image = Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP"))
        if image.width * image.height > MAX_PIXELS:
            raise ImageError("That image is too large. Use one under 40 megapixels.")
        image = ImageOps.exif_transpose(image)
        if image.has_transparency_data:
            image = _flatten(image.convert("RGBA"))
        return image.convert("L")
    except ImageError:
        raise
    except Exception as error:  # Pillow raises many types for damaged files
        raise ImageError("That file is not a readable PNG, JPEG or WebP image.") from error


def _flatten(image: Image.Image) -> Image.Image:
    """Put a transparent image on whichever background makes its ink visible."""
    grey = np.asarray(image.convert("L"), dtype=float)
    alpha = np.asarray(image.getchannel("A"), dtype=float)
    ink_level = (grey * alpha).sum() / max(alpha.sum(), 1)
    background = Image.new("RGBA", image.size, "black" if ink_level > 127 else "white")
    return Image.alpha_composite(background, image)


def to_mnist(image: Image.Image) -> np.ndarray:
    """Return the digit as a (28, 28) uint8 array, white on black."""
    ink, mask = _find_digit(image)
    top, bottom, left, right = _bounds(mask)

    # A small digit on a big page: zoom in and look again for more detail.
    if max(bottom - top, right - left) < 0.4 * max(mask.shape):
        scale = max(image.size) / max(mask.shape)
        margin = 0.5 * max(bottom - top, right - left)
        box = (
            max(0, int((left - margin) * scale)),
            max(0, int((top - margin) * scale)),
            min(image.width, int((right + margin) * scale)),
            min(image.height, int((bottom + margin) * scale)),
        )
        try:
            ink, mask = _find_digit(image.crop(box))
            top, bottom, left, right = _bounds(mask)
        except ImageError:
            pass  # keep the first result

    digit = np.where(mask, ink, 0)[top:bottom, left:right]
    digit = _thicken(digit, mask[top:bottom, left:right])
    return _centre(digit)


def _find_digit(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return ink strength (0-255) and a mask of the pixels in the digit."""
    scale = WORK_SIZE / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BOX)
    image = image.filter(ImageFilter.GaussianBlur(1))

    # The background fills most of the picture, so its level is the median. Ink
    # is on whichever side reaches further from it.
    grey = np.asarray(image, dtype=float)
    low, middle, high = np.percentile(grey, (0.5, 50, 99.5))
    if high - middle > middle - low:
        image = ImageOps.invert(image)
        grey = 255 - grey

    # Estimate the paper without the writing, then subtract it. This removes
    # shadows and uneven light.
    small = image.resize((64, 64), Image.Resampling.BOX)
    paper = small.filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.MinFilter(21))
    paper = paper.filter(ImageFilter.GaussianBlur(3)).resize(size, Image.Resampling.BICUBIC)
    ink = np.clip(np.asarray(paper, dtype=float) - grey, 0, 255)

    peak = ink.max()
    if peak < MIN_CONTRAST:
        raise ImageError(NO_DIGIT)
    threshold = np.clip(_otsu(ink), 0.25 * peak, 0.6 * peak)
    mask = _main_shapes(ink > threshold)
    return np.clip(ink / (0.8 * peak), 0, 1) * 255, mask


def _otsu(values: np.ndarray) -> float:
    """The threshold that best separates ink from paper."""
    counts, edges = np.histogram(values, bins=256, range=(0, 256))
    levels = edges[:-1]
    weight = np.cumsum(counts)
    total = np.cumsum(counts * levels)
    rest = weight[-1] - weight
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = total / weight - (total[-1] - total) / rest
        between = np.nan_to_num(weight * rest * gap**2)
    return float(levels[between.argmax()])


def _main_shapes(mask: np.ndarray) -> np.ndarray:
    """Keep the digit; drop specks and page edges."""
    height, width = mask.shape
    remaining = set(np.flatnonzero(mask).tolist())
    shapes = []  # (pixels, touches the image border)
    while remaining:
        start = remaining.pop()
        pixels, stack, at_border = [start], [start], False
        while stack:
            row, col = divmod(stack.pop(), width)
            at_border |= row in (0, height - 1) or col in (0, width - 1)
            for r in range(max(0, row - 1), min(height, row + 2)):
                for c in range(max(0, col - 1), min(width, col + 2)):
                    neighbour = r * width + c
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        pixels.append(neighbour)
                        stack.append(neighbour)
        shapes.append((pixels, at_border))

    largest = max((len(pixels) for pixels, _ in shapes), default=0)
    if largest < MIN_AREA:
        raise ImageError(NO_DIGIT)

    # Shapes cut off by the border are usually shadows or the table, unless
    # nothing of a similar size lies inside.
    inside = [s for s in shapes if not s[1] and len(s[0]) >= max(MIN_AREA, 0.2 * largest)]
    candidates = [s for s in shapes if not s[1]] if inside else shapes
    largest = max(len(pixels) for pixels, _ in candidates)

    kept = np.zeros(mask.size, dtype=bool)
    for pixels, _ in candidates:
        if len(pixels) >= 0.1 * largest:
            kept[pixels] = True
    return kept.reshape(mask.shape)


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _thicken(digit: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Widen thin pen strokes, which would fade away when shrunk to 20x20."""
    padded = np.pad(mask, 1)
    core = padded[1:-1, 1:-1]
    interior = (
        core & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    edge = max(1, int((core & ~interior).sum()))
    stroke = 2 * core.sum() / edge
    grow = round((0.1 * max(mask.shape) - stroke) / 2)
    if grow < 1:
        return digit
    image = Image.fromarray(np.pad(digit, grow).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.MaxFilter(2 * grow + 1)), dtype=float)


def _centre(digit: np.ndarray) -> np.ndarray:
    """Scale to fit 20x20 and put the centre of mass in the middle of 28x28."""
    height, width = digit.shape
    scale = 20 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = Image.fromarray(digit.astype(np.uint8)).resize(size, Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=float)
    pixels = pixels * (255 / max(pixels.max(), 1))

    rows, cols = np.indices(pixels.shape)
    total = max(pixels.sum(), 1)
    top = round(13.5 - (rows * pixels).sum() / total)
    left = round(13.5 - (cols * pixels).sum() / total)
    top = min(max(top, 0), 28 - pixels.shape[0])
    left = min(max(left, 0), 28 - pixels.shape[1])

    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[top : top + pixels.shape[0], left : left + pixels.shape[1]] = pixels.round()
    return canvas
