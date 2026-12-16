"""Everything between a photo and a count. There is no Flask code in this file.

The network is split into two ONNX files. features.onnx is the VGG-16 part and needs a lot of
memory, so the photo goes through it in horizontal strips. The strips overlap, so the answer is
the same as running the whole photo at once. density.onnx then makes the density map in one go.
"""
import io
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_DIR = Path(__file__).resolve().parent / "model_files"
PHOTO_TYPES = ("JPEG", "PNG", "WEBP")
SMALLEST_SIDE = 128
MOST_PIXELS = 60_000_000
STRIP = 128    # rows of the photo handled at a time
OVERLAP = 48   # extra rows above and below; the VGG part only looks 42 rows away
ZONE_ROWS, ZONE_COLUMNS = 3, 4


class PhotoError(ValueError):
    """The upload cannot be used. The text is shown to the user."""


@dataclass
class Estimate:
    count: float        # sum of the density map
    low: int            # likely range, from the validation errors
    high: int
    zones: list         # people in each part of the photo, 3 rows of 4
    density: np.ndarray
    unusual: bool       # more people than in any training photo


def open_photo(data):
    """Check the uploaded bytes and return an RGB photo."""
    if not data:
        raise PhotoError("That file is empty. Choose a different photo.")
    try:
        with Image.open(io.BytesIO(data), formats=PHOTO_TYPES) as image:
            if image.width * image.height > MOST_PIXELS:
                raise PhotoError("That photo has too many pixels. Use one under 60 megapixels.")
            if min(image.size) < SMALLEST_SIDE:
                raise PhotoError(f"That photo is only {image.width} x {image.height} pixels. "
                                 f"Each side needs at least {SMALLEST_SIDE}.")
            image.draft("RGB", (1024, 1024))  # big JPEGs are opened at a smaller size to save memory
            return ImageOps.exif_transpose(image).convert("RGB")
    except PhotoError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise PhotoError("That file could not be read as a photo. Use a JPG, PNG or WebP file.") from None


class CrowdModel:
    def __init__(self, folder=MODEL_DIR):
        folder = Path(folder)
        self.settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        self.mean = np.array(self.settings["mean"], dtype=np.float32)
        self.std = np.array(self.settings["std"], dtype=np.float32)
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False  # give memory back after every photo
        options.enable_mem_pattern = False
        options.intra_op_num_threads = int(os.environ.get("MODEL_THREADS", 0))  # 0 means use every core
        self.features = ort.InferenceSession(str(folder / "features.onnx"), options, ["CPUExecutionProvider"])
        self.density = ort.InferenceSession(str(folder / "density.onnx"), options, ["CPUExecutionProvider"])
        self.lock = threading.Lock()  # one photo at a time, so two visitors cannot use up the memory

    def fit_size(self, photo):
        """Training photos were 1024 pixels wide, so bigger photos are made smaller."""
        longest, limit = max(photo.size), self.settings["max_side"]
        if longest <= limit:
            return photo
        size = [max(8, round(side * limit / longest)) for side in photo.size]
        return photo.resize(size, Image.Resampling.LANCZOS)

    def to_numbers(self, photo):
        """The same steps as record_to_tensors in the notebook."""
        pixels = np.asarray(photo, dtype=np.float32) / 255.0
        height, width = pixels.shape[:2]
        stride = self.settings["stride"]
        pixels = np.pad(pixels, ((0, -height % stride), (0, -width % stride), (0, 0)), mode="reflect")
        return ((pixels - self.mean) / self.std).transpose(2, 0, 1)[None]

    def density_map(self, numbers):
        height, stride = numbers.shape[2], self.settings["stride"]
        parts = []
        for top in range(0, height, STRIP):
            bottom = min(top + STRIP, height)
            start, end = max(0, top - OVERLAP), min(height, bottom + OVERLAP)
            strip = self.features.run(None, {"photo": numbers[:, :, start:end]})[0]
            parts.append(strip[:, :, (top - start) // stride:(bottom - start) // stride])
        return self.density.run(None, {"features": np.concatenate(parts, axis=2)})[0][0, 0]

    def count(self, photo):
        photo = self.fit_size(photo)
        with self.lock:
            density = self.density_map(self.to_numbers(photo))
        total = float(density.sum(dtype=np.float64))
        spread = self.settings["range_factor"] * math.sqrt(max(total, 1.0))
        zones = [[float(part.sum(dtype=np.float64)) for part in np.array_split(row, ZONE_COLUMNS, axis=1)]
                 for row in np.array_split(density, ZONE_ROWS, axis=0)]
        return Estimate(
            count=total,
            low=max(0, math.floor(total - spread)),
            high=math.ceil(total + spread),
            zones=zones,
            density=density,
            unusual=total > self.settings["largest_train_count"],
        )


def heat_map(photo, density):
    """Colour the photo where the model found people: yellow for a few, red for many."""
    small = np.sqrt(density / max(float(density.max()), 1e-6))
    layer = Image.fromarray((small * 255).astype(np.uint8)).resize(photo.size, Image.Resampling.BICUBIC)
    strength = np.asarray(layer, dtype=np.float32)[..., None] / 255.0
    colour = np.array([255, 214, 0], np.float32) * (1 - strength) + np.array([200, 16, 46], np.float32) * strength
    grey = np.asarray(photo.convert("L"), dtype=np.float32)[..., None] * 0.75
    cover = np.clip(strength * 1.5, 0, 0.85)
    return Image.fromarray((grey * (1 - cover) + colour * cover).astype(np.uint8))
