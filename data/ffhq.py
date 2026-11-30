"""FFHQ loader built from the 128x128 thumbnails (python download_ffhq.py --thumbs).

Layout expected:  <root>/thumbnails128x128/00000/00000.png ... 69999.png
Split (as defined by the FFHQ authors): first 60,000 = train, last 10,000 = val.
Images are resized to `resolution` and stored as a uint8 tensor [N, 3, H, W] in a
FIXED order, which the partitioner relies on (labels[i] belongs to images[i]).
"""

import glob
import os

import numpy as np
import torch
from PIL import Image

N_TRAIN = 60000


def to_float(x):
    """uint8 [0,255] -> float [-1,1]."""
    return x.float() / 127.5 - 1.0


class FFHQDataset:
    def __init__(self, root, resolution=64, split="train"):
        assert split in ("train", "val", "all")
        cache = os.path.join(root, f"ffhq_{resolution}_{split}.npy")
        if os.path.exists(cache):
            images = np.load(cache)
        else:
            base = os.path.join(root, "thumbnails128x128")
            if not os.path.isdir(base):
                base = root
            pattern = os.path.join(base, "**", "*.png")
            paths = sorted(
                p for p in glob.glob(pattern, recursive=True)
                if not os.path.basename(p).startswith("._")   # macOS zip junk
            )
            if len(paths) != 70000:
                raise FileNotFoundError(
                    f"Expected 70000 thumbnails matching {pattern}, found {len(paths)}. "
                    "Run: python download_ffhq.py --thumbs"
                )
            if split == "train":
                paths = paths[:N_TRAIN]
            elif split == "val":
                paths = paths[N_TRAIN:]
            images = np.empty((len(paths), resolution, resolution, 3), dtype=np.uint8)
            for i, path in enumerate(paths):
                with Image.open(path) as im:
                    im = im.convert("RGB").resize((resolution, resolution), Image.LANCZOS)
                    images[i] = np.asarray(im)
                if (i + 1) % 10000 == 0:
                    print(f"[ffhq] loaded {i + 1}/{len(paths)} ({split})")
            np.save(cache, images)
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
        self.resolution = resolution

    @classmethod
    def from_tensor(cls, images_uint8):
        """Wrap an existing uint8 [N,3,H,W] tensor (used for smoke tests)."""
        obj = cls.__new__(cls)
        obj.images = images_uint8
        obj.resolution = images_uint8.size(-1)
        return obj

    def __len__(self):
        return self.images.size(0)

    def all(self):
        return self.images
