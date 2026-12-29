# SPDX-License-Identifier: Apache-2.0
"""Punto de entrada compatible con Hugging Face Spaces."""

import os
from pathlib import Path

from bnp_photos.app import build_demo

DATA_DIR = Path(os.environ.get("BNP_DATA_DIR", "outputs/full_pilot"))
demo = build_demo(DATA_DIR)

if __name__ == "__main__":
    demo.launch()
