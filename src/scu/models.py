"""Helper to download and install the amrlib parse model.

``amrlib`` does not ship a parse model by default. The
``model_parse_xfm_bart_large`` checkpoint is fetched from the
[amrlib-models](https://github.com/bjascob/amrlib-models) release assets using
``requests`` (more reliable than curl/wget for following GitHub's release
redirects) and validated against its expected size before extraction.
"""

from __future__ import annotations

import glob
import os
import subprocess

MODEL_URL = (
    "https://github.com/bjascob/amrlib-models/releases/download/"
    "parse_xfm_bart_large-v0_1_0/model_parse_xfm_bart_large-v0_1_0.tar.gz"
)
MODEL_GLOB = "model_parse_xfm_bart_large*"
MIN_EXPECTED_SIZE_BYTES = 10**8  # ~1.4 GB expected; guards against HTML error pages
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _amrlib_data_dir() -> str:
    import amrlib

    data_dir = os.path.join(os.path.dirname(amrlib.__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def _download_file(url: str, destination: str) -> None:
    import requests

    with requests.get(
        url, headers=REQUEST_HEADERS, stream=True, allow_redirects=True
    ) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise RuntimeError(
                f"URL returned HTML instead of a binary file (Content-Type: {content_type})"
            )
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)


def ensure_amr_model() -> str:
    """Download and extract the AMR parse model if missing.

    Returns the path to the extracted model directory. Safe to call repeatedly:
    it is a no-op once the model is present.
    """
    data_dir = _amrlib_data_dir()
    existing = [
        p for p in glob.glob(os.path.join(data_dir, MODEL_GLOB)) if os.path.isdir(p)
    ]
    if existing:
        return existing[0]

    tar_path = os.path.join(data_dir, "model_parse_xfm_bart_large-v0_1_0.tar.gz")
    if (
        not os.path.exists(tar_path)
        or os.path.getsize(tar_path) < MIN_EXPECTED_SIZE_BYTES
    ):
        _download_file(MODEL_URL, tar_path)

    size_mb = os.path.getsize(tar_path) / 1e6
    if size_mb < 100:
        raise RuntimeError("Download did not retrieve the actual model archive.")

    result = subprocess.run(
        ["tar", "-xzf", tar_path, "-C", data_dir], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Model extraction failed: {result.stderr}")

    model_dirs = [
        p for p in glob.glob(os.path.join(data_dir, MODEL_GLOB)) if os.path.isdir(p)
    ]
    if not model_dirs:
        raise RuntimeError(f"No extracted model directory found in {data_dir}.")
    return model_dirs[0]
