"""Prepare V1's sampled MViT frames on CPU without starting a training run."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from .v1_paths import MANIFEST, VIDEO
    from .wlasl_dataset_loader import WLASLDataset, cache_path, read_cached_frames
else:
    from v1_paths import MANIFEST, VIDEO
    from wlasl_dataset_loader import WLASLDataset, cache_path, read_cached_frames


def prepare(video_path, target):
    original = WLASLDataset.decode_video(str(video_path), strict=True)
    cached = read_cached_frames(target)
    if cached is not None and torch.equal(original, cached):
        return

    pixels = original.mul(255).round_().byte().numpy()
    temporary = NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp")
    try:
        with temporary as file:
            np.save(file, pixels, allow_pickle=False)
        restored = read_cached_frames(temporary.name)
        if restored is None or not torch.equal(original, restored):
            raise ValueError(f"Frame mismatch for {video_path}")
        os.replace(temporary.name, target)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    directory = Path(os.environ.get("SIGN2SPEECH_MVIT_CACHE", VIDEO / "mvit_cache"))
    directory.mkdir(parents=True, exist_ok=True)
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    clips = {}
    count = 0
    for entry in entries:
        for sample in entry["instances"]:
            path = VIDEO / "transcoded" / (sample["video_id"] + ".mp4")
            clips[cache_path(path, directory)] = path
            count += 1
    print(f"{count} samples, {len(clips)} unique clips. Cache directory: {directory}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, _ in enumerate(pool.map(prepare, clips.values(), clips.keys()), 1):
            if done % 500 == 0 or done == len(clips):
                print(f"Verified {done}/{len(clips)} clips", flush=True)


if __name__ == "__main__":
    main()
