"""Extend the private V1 frame cache without changing shared WLASL media."""
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from fixer import process_video
from .preload_mvit import prepare
from .transcode_dataset import build_ffmpeg_cmd, get_video_info, MAX_DURATION
from .v1_paths import WLASL, VIDEO
from .wlasl_dataset_loader import cache_path


def extend(vid):
    video = VIDEO / "transcoded" / (vid + ".mp4")
    if not video.exists():
        processed = VIDEO / "processed" / video.name
        _, ok, message = process_video(str(WLASL / "videos" / video.name))
        if not ok:
            raise RuntimeError(f"{vid}: {message}")
        duration = get_video_info(str(processed))["duration"]
        tmp = video.with_suffix(".tmp.mp4")
        cmd = build_ffmpeg_cmd(str(processed), str(tmp), min(duration, MAX_DURATION),
                               max(0, (duration - MAX_DURATION) / 2))
        cmd[4:4] = ["-threads", "1", "-filter_threads", "1"]
        cmd[-1:-1] = ["-threads", "1"]
        subprocess.run(cmd, check=True)
        os.replace(tmp, video)
    target = cache_path(video, VIDEO / "mvit_cache")
    if not target.exists():
        prepare(video, target)
    return vid, target.name


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    entries = json.loads((WLASL / "WLASL_v0.3.json").read_text())
    ids = [row["video_id"] for e in entries for row in e["instances"]]
    assert len(ids) == len(set(ids)) == 21083
    ids.sort(key=lambda vid: (VIDEO / "transcoded" / (vid + ".mp4")).exists())
    index = {}
    with ThreadPoolExecutor(12) as pool:
        for vid, name in pool.map(extend, ids):
            index[vid] = name
            if len(index) % 250 == 0:
                print(f"{len(index)}/{len(ids)}")
    (VIDEO / "cache_index.json").write_text(json.dumps(index, sort_keys=True))
    print(f"Ready: {len(index)} samples, {len(set(index.values()))} unique cache entries.")
