"""Run the V1 webcam and ONNX ensemble in one native process.

The preprocessing and score calculation intentionally preserve the historical
V1 webcam path for reconstruction comparisons.  In particular, the reported
``legacy score`` is the maximum of the raw model outputs after truncating both
outputs to the smaller width and averaging them by index.
"""

from collections import deque
if __package__:
    from .classifier_map import read_map, predict_label
else:
    from classifier_map import read_map, predict_label
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "optimized_version"
CONFIG_DIR = PROJECT_ROOT / "config"
SEQ_LEN = 16
IMG_SIZE = 224
SHOW_PREVIEW = True
CAMERA_INDEX = 0


def _load_labels(filename):
    path = CONFIG_DIR / filename
    labels = read_map(path)
    print(f"Loaded {len(labels)} labels from {path.name}.")
    return labels


def _select_providers():
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        print("Using ONNX Runtime CUDA provider with CPU fallback.")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    print("CUDA provider unavailable; using CPU.")
    return ["CPUExecutionProvider"]


def _legacy_score(resnet_output, mvit_output):
    """Return the historical V1 truncated, raw-output average."""
    shared_width = min(resnet_output.shape[1], mvit_output.shape[1])
    scores = 0.5 * resnet_output[:, :shared_width] + 0.5 * mvit_output[:, :shared_width]
    label_index = int(np.argmax(scores))
    legacy_score = float(np.max(scores))
    return label_index, legacy_score


def webcam_frame(frame):
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    return resized.transpose(2, 0, 1).astype(np.float32) / 255.0


def webcam_inputs(frame_buffer):
    return (np.expand_dims(frame_buffer[-1], axis=0),
            np.expand_dims(np.stack(frame_buffer, axis=1), axis=0))


def run_webcam():
    """Capture webcam frames, infer locally, and show the annotated preview."""
    model_path = MODEL_DIR / "dual.onnx"
    print(f"Loading dual classifier from {model_path}")
    session = ort.InferenceSession(str(model_path), providers=_select_providers())

    asl_labels = _load_labels("labels_asl.json")
    wlasl_labels = _load_labels("labels_wlasl.json")
    widths = {output.name: output.shape[-1] for output in session.get_outputs()}
    for key, names in (("resnet_output", asl_labels), ("mvit_output", wlasl_labels)):
        if widths.get(key) != len(names):
            raise ValueError("ONNX classifier width differs from its label map")
    frame_buffer = deque(maxlen=SEQ_LEN)
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open webcam at camera index {CAMERA_INDEX}.")

    fps = 0.0
    frame_count = 0
    fps_started = time.perf_counter()
    last_asl = "Warming up"
    last_wlasl = "Warming up"
    last_legacy_score = None

    print("Webcam inference is running. Press Q in the preview window to stop.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read a webcam frame; stopping.")
                break

            # Preserve V1 preprocessing: direct square resize, BGR channels,
            # CHW float32 values scaled to [0, 1].
            image = webcam_frame(frame)
            frame_buffer.append(image)

            frame_count += 1
            elapsed = time.perf_counter() - fps_started
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_started = time.perf_counter()

            if len(frame_buffer) == SEQ_LEN:
                resnet_input, mvit_input = webcam_inputs(frame_buffer)
                resnet_output, mvit_output = session.run(
                    ["resnet_output", "mvit_output"],
                    {"resnet_input": resnet_input, "mvit_input": mvit_input},
                )

                _, last_legacy_score = _legacy_score(resnet_output, mvit_output)
                last_asl = predict_label(resnet_output, asl_labels)
                last_wlasl = predict_label(mvit_output, wlasl_labels)
                print(
                    f"ResNet label: {last_asl:20s} | MViT label: {last_wlasl:20s} | "
                    f"legacy score: {last_legacy_score:.3f}"
                )

            if SHOW_PREVIEW:
                preview = frame.copy()
                score_text = (
                    "legacy score: warming up"
                    if last_legacy_score is None
                    else f"legacy score: {last_legacy_score:.3f}"
                )
                cv2.putText(preview, f"ASL: {last_asl}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.putText(preview, f"WLASL: {last_wlasl}", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.putText(preview, score_text, (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(preview, f"FPS: {fps:.1f}", (10, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Sign2Speech V1 Webcam", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\nWebcam inference stopped by user.")
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Webcam and preview closed.")


if __name__ == "__main__":
    run_webcam()
