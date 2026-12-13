import onnxruntime as ort
import numpy as np
import os
if __package__:
    from .classifier_map import read_map, predict_label
else:
    from classifier_map import read_map, predict_label

# --- Detect and select the best provider automatically ---
available_providers = ort.get_available_providers()
if "CUDAExecutionProvider" in available_providers and hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
preferred_providers = []

if os.environ.get("SIGN2SPEECH_ORT_PROVIDER") == "cuda" and "CUDAExecutionProvider" in available_providers:
    preferred_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
elif "TensorrtExecutionProvider" in available_providers:
    preferred_providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
elif "CUDAExecutionProvider" in available_providers:
    preferred_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    preferred_providers = ["CPUExecutionProvider"]

print(f"Using execution providers: {preferred_providers}")

# --- Model paths ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT, "models", "optimized_version")
dual_session = ort.InferenceSession(os.path.join(MODEL_DIR, "dual.onnx"), providers=preferred_providers)
asl_names = read_map(os.path.join(ROOT, "config", "labels_asl.json"))
word_names = read_map(os.path.join(ROOT, "config", "labels_wlasl.json"))

# --- Core ensemble inference ---
def run_dual_inference(image, clip, softmax=True, *, session=None):
    """Return separately labeled predictions for one image and one clip."""
    active = session if session is not None else dual_session
    r_out, m_out = active.run(["resnet_output", "mvit_output"],
                              {"resnet_input": image, "mvit_input": clip})

    def result(logits, names):
        label = predict_label(logits, names)
        if softmax:
            scores = np.exp(logits - logits.max(axis=1, keepdims=True))
            logits = scores / scores.sum(axis=1, keepdims=True)
        return {"label": label, "scores": logits}
    return {"resnet": result(r_out, asl_names), "mvit": result(m_out, word_names)}

# --- Test run (optional) ---
if __name__ == "__main__":
    print("Running ensemble dry-run with dummy data...")
    dummy_image = np.random.rand(1, 3, 224, 224).astype(np.float32)
    dummy_clip  = np.random.rand(1, 3, 16, 224, 224).astype(np.float32)
    output = run_dual_inference(dummy_image, dummy_clip)
    print({key: value["scores"].shape for key, value in output.items()})
