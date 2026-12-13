"""Package the independent V1 classifiers without changing their scores."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import compose


def package(resnet, mvit, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    graph = compose.merge_models(onnx.load(resnet), onnx.load(mvit), io_map=[],
                                 prefix1="resnet_", prefix2="mvit_")
    onnx.checker.check_model(graph)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4

    def session(path):
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / destination.name
        onnx.save(graph, path)
        combined = session(path)
        rng = np.random.default_rng(7)
        inputs, expected = {}, []
        for name, source in (("resnet", resnet), ("mvit", mvit)):
            original = session(source)
            x = rng.random(original.get_inputs()[0].shape, dtype=np.float32)
            inputs[name + "_input"] = x
            expected.append(original.run(["output"], {"input": x})[0])
        actual = combined.run(["resnet_output", "mvit_output"], inputs)
        for y, ref, width in zip(actual, expected, (29, 2000)):
            if y.shape != (1, width) or not np.isfinite(y).all():
                raise ValueError("Invalid classifier output")
            np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-6)
        del combined
        path.replace(destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()
