"""Run with the V1 environment. No training, webcam, or network access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.classifier_map import read_map, predict_label
from src.model_snapshots import Snapshots
from src.mvit_pilot import data, fetch
from src.v1_paths import PROJECT, WLASL
from src.wlasl_dataset_loader import read_cached_frames


class TestMViT(unittest.TestCase):
    def test_windows_replay(self):
        from collections import deque
        from src.webcam_handler_host import webcam_frame, webcam_inputs, _legacy_score
        frames = deque(maxlen=16)
        for n in range(17):
            raw = np.full((40, 60, 3), (n, 50, 200), dtype=np.uint8)
            frames.append(webcam_frame(raw))
        image, video = webcam_inputs(frames)
        self.assertEqual(image.shape, (1, 3, 224, 224))
        self.assertEqual(video.shape, (1, 3, 16, 224, 224))
        np.testing.assert_array_equal(image, video[:, :, -1])
        np.testing.assert_allclose(video[0, :, 0, 0, 0], np.array([1, 50, 200]) / 255)
        np.testing.assert_allclose(image[0, :, 0, 0], np.array([16, 50, 200]) / 255)
        letters = np.zeros((1, 29))
        words = np.zeros((1, 2000))
        letters[0, 4], words[0, 4], words[0, 1999] = 6, 2, 100
        self.assertEqual(_legacy_score(letters, words), (4, 4.0))

    def test_dataset(self):
        parts, names = data()
        manifest = json.loads((WLASL / "WLASL_v0.3.json").read_text())
        self.assertEqual(len(names), 2000)
        for split, samples in parts.items():
            expected = [entry["gloss"].strip().lower() for entry in manifest
                        for row in entry["instances"] if row["split"] == split]
            self.assertEqual([names[i] for _, i in samples], expected)
        self.assertEqual(set(i for _, i in parts["train"]), set(range(2000)))
        samples = [next(row for row in parts["train"] if names[row[1]] == label)
                   for label in ("boots", "wash face", "book")]
        pixels, labels = fetch(samples)
        self.assertEqual([names[i] for i in labels], ["boots", "wash face", "book"])
        for x, (path, _) in zip(pixels, samples):
            original = read_cached_frames(path)
            self.assertTrue(torch.equal(x.float()/255, original.transpose(0, 1)))

    def test_runtime(self):
        for filename in ["labels_asl.json", "labels_wlasl.json"]:
            names = read_map(PROJECT / "config" / filename)
            logits = np.zeros((1, len(names)), np.float32)
            for i, name in enumerate(names):
                logits[0, i] = 1
                self.assertEqual(predict_label(logits, names), name)
                logits[0, i] = 0
            with self.assertRaises(ValueError):
                predict_label(logits[:, :-1], names)
        with patch("onnxruntime.InferenceSession") as session:
            from src import ensemble_runtime as runtime
            asl = np.zeros((1, 29))
            asl[0, 1] = 10
            words = np.zeros((1, 2000))
            words[0, -1] = 1000
            session.return_value.run.return_value = [asl, words]
            results = runtime.run_dual_inference(None, None)
            self.assertEqual(results["resnet"]["label"], "B")
            self.assertEqual(results["mvit"]["label"], "zero")
            self.assertAlmostEqual(results["mvit"]["scores"].sum(), 1.)

    def test_selection(self):
        names = read_map(PROJECT / "config/labels_wlasl.json")
        with tempfile.TemporaryDirectory() as folder:
            pair = Snapshots(folder, "mvit", names)
            for i, (train, val) in enumerate([(10., 1.), (73.05, 2.), (85., 5.),
                                              (90., None)], 1):
                pair.consider({"head.1.weight": torch.full((2000, 1), i)}, i, train, val)
            for role, epoch in (("paper", 2), ("best", 3)):
                obj = torch.load(Path(folder) / (role+".pt"), weights_only=True)
                self.assertEqual(obj["epoch"], epoch)
                self.assertEqual(obj["classes"], names)
                self.assertEqual(obj["model"]["head.1.weight"][0].item(), epoch)


if __name__ == "__main__":
    unittest.main()
