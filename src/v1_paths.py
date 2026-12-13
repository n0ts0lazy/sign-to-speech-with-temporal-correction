"""Shared source media and separate Windows reconstruction outputs."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("SIGN2SPEECH_DATASET", "G:/sign2speech/dataset"))
ASL = DATASET / "asl-alphabet"
WLASL = DATASET / "wlasl" / "start_kit"
WORK = DATASET / "V1.0"
LABELED = WORK / "labeled"
VIDEO = WORK / "video"
MANIFEST = PROJECT / "config" / "WLASL_stratified.json"
RESULTS = PROJECT / "results" / "windows"
CHECKPOINTS = RESULTS / "checkpoints"


def model_dir(role):
    return PROJECT / "models" / {"best": "optimized_version", "paper": "paper_version"}[role]
