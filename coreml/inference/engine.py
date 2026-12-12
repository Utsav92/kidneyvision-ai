"""Core ML inference through coremltools.models.MLModel. Nothing here uses torch (the
tests and benchmark run this path with torch blocked); if Core ML cannot run it raises
instead of falling back."""
import json, time
from pathlib import Path

import coremltools as ct
import numpy as np

from backend.inference import sliding_window
from preprocessing.ct import normalize

UNITS = {"CPU_ONLY": ct.ComputeUnit.CPU_ONLY, "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
         "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE, "ALL": ct.ComputeUnit.ALL}


class CoreMLSegmenter:
    def __init__(self, package, compute_units="ALL"):
        if not Path(package).exists():
            raise FileNotFoundError(f"Core ML package not found: {package} (run coreml.conversion.export)")
        t = time.perf_counter()
        self.model = ct.models.MLModel(str(package), compute_units=UNITS[compute_units])
        self.load_seconds = time.perf_counter() - t
        self.info = json.loads(self.model.user_defined_metadata["kidneyvision"])

    def predict_patch(self, batch):
        return np.concatenate([self.model.predict({"ct_patch": batch[i:i + 1]})["logits"]
                               for i in range(len(batch))])

    def segment(self, hu_resampled, overlap=0.5, temperature=1.0):
        """hu_resampled: cache-space (z, y, x) in HU. Returns probabilities (4, z, y, x)."""
        vol = normalize(hu_resampled, self.info["norm"])
        return sliding_window(vol, self.predict_patch, self.info["patch"], self.info["dim"],
                              overlap=overlap, temperature=temperature)
