"""Speaker diarization runs where the speech model runs, and a CUDA failure falls back to the CPU instead of
failing the call transcript. Run: python tests/test_diarize_fallback.py"""
import os
import sys
import tempfile
import types

import numpy as np

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import engine  # noqa: E402


def config(**kw):
    return types.SimpleNamespace(validate=lambda: True, **kw)


class Diarization:
    built = []

    def __init__(self, cfg):
        provider = cfg.segmentation.provider
        Diarization.built.append(provider)
        if provider == "cuda":
            raise RuntimeError("CUDA EP failed to load cudnn_cnn64_9.dll")

    def process(self, samples):
        turn = types.SimpleNamespace(start=0.0, end=1.0, speaker=0)
        return types.SimpleNamespace(sort_by_start_time=lambda: [turn])


sys.modules["sherpa_onnx"] = types.SimpleNamespace(
    OfflineSpeakerDiarizationConfig=config, OfflineSpeakerSegmentationModelConfig=config,
    OfflineSpeakerSegmentationPyannoteModelConfig=config, SpeakerEmbeddingExtractorConfig=config,
    FastClusteringConfig=config, OfflineSpeakerDiarization=Diarization)
engine.ensure_models = lambda *a, **k: None
engine.provider_setting, engine.cuda_build, engine.cuda_error = (lambda: "auto"), (lambda: True), (lambda: None)

e = engine.Engine()
assert e.diarize(np.zeros(16000, np.float32)) == [(0.0, 1.0, 0)]
assert Diarization.built == ["cuda", "cpu"]
print("ok")
