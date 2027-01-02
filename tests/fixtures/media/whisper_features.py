"""Writes whisper-features.f32: what transformers' WhisperFeatureExtractor (80 mels, padded to 30
seconds) makes of the signal tests/test_media_sound.cpp computes, its 51 frames of 80 values.

    python3.11 tests/fixtures/media/whisper_features.py
"""
import math
from pathlib import Path

import numpy as np
from transformers import WhisperFeatureExtractor

samples, state = [], 1
for n in range(8_100):
    state = (state * 48_271) % 2_147_483_647
    t = n / 16_000
    samples.append(0.4 * math.sin(2 * math.pi * (200 * t + 1_500 * t * t)) + 0.05 * (2 * state / 2_147_483_647 - 1))
out = WhisperFeatureExtractor()(np.array(samples, np.float32), sampling_rate=16_000, return_tensors='np',
                                padding='max_length', return_attention_mask=True)
frames = int(out['attention_mask'].sum())
assert frames == 51
out['input_features'][0, :, :frames].T.astype('<f4').tofile(Path(__file__).with_name('whisper-features.f32'))
