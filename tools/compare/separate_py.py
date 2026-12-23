"""Python Demucs separation (shifts=0, deterministic) of a WAV, for comparing with the JS port.

    python tools/compare/separate_py.py in.wav out_dir [seconds]
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

y, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)
if len(sys.argv) > 3:
    y = y[: int(float(sys.argv[3]) * sr)]
net = get_model("htdemucs")
net.eval()
wav = torch.from_numpy(np.ascontiguousarray(y.T)).float()
ref = wav.mean(0)
mean, std = ref.mean(), ref.std() + 1e-8
wav = (wav - mean) / std
with torch.no_grad():
    out = apply_model(net, wav[None], shifts=0, split=True, overlap=0.25, progress=False, num_workers=0)[0]
out = out * std + mean
os.makedirs(sys.argv[2], exist_ok=True)
for i, name in enumerate(net.sources):
    out[i].numpy().T.astype(np.float32).tofile(os.path.join(sys.argv[2], name + ".f32"))
print("ok", y.shape)
