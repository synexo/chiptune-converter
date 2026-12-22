"""Export Meta's Demucs v4 ``htdemucs`` model (MIT) to ONNX for the JavaScript port.

The STFT and inverse STFT stay outside the graph (they are done in JavaScript,
lib/separation/demucs.js), so the ONNX model takes the waveform plus its
complex spectrogram and returns the time-branch output plus the frequency-branch
spectrogram.  Needs: torch, demucs (pip install demucs), onnx.

    python tools/export_demucs_onnx.py models/htdemucs.onnx
"""
import sys

import torch
from demucs.pretrained import get_model


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, mix, mag):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                x = x.reshape(b, -1, f * t)
                x = m.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        length = mix.shape[-1]
        xt = xt.view(B, S, -1, length)
        xt = xt * stdt[:, None] + meant[:, None]
        return xt, x


def main(out_path):
    model = get_model("htdemucs").models[0] if hasattr(get_model("htdemucs"), "models") else get_model("htdemucs")
    model.eval()
    seg = int(model.segment * model.samplerate)
    le = -(-seg // model.hop_length)
    mix = torch.randn(1, 2, seg)
    mag = model._magnitude(model._spec(mix))
    assert mag.shape[-1] == le
    w = Wrapper(model).eval()
    with torch.no_grad():
        ref_t, ref_f = w(mix, mag)
    torch.onnx.export(w, (mix, mag), out_path, input_names=["mix", "spec"], output_names=["time", "freq"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    print("segment", seg, "spec", tuple(mag.shape), "->", out_path)
    import onnxruntime as ort
    import numpy as np

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    t, f = sess.run(None, {"mix": mix.numpy(), "spec": mag.numpy()})
    print("max diff time", float(np.abs(t - ref_t.numpy()).max()), "freq", float(np.abs(f - ref_f.numpy()).max()))


if __name__ == "__main__":
    main(sys.argv[1])
