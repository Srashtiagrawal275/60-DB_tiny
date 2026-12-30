"""Inference-only regression tests for V5 finalization and convolution edge scales."""
from pathlib import Path

import pytest
import torch

from src.audio.features import LogMel
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.models.zipformer2.scaling import ChunkCausalDepthwiseConv1d
from src.streaming.v5_r1 import V5Stream


@pytest.mark.parametrize("frames", [9, 10, 24, 44, 45, 46, 77])
def test_only_complete_windows(frames):
    front = LogMel()
    end = 400 + 160 * (frames - 1)
    wav = torch.randn(1, end + 160)
    assert front.num_frames(end - 1) == frames - 1
    assert front.num_frames(end + 160) == frames + 1
    torch.testing.assert_close(front(wav[:, :end]), front(wav[:, :-1]))


@pytest.mark.parametrize("width,kernel", [(16, 31), (8, 31), (4, 15), (2, 15)])
@torch.inference_mode()
def test_partial_scale_and_cache(width, kernel):
    # A fresh test module defaults to zero edge weights, which hides this bug.
    layer = ChunkCausalDepthwiseConv1d(3, kernel).eval()
    layer.chunkwise_conv_scale.copy_(
        torch.linspace(-0.5, 0.5, 6 * kernel).view(2, 3, kernel)
    )
    x = torch.randn(1, 3, width * 2, generator=torch.Generator().manual_seed(14))
    cache = x.new_zeros(1, 3, kernel // 2)
    first, state = layer.streaming_forward(x[:, :, :width], cache)
    for length in range(1, width + 1):
        tail = x[:, :, width:width + length]
        y, updated = layer.streaming_forward(tail, state, scale_width=width)
        expected = layer(x[:, :, :width + length], chunk_size=width)
        torch.testing.assert_close(torch.cat([first, y], dim=2), expected)
        torch.testing.assert_close(updated, torch.cat([state, tail], dim=2)[:, :, -state.size(2):])
        # A single short utterance has no preceding full block.
        alone, _ = layer.streaming_forward(tail, cache)
        torch.testing.assert_close(alone, layer(tail, chunk_size=width))


@pytest.fixture(scope="module")
def averaged():
    path = (Path(__file__).resolve().parents[1] / "reports" /
            "model2_v5_averaged_qualification" / "model2_v5_avg_36200_36450_50_50.ckpt")
    if not path.exists():
        pytest.skip("Local V5 inference artifact unavailable")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Zipformer2Transducer(80, 101, **ck["meta"]["preset"])
    model.load_state_dict(ck["model"], strict=True)
    return model.eval()


@pytest.mark.parametrize("length", [0, 1, 399, 400, 1599, 1679, 1680, 1681, 1999,
                                    2000, 7439, 7440, 7441, 12559, 12560, 12561, 15377])
@torch.inference_mode()
def test_flush_boundaries(averaged, length):
    w = torch.randn(length, generator=torch.Generator().manual_seed(length)) * 0.01
    stream = V5Stream(averaged)
    emitted = []
    for piece in w.split(997):
        emitted.extend(stream.push(piece))
    emitted.extend(stream.push(w[:0], final=True))
    assert stream.samples == length and stream.closed and not stream.buf.numel()
    assert emitted == V5Stream(averaged).push(w, final=True)
    with pytest.raises(RuntimeError):
        stream.push(w[:0], final=True)


@pytest.mark.parametrize("width", [1, 4, 8, 15, 16, *range(17, 33)])
@torch.inference_mode()
def test_encoder_and_features_match_offline(averaged, width):
    # Even Mel count plus an incomplete window used to add ConvNeXt context.
    count = 2 * width + 8
    w = torch.randn(400 + (count - 1) * 160 + 137,
                    generator=torch.Generator().manual_seed(width)) * 0.05
    stream = V5Stream(averaged)
    features = stream.front(w[None])
    lengths = torch.tensor([count])
    ref, _ = averaged.encode(features, lengths)
    actual, windows = [], []
    capture = averaged.joiner.encoder_proj.register_forward_pre_hook(
        lambda _, args: actual.append(args[0].clone()))
    mel = stream.front.register_forward_hook(
        lambda _, args, out: windows.append(out.clone()))
    try:
        ids = stream.push(w, final=True)
    finally:
        capture.remove()
        mel.remove()
    for j, block in enumerate(windows):
        start = 32 * j
        torch.testing.assert_close(block, features[:, start:start + block.size(1)])
    assert stream.frames == (width + 1) // 2
    torch.testing.assert_close(torch.cat(actual, dim=1), ref, atol=1e-4, rtol=1e-5)
    assert ids == averaged.greedy_rnnt(features, lengths)[0]


@torch.inference_mode()
def test_interleaved_state_isolation(averaged):
    generator = torch.Generator().manual_seed(11)
    waves = [torch.randn(n, generator=generator) * 0.03 for n in (11729, 18401, 32683)]
    streams = [V5Stream(averaged) for _ in waves]
    outputs = [[] for _ in waves]
    for offset in range(0, max(map(len, waves)), 1601):
        for w, stream, ids in zip(waves, streams, outputs):
            if offset < len(w):
                ids.extend(stream.push(w[offset:offset + 1601], final=offset + 1601 >= len(w)))
    for ids, w in zip(outputs, waves):
        assert ids == V5Stream(averaged).push(w, final=True)
