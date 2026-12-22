import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from video_attention import checkpoints


def _local_snapshot(tmp_path, monkeypatch, name):
    filename = checkpoints.CHECKPOINTS[name]
    settings = tmp_path / "weights.json"
    settings.write_text(json.dumps({"weights": {filename: {"key": name}}}))
    weights = tmp_path / filename
    weights.parent.mkdir(exist_ok=True)
    tensors = {"layer_01.codebook": torch.randn(2, 3, 4, dtype=torch.bfloat16)}
    if name == "p128":
        for item in ("compression_query_scale", "compression_query_bias"):
            tensors[f"layer_01.{item}"] = torch.randn(2, 4, dtype=torch.bfloat16)
    save_file(tensors, weights)
    for path in [weights, settings]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(checkpoints.SHA256, path.relative_to(tmp_path).as_posix(), digest)
    return weights, tensors


@pytest.mark.parametrize("name", checkpoints.CHECKPOINTS)
def test_local_checkpoint(tmp_path, monkeypatch, name):
    path, tensors = _local_snapshot(tmp_path, monkeypatch, name)
    state, config = checkpoints.load_checkpoint(name, directory=tmp_path)
    assert config == {"key": name}
    torch.testing.assert_close(state, tensors)
    if name in checkpoints.VIDEO_FILES:
        centers, probes, correction = checkpoints.load_head(path, layer=1, head=1)
        assert probes == int(name[1:])
        torch.testing.assert_close(centers, tensors["layer_01.codebook"][1].float())
        if name == "p128":
            gain, bias = correction
            torch.testing.assert_close(
                gain, tensors["layer_01.compression_query_scale"][1].float()
            )
            torch.testing.assert_close(
                bias, tensors["layer_01.compression_query_bias"][1].float()
            )
        else:
            assert correction is None


@pytest.mark.parametrize("name", ["video-p60.safetensors", "weights.json"])
def test_invalid_digest(tmp_path, monkeypatch, name):
    _local_snapshot(tmp_path, monkeypatch, "p60")
    (tmp_path / name).write_bytes(b"incorrect data")
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoints.load_checkpoint("p60", directory=tmp_path)


def test_reject_unknown_inputs_before_download():
    with pytest.raises(ValueError, match="Choose a checkpoint"):
        checkpoints.load_checkpoint("../other")
    with pytest.raises(ValueError, match="Choose a layer"):
        checkpoints.load_head("p128", 48, 0)
