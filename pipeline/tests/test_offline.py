"""Models offline (the night): each route that would download a model refuses, by name."""

import json
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest

from flaneur import match, nightly, segment, sources
from flaneur.sources import ModelMissing

SRC = Path(sources.__file__).parents[2]
NO_NETWORK = """
import socket
def _refused(*args, **kwargs):
    raise AssertionError("network asked")
socket.socket.connect = _refused
socket.create_connection = _refused
"""


def _never(request):
    raise AssertionError(f"downloaded: {request.url}")


@pytest.mark.parametrize(
    "value, on",
    [("1", True), ("true", True), ("YES", True), ("", False), ("0", False), ("no", False)],
)
def test_models_are_offline_only_when_the_flag_says_so(monkeypatch, value, on):
    monkeypatch.setenv(sources.MODELS_OFFLINE, value)

    assert sources.models_offline() is on


def test_a_pinned_file_missing_offline_is_refused_by_name_never_downloaded(tmp_path, monkeypatch):
    monkeypatch.setenv(sources.MODELS_OFFLINE, "1")

    with pytest.raises(ModelMissing, match="w.pth"):
        sources.pinned_file(tmp_path / "w.pth", "0" * 64, lambda part: pytest.fail("downloaded"))


def test_torch_hub_s_downloads_are_refused_by_name(tmp_path, monkeypatch, models_offline):
    import torch.hub

    monkeypatch.setattr(torch.hub, "urlopen", lambda *a, **k: pytest.fail("downloaded"))

    with pytest.raises(ModelMissing, match="w.pth"):
        torch.hub.download_url_to_file("https://example.org/w.pth", str(tmp_path / "w.pth"))


def test_lightglue_s_weights_missing_are_refused_by_name(tmp_path, monkeypatch, models_offline):
    import torch.hub
    from kornia.core import download
    from kornia.feature import lightglue

    monkeypatch.setattr(download, "urlopen", lambda *a, **k: pytest.fail("downloaded"))
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    urls = ["https://example.org/disk_lightglue.pth", "https://example.org/b/disk_lightglue.pth"]

    with pytest.raises(ModelMissing, match="disk_lightglue_v0-1_arxiv-pth"):
        lightglue.load_state_dict_from_url(urls, file_name="disk_lightglue_v0-1_arxiv-pth")


def test_match_s_models_missing_are_refused_by_name(tmp_path, models_offline):
    client = httpx.Client(transport=httpx.MockTransport(_never))

    with pytest.raises(ModelMissing, match="disk.onnx"):
        match.fetch_models(client, tmp_path)


def test_the_segmenter_s_model_missing_is_a_model_missing(tmp_path, models_offline):
    segmenter = segment.Segmenter(tmp_path, threading.Lock(), lambda p: p.id)

    with pytest.raises(ModelMissing, match=segment.MODEL):
        segmenter._model()


def test_the_guard_holds_for_what_a_step_imports_after_it(tmp_path):
    """As in a night's step: the guard installed first, torch and kornia imported later."""
    code = (
        NO_NETWORK
        + f"""
from flaneur import offline
offline.install()
import torch.hub
from kornia.feature import lightglue
from flaneur.sources import ModelMissing
torch.hub.set_dir({str(tmp_path)!r})
said = []
for fetch in (
    lambda: torch.hub.download_url_to_file("https://example.org/w.pth", {str(tmp_path / "w")!r}),
    lambda: lightglue.load_state_dict_from_url(["https://example.org/l.pth"]),
):
    try:
        fetch()
    except ModelMissing as error:
        said.append(str(error))
print(said)
"""
    )
    env = {**nightly.offline_env(), "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert "w" in done.stdout and "l.pth" in done.stdout


def test_hugging_face_s_models_missing_fail_offline_without_the_network(tmp_path):
    code = (
        NO_NETWORK
        + """
import json
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor
said = {}
try:
    AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-mapillary-vistas-semantic")
except OSError as error:
    said["mask2former"] = str(error)
try:
    hf_hub_download(repo_id="Ruicheng/moge-2-vitl-normal", filename="model.pt")
except Exception as error:
    said["moge"] = type(error).__name__
print(json.dumps(said))
"""
    )
    env = {**nightly.offline_env(), "HF_HOME": str(tmp_path / "hf"), "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert "preprocessor_config.json" in said["mask2former"]
    assert said["moge"] == "LocalEntryNotFoundError"
