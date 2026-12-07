"""Models kept offline (the night's steps, see sources.models_offline): what would download a
model refuses instead, naming the file (sources.ModelMissing). Installed once when a command
starts (cli.main): each route is patched at runtime, when its module is imported, so the
modules' source is left as it is (match.py and segment.py are part of cache keys).

The routes: torch.hub's downloads (LoMa-G's and Depth Pro 2's weights go through
sources.pinned_file, which refuses too), kornia's for LightGlue's weights (its own, not
torch.hub's), match.fetch_models (DISK). Hugging Face's models are kept offline by
HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE, set with the flag (cli.OFFLINE); the segmenter's failing
to load then is a ModelMissing too."""

import importlib.abc
import importlib.machinery
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

from flaneur.sources import ModelMissing

_undo: list[Callable[[], None]] = []  # what install did, undone last first


def install() -> None:
    """Patch every route that downloads a model (once; see uninstall)."""
    if _undo:
        return
    _after_import("torch.hub", _torch_hub)
    _after_import("kornia.feature.lightglue", _lightglue)
    _after_import("flaneur.match", _match)
    _after_import("flaneur.segment", _segment)


def uninstall() -> None:
    """Every route as it was before install."""
    while _undo:
        _undo.pop()()


class _AfterImport(importlib.abc.MetaPathFinder):
    """Runs `then` on module `name` once it is imported (found by the other finders)."""

    def __init__(self, name: str, then: Callable[[ModuleType], None]):
        self.name, self.then = name, then

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.name:
            return None
        for finder in sys.meta_path:
            if finder is not self and (spec := finder.find_spec(fullname, path, target)):
                break
        else:
            return None
        exec_module, then = spec.loader.exec_module, self.then

        def run(module: ModuleType) -> None:
            exec_module(module)
            then(module)

        spec.loader.exec_module = run
        return spec


def _after_import(name: str, then: Callable[[ModuleType], None]) -> None:
    if name in sys.modules:
        then(sys.modules[name])
        return
    hook = _AfterImport(name, then)
    sys.meta_path.insert(0, hook)
    _undo.append(lambda: hook in sys.meta_path and sys.meta_path.remove(hook))


def _patch(owner: object, name: str, value: object) -> None:
    before = vars(owner)[name]
    setattr(owner, name, value)
    _undo.append(lambda: setattr(owner, name, before))


def _torch_hub(hub: ModuleType) -> None:
    def download_url_to_file(url: str, dst: str, *args, **kwargs) -> None:
        raise ModelMissing(f"{dst} ({url})")

    _patch(hub, "download_url_to_file", download_url_to_file)


def _lightglue(module: ModuleType) -> None:
    load = module.load_state_dict_from_url

    def load_state_dict_from_url(url: str | list[str], *args, **kwargs) -> dict:
        import torch.hub

        first = url if isinstance(url, str) else url[0]
        folder = kwargs.get("model_dir") or os.path.join(torch.hub.get_dir(), "checkpoints")
        path = Path(os.path.expanduser(folder), kwargs.get("file_name") or first.rsplit("/")[-1])
        if not path.exists():
            raise ModelMissing(f"{path} ({first})")
        return load(url, *args, **kwargs)

    _patch(module, "load_state_dict_from_url", load_state_dict_from_url)


def _match(match: ModuleType) -> None:
    fetch = match.fetch_models

    def fetch_models(client, folder: Path) -> Path:
        for name in match.MODELS:
            if not (folder / name).exists():
                raise ModelMissing(folder / name)
        return fetch(client, folder)

    _patch(match, "fetch_models", fetch_models)


def _segment(segment: ModuleType) -> None:
    model = segment.Segmenter._model

    def _model(self) -> tuple:
        try:
            return model(self)
        except OSError as error:  # Hugging Face's, offline: the files it says are not kept
            raise ModelMissing(f"{segment.MODEL} ({error})") from error

    _patch(segment.Segmenter, "_model", _model)
