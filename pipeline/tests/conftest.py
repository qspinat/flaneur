import atexit
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest

# before anything of the pipeline is imported: what a module makes from a path when it loads (a
# default, a table) is made from these, never from the real data or site
if any(m == "flaneur" or m.startswith("flaneur.") for m in sys.modules):
    raise RuntimeError("the pipeline was imported before the tests' conftest: its paths are real")
_AWAY = Path(tempfile.mkdtemp(prefix="flaneur-tests-"))
atexit.register(shutil.rmtree, _AWAY, ignore_errors=True)
os.environ["FLANEUR_DATA"], os.environ["FLANEUR_WEB_DATA"] = (
    str(_AWAY / "data"),
    str(_AWAY / "site"),
)

import dotenv  # noqa: E402

from flaneur import nightly, paths  # noqa: E402
from flaneur.sources import write_json  # noqa: E402

LOADED = (paths.DATA, paths.WEB_DATA)  # as the pipeline's modules were made with them

FIXTURES = Path(__file__).parent / "fixtures"


_HELD: dict[frozenset, tuple[list, list]] = {}


def _held(away) -> tuple[list, list]:
    """The pipeline's module globals holding a path under the data or the site (module, name,
    value), and its caches, among the modules loaded now: looked for once per set of them."""
    loaded = {n: m for n, m in sys.modules.items() if n == "flaneur" or n.startswith("flaneur.")}
    if (key := frozenset(loaded)) not in _HELD:
        holding, caches = [], []
        for module in loaded.values():
            for name, value in vars(module).items():
                if away(value) is not value:
                    holding.append((module, name, value))
                if callable(getattr(value, "cache_clear", None)) and (
                    str(getattr(value, "__module__", "")).split(".")[0] == "flaneur"
                ):
                    caches.append(value)
        _HELD[key] = holding, caches
    return _HELD[key]


@pytest.fixture(autouse=True)
def _away_from_the_pipeline_s_data(tmp_path, monkeypatch):
    """Every path of the pipeline's commands into its data or the site's, moved into the
    test's own folder: no test writes (or reads) the real ones."""

    from flaneur import cli

    roots = {root: tmp_path / name for root, name in zip(LOADED, ("data", "site"), strict=True)}

    def away(value):
        """`value` with every path under the data or the site moved, its type kept (a named
        tuple, a tuple, a dict): the same object when nothing in it moves."""
        if isinstance(value, Path):
            for root, instead in roots.items():
                if value.is_relative_to(root):
                    return instead / value.relative_to(root)
            return value
        if isinstance(value, tuple):
            moved = [away(v) for v in value]
            if all(m is v for m, v in zip(moved, value, strict=True)):
                return value
            return type(value)(*moved) if hasattr(value, "_fields") else type(value)(moved)
        if isinstance(value, dict):
            moved = {k: away(v) for k, v in value.items()}
            return value if all(moved[k] is v for k, v in value.items()) else moved
        return value

    # every module of the pipeline loaded, not one: a path may sit in any of them, in a table;
    # and the caches kept for one run: each test its own (where they are, found once for each
    # set of modules loaded)
    holding, caches = _held(away)
    for module, key, value in holding:
        monkeypatch.setattr(module, key, away(value))
    for cache in caches:
        cache.cache_clear()
    for module in (cli, dotenv):  # the real .env, never read: no real token
        monkeypatch.setattr(module, "load_dotenv", lambda *args, **kwargs: None)
    for name in ("PARIS_MUSEES_TOKEN", *nightly.OFFLINE):  # nor one, nor a night, from the shell
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLANEUR_DATA", str(tmp_path / "data"))  # a child process: the same
    monkeypatch.setenv("FLANEUR_WEB_DATA", str(tmp_path / "site"))


@pytest.fixture
def loaded_with():
    """The data and site folders the pipeline's modules were made with, when first imported."""
    return LOADED


@pytest.fixture
def keep_verdicts():
    """Corrections of panoramas written to a file, by panorama id, as poses.load reads them."""
    return lambda path, verdicts: write_json(path, {i: asdict(v) for i, v in verdicts.items()})


@pytest.fixture
def load_fixture():
    return lambda name: json.loads((FIXTURES / name).read_text())


@pytest.fixture
def ask():
    return _ask


def _ask(server, *requests):
    """Send requests to a local page's server, one after the other, and close it: each request
    is (method, path[, body[, headers]]), a dict body sent as JSON; (status, bytes) for each."""
    import http.client
    import threading

    def serve():
        for _ in requests:
            server.handle_request()

    threading.Thread(target=serve, daemon=True).start()
    answers = []
    try:
        for method, path, *rest in requests:
            body, headers = (rest + [None, None])[:2]
            if isinstance(body, dict):
                body, headers = (
                    json.dumps(body),
                    {"Content-Type": "application/json", **(headers or {})},
                )
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            answers.append((response.status, response.read()))
            connection.close()
    finally:
        server.server_close()
    return answers


@pytest.fixture
def models_offline(tmp_path, monkeypatch):
    """Models offline, as the night sets them: the guard installed (removed after), and an
    empty Hugging Face cache with the Hub kept offline, as the night's environment has it."""
    from huggingface_hub import constants

    from flaneur import offline
    from flaneur.sources import MODELS_OFFLINE

    monkeypatch.setenv(MODELS_OFFLINE, "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf"))
    offline.install()
    yield
    offline.uninstall()
