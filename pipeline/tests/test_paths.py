import os
import sys
from pathlib import Path

from flaneur import cli, nightly, paths

REAL = (paths.ROOT / "data", paths.ROOT / "web" / "public" / "data")


def test_the_pipeline_was_made_with_folders_out_of_the_real_ones(loaded_with):
    assert not any(p.is_relative_to(r) for p in loaded_with for r in REAL)


def test_each_test_has_its_own_folder_tables_and_child_processes_included(tmp_path):
    assert paths.DATA.is_relative_to(tmp_path) and paths.WEB_DATA.is_relative_to(tmp_path)
    assert os.environ["FLANEUR_DATA"] == str(tmp_path / "data")
    for matching in cli.MATCHERS.values():  # paths held in a table of named tuples too
        assert matching.photos.is_relative_to(tmp_path) and matching.views.is_relative_to(tmp_path)


def test_no_real_token_nor_night_reaches_a_test(tmp_path):
    env = tmp_path / ".env"
    env.write_text("PARIS_MUSEES_TOKEN=real\n")

    cli.load_dotenv(env)

    assert "PARIS_MUSEES_TOKEN" not in os.environ
    assert not any(name in os.environ for name in nightly.OFFLINE)


def test_no_global_of_the_pipeline_is_left_in_the_folders_it_loaded_with(loaded_with):
    def held(value) -> bool:
        if isinstance(value, Path):
            return any(value.is_relative_to(root) for root in loaded_with)
        if isinstance(value, tuple | list):
            return any(held(v) for v in value)
        return isinstance(value, dict) and any(held(v) for v in value.values())

    left = [
        f"{name}.{key}"
        for name, module in list(sys.modules.items())
        if name == "flaneur" or name.startswith("flaneur.")
        for key, value in vars(module).items()
        if held(value)
    ]
    assert not left


def test_paths_are_read_when_used_never_copied():
    src = Path(paths.__file__).parent
    copied = [
        p.name
        for p in src.rglob("*.py")
        if p.name != "paths.py" and "from flaneur.paths import" in p.read_text()  # it says why
    ]

    assert not copied
