import os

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
