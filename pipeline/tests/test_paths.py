import os
from pathlib import Path

import conftest

from flaneur import cli, paths

REAL = (paths.ROOT / "data", paths.ROOT / "web" / "public" / "data")


def test_the_pipeline_loads_with_its_data_and_site_out_of_the_real_ones():
    loaded = [Path(os.environ[v]) for v in ("FLANEUR_DATA", "FLANEUR_WEB_DATA")]

    assert all(p.is_relative_to(conftest._AWAY) for p in loaded)
    assert not any(p.is_relative_to(r) for p in loaded for r in REAL)


def test_each_test_has_its_own_folder_tables_included(tmp_path):
    assert paths.DATA.is_relative_to(tmp_path) and paths.WEB_DATA.is_relative_to(tmp_path)
    for matching in cli.MATCHERS.values():  # paths held in a table of named tuples too
        assert matching.photos.is_relative_to(tmp_path) and matching.views.is_relative_to(tmp_path)
