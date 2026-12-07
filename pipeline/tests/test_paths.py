from flaneur import cli, paths


def test_no_path_a_test_reaches_is_in_the_real_data(tmp_path):
    real = (paths.ROOT / "data", paths.ROOT / "web" / "public" / "data")

    assert not any(paths.DATA.is_relative_to(r) or paths.WEB_DATA.is_relative_to(r) for r in real)
    for matching in cli.MATCHERS.values():  # paths held in a table of named tuples too
        assert matching.photos.is_relative_to(tmp_path) and matching.views.is_relative_to(tmp_path)
