from flaneur.strip_times import stripped


def test_an_annotation_is_kept_without_when_it_was_made_nor_how_long_it_took():
    line = '{"photo_id": "pm:1", "verdict": "yes", "seconds": 9.2, "at": "2026-11-01T10:43:35"}\n'

    assert stripped(line) == '{"photo_id": "pm:1", "verdict": "yes"}\n'


def test_a_line_without_times_is_kept_as_it_is():
    landmark = '{"title": "Beffroi Hôtel de Ville",  "licence": "CC0"}\n'  # its own spacing

    assert stripped(landmark) == landmark
    assert stripped("not json\n") == "not json\n"
