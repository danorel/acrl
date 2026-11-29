import pytest

from environments.rendering import render_milestones


def test_milestones_cover_start_and_every_fraction():
    assert render_milestones(20, 0.1) == {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20}
    assert render_milestones(20, 0.25) == {0, 5, 10, 15, 20}
    assert render_milestones(3, 0.1) == {0, 1, 2, 3}  # fewer evaluations than milestones: show every evaluation


def test_invalid_fraction_is_rejected():
    with pytest.raises(ValueError):
        render_milestones(10, 0)
