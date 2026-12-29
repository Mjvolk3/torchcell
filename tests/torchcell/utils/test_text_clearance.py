# tests/torchcell/utils/test_text_clearance.py
# [[tests.torchcell.utils.test_text_clearance]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/utils/test_text_clearance.py
"""The clearance rule, tested on figures whose geometry is known exactly.

Every case below places text at a measured distance from a line and asserts the
measured gap, not merely that something was reported: a checker that fires on
everything passes a "it found the bad one" test and is useless.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from torchcell.utils import assert_text_clearance, text_clearance_findings  # noqa: E402

MM_PER_IN = 25.4


@pytest.fixture
def square_axes():
    """A 2 x 2 inch figure holding one axes that is exactly 1 x 1 inch of it.

    Data coordinates run 0 to 1 over that inch, so 1 data unit is 25.4 mm and a
    distance in millimeters converts by dividing by 25.4. The axes box itself
    (the four spines) is the line everything is measured against.
    """
    fig = plt.figure(figsize=(2.0, 2.0), dpi=100)
    ax = fig.add_axes((0.25, 0.25, 0.5, 0.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    yield fig, ax
    plt.close(fig)


def test_text_well_inside_the_box_is_clear(square_axes):
    fig, ax = square_axes
    ax.text(0.5, 0.5, "clear", ha="center", va="center", fontsize=6)
    assert text_clearance_findings(fig) == []


def test_text_crossing_a_spine_is_reported(square_axes):
    fig, ax = square_axes
    # Centered on the left spine, so the glyphs sit on the line.
    ax.text(0.0, 0.5, "crossing", ha="center", va="center", fontsize=6)
    findings = text_clearance_findings(fig)
    assert len(findings) == 1
    assert "'crossing'" in findings[0]
    assert "0.00 mm" in findings[0]


def test_the_reported_gap_is_the_measured_gap(square_axes):
    """The number in the finding is the distance, to within a hundredth of a mm.

    The label is placed near the top spine, its gap read straight off the drawn
    figure, and the checker asked for the same quantity. A checker that only
    said "too close" would pass a weaker test and could be wrong by a factor.
    """
    fig, ax = square_axes
    text = ax.text(0.5, 0.945, "near", ha="center", va="center", fontsize=6)
    fig.canvas.draw()
    ink = text.get_window_extent(renderer=fig.canvas.get_renderer())
    # The spine is a stroke of its own width, centered on the axes edge, and the
    # gap is measured to the EDGE of that stroke, not to its center.
    half_stroke_mm = ax.spines["top"].get_linewidth() / 2.0 / 72.0 * MM_PER_IN
    gap_mm = (ax.bbox.y1 - ink.y1) / fig.dpi * MM_PER_IN - half_stroke_mm
    assert 0.0 < gap_mm < 0.4, f"the fixture no longer sets up the case: {gap_mm}"

    findings = text_clearance_findings(fig, min_mm=0.4)
    assert len(findings) == 1
    assert f"{gap_mm:.2f} mm" in findings[0]
    # Below the measured gap the same figure is clean.
    assert text_clearance_findings(fig, min_mm=gap_mm - 0.01) == []


def test_legend_entries_are_not_reported(square_axes):
    """A framed legend lays its own text out; reporting it would report always."""
    fig, ax = square_axes
    ax.plot([0.2, 0.8], [0.2, 0.8], label="series")
    ax.legend(loc="center", fontsize=6, frameon=True)
    assert text_clearance_findings(fig) == []


def test_a_frameless_axes_draws_no_line(square_axes):
    """Text on a spine of an axes with the frame off is clear: nothing is drawn."""
    fig, ax = square_axes
    ax.text(0.0, 0.5, "crossing", ha="center", va="center", fontsize=6)
    ax.set_axis_off()
    assert text_clearance_findings(fig) == []


def test_a_label_overrunning_its_own_frame_is_reported(square_axes):
    """The case this check exists for: a label whose ink reaches its own box.

    A mathtext superscript raises the ink above the line the padding was
    budgeted for, so the box drawn from the text's own extent is too tight.
    """
    fig, ax = square_axes
    ax.text(
        0.5,
        0.5,
        r"ARO7$^{G141S}$",
        ha="center",
        va="center",
        fontsize=6,
        bbox={"boxstyle": "round,pad=0.0", "fc": "white", "ec": "0.5", "lw": 0.5},
    )
    findings = text_clearance_findings(fig)
    assert len(findings) == 1
    assert "its own frame" in findings[0]


def test_assert_raises_and_names_every_finding(square_axes):
    fig, ax = square_axes
    ax.text(0.0, 0.3, "one", ha="center", va="center", fontsize=6)
    ax.text(0.0, 0.7, "two", ha="center", va="center", fontsize=6)
    with pytest.raises(ValueError) as caught:
        assert_text_clearance(fig)
    message = str(caught.value)
    assert "2 label(s)" in message
    assert "'one'" in message
    assert "'two'" in message
