"""The extension's facts guard: values must survive a rewrite as written."""

from secondthought.t5_rewriter import keeps_values


def test_unchanged_values_pass():
    assert keeps_values(
        "This stupid invoice for $4,500 is due on March 3.",
        "This invoice for $4,500 is due on March 3.",
    )


def test_number_written_as_a_word_is_caught():
    # The evaluation treats these as equal; the extension must not.
    assert not keeps_values(
        "The damn report has 12 errors and is due Friday at 5pm.",
        "The report has twelve errors and is due Friday at 5pm.",
    )


def test_reformatted_or_dropped_values_are_caught():
    assert not keeps_values("It went from 2.5% to 4%.", "It went from 2,5% to 4%.")
    assert not keeps_values("Send it by 10am tomorrow.", "Send it soon.")


def test_capitalisation_is_ignored():
    assert keeps_values("see you friday at 5pm", "See you Friday at 5pm.")


def test_text_without_values_passes():
    assert keeps_values("This report is garbage.", "This report is not good.")
