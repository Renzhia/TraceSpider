"""What HarnessFix counts as an exception in a compiled trace.

The red `exception` badge on a turn card is not the paper's `Execution Status` (that one is
success/failure/timeout/blocked, inferred per step); it is "this turn holds an `ExceptionEvent`",
and in a mini-swe-agent trace the only signal available is the free-text tool output. Matching the
words `traceback`/`exception` anywhere in that text made 11 of one run's 21 exceptions plain
`cat -n` listings — the file merely imported `jinja2.exceptions`. The rule is a failure *shape*
now, so both directions are pinned here.
"""
import pytest

from m1_local.studio import analyzer

htir, reason = analyzer.harnessfix_import()
pytestmark = pytest.mark.skipif(htir is None, reason=reason)


def test_reading_source_that_mentions_exceptions_is_not_a_failure():
    listing = ("Here's the result of running `cat -n` on /app/lib/ansible/x.py: "
               "    1\tfrom jinja2.exceptions import UndefinedError\n"
               "    2\t# Timeout in seconds\n"
               "    3\ttimeout = 30")
    assert htir._looks_like_exception(listing, "") is False


def test_indented_error_in_source_is_not_a_failure():
    source = ("                    error = to_native(e)\n"
              "                    if self._task.ignore_errors:")
    assert htir._looks_like_exception(source, "") is False


def test_a_real_traceback_is_a_failure():
    text = ('Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
            "NameError: name 'x' is not defined")
    assert htir._looks_like_exception(text, "") is True


def test_pytest_exception_line_is_a_failure():
    assert htir._looks_like_exception("E   AssertionError: expected 1", "") is True


def test_structured_log_flag_is_a_failure():
    line = '{"error":{},"exception":true,"msg":"uncaughtException"}'
    assert htir._looks_like_exception(line, "") is True


def test_a_passing_run_is_not_a_failure():
    assert htir._looks_like_exception("collected 12 items\n12 passed in 3.2s", "") is False
