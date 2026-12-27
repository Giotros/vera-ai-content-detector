"""Plain text summaries for VERA scores.

Standalone helper with no dependencies. It mirrors the verdict thresholds
used by detector_engine.py so a score reads the same wherever it is shown.
"""


def classify(score):
    """Return the verdict label for a score between 0 and 1."""
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be between 0 and 1")
    if score >= 0.75:
        return "Likely AI-Generated"
    if score >= 0.55:
        return "Possibly AI-Generated"
    if score >= 0.35:
        return "Uncertain"
    return "Likely Authentic"


def format_summary(score, checks=None):
    """Format a score, and optionally per-check scores, as plain text."""
    lines = ["Score: {:.2f}".format(score), "Verdict: " + classify(score)]
    if checks:
        lines.append("Checks, strongest signal first:")
        for name, value in sorted(checks.items(), key=lambda item: -item[1]):
            lines.append("  {}: {:.2f}".format(name, value))
    return "\n".join(lines)
