"""Regression tests for commit-message placeholder replacement."""

import pandas as pd
import pytest

from experiment.preprocess_commit_messages import (
    CLEAN_COLUMN,
    MESSAGE_COLUMN,
    preprocess_dataframe,
    clean_commit_message,
)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Fixes BUG-1234", "Fixes [ISSUE]"),
        (
            "Resolves SPARK-6026 and HADOOP-123",
            "Resolves [ISSUE] and [ISSUE]",
        ),
        (
            "See (SPARK-6026) for details.",
            "See ([ISSUE]) for details.",
        ),
        ("[SPARK-123] Fix serialization", "[ISSUE] Fix serialization"),
        (
            "Fix parser. See [SPARK-123](https://issues.apache.org/jira/browse/SPARK-123)",
            "Fix parser. See [ISSUE] [URL]",
        ),
        (
            "See https://issues.apache.org/jira/browse/SPARK-123 for details.",
            "See [URL] for details.",
        ),
        ("SPARK_123 is not a Jira issue ID", "SPARK_123 is not a Jira issue ID"),
        ("SPARK-123", "[ISSUE]"),
    ],
)
def test_issue_ids_are_replaced_through_complete_pipeline(original, expected):
    assert clean_commit_message(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            "Contact admin@example.com for details",
            "Contact [EMAIL] for details",
        ),
        ("Applied patch by dev@example.com", "Applied patch by [EMAIL]"),
        (
            "The author is John <john@example.com>",
            "The author is John [EMAIL]",
        ),
        (
            "Chris Egerton <  email@example.com  >",
            "Chris Egerton [EMAIL]",
        ),
        (
            "The change was reviewed by reviewer@example.com",
            "The change was reviewed by [EMAIL]",
        ),
        (
            "Send email to registration@example.com.",
            "Send email to [EMAIL].",
        ),
        (
            "first@example.com and second@example.com",
            "[EMAIL] and [EMAIL]",
        ),
        ("admin@example.com", "[EMAIL]"),
    ],
)
def test_emails_are_replaced_through_complete_pipeline(original, expected):
    assert clean_commit_message(original) == expected


def test_issue_email_and_url_replacements_interact_without_corruption():
    original = (
        "Contact dev@example.com about SPARK-6026 at "
        "https://issues.apache.org/jira/browse/SPARK-6026."
    )

    assert clean_commit_message(original) == (
        "Contact [EMAIL] about [ISSUE] at [URL]."
    )


def test_removed_metadata_and_code_content_are_not_replaced():
    message = (
        "Keep this explanation.\n"
        "Signed-off-by: Developer <dev@example.com>\n"
        "```text\n"
        "SPARK-6026 dev@example.com\n"
        "```"
    )

    assert clean_commit_message(message) == "Keep this explanation."


def test_meaningful_parentheses_and_url_only_behavior_remain_intact():
    assert clean_commit_message("See (SPARK-6026) for details.") == (
        "See ([ISSUE]) for details."
    )
    assert clean_commit_message("https://example.com/SPARK-6026") == ""


def test_placeholder_replacement_is_deterministic():
    message = "Fix SPARK-6026; contact dev@example.com."

    first = clean_commit_message(message)
    second = clean_commit_message(message)

    assert first == second == "Fix [ISSUE]; contact [EMAIL]."


def test_schema_preserves_original_and_unrelated_columns():
    original = pd.DataFrame(
        {
            "commit_id": ["a", "b"],
            "project": ["apache/test", "apache/test"],
            MESSAGE_COLUMN: [
                "Fix SPARK-6026",
                "Contact dev@example.com",
            ],
            "unrelated": [1, 2],
            "commit_message_clean_v2": ["stale", "stale"],
            "commit_message_clean_v3": ["stale", "stale"],
        }
    )

    processed = preprocess_dataframe(original)

    assert processed[MESSAGE_COLUMN].equals(original[MESSAGE_COLUMN])
    assert processed["unrelated"].equals(original["unrelated"])
    assert [
        column
        for column in processed.columns
        if column.startswith("commit_message_clean")
    ] == [CLEAN_COLUMN]
    assert "commit_message_clean_v2" not in processed
    assert "commit_message_clean_v3" not in processed
    assert processed[CLEAN_COLUMN].tolist() == [
        "Fix [ISSUE]",
        "Contact [EMAIL]",
    ]


@pytest.mark.parametrize(
    "original",
    [
        "Signed-off-by: Developer <dev@example.com>",
        "Signed-off-by Developer <dev@example.com>",
        "Signed off by : Developer <dev@example.com>",
        "Signed-off Duo Zhang, Anoop Sam John <one@example.com, two@example.com>",
        "Signed-off: Developer <dev@example.com>",
        "Signed off: Developer <dev@example.com>",
    ],
)
def test_confirmed_signed_off_variations_are_removed_as_complete_lines(original):
    assert clean_commit_message(original) == ""


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            "Signed off the release after testing.",
            "Signed off the release after testing.",
        ),
        (
            "The patch was reviewed by the test harness.",
            "The patch was reviewed by the test harness.",
        ),
        (
            "Patch by reviewer@example.com was applied.",
            "Patch by [EMAIL] was applied.",
        ),
        (
            "Reviewed by the benchmark output.",
            "Reviewed by the benchmark output.",
        ),
        (
            "The code was signed-off by the release process.",
            "The code was signed-off by the release process.",
        ),
    ],
)
def test_ambiguous_attribution_prose_is_preserved(original, expected):
    assert clean_commit_message(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            "Screenshots (if appropriate)![](screenshot.png)",
            "Screenshots (if appropriate)",
        ),
        (
            "![Screenshot](image.png) Fix the rendering issue.",
            "Fix the rendering issue.",
        ),
        (
            '![Screenshot](image.png "Title") Fix the rendering issue.',
            "Fix the rendering issue.",
        ),
        (
            "Before ![one](one.png) and ![two](two.png) after.",
            "Before and after.",
        ),
        (
            "![Screenshot][image-ref]\n[image-ref]: image.png",
            "",
        ),
        (
            "![Screenshot](https://example.com/image.png) Fix the issue.",
            "Fix the issue.",
        ),
    ],
)
def test_markdown_images_are_removed_without_url_placeholders(original, expected):
    assert clean_commit_message(original) == expected


@pytest.mark.parametrize(
    "original",
    [
        "See [guide](https://example.com) for details.",
        "This is important! [brackets] remain ordinary text.",
    ],
)
def test_ordinary_markdown_links_and_brackets_remain_unchanged(original):
    expected = {
        "See [guide](https://example.com) for details.":
            "See guide [URL] for details.",
        "This is important! [brackets] remain ordinary text.":
            "This is important! [brackets] remain ordinary text.",
    }[original]

    assert clean_commit_message(original) == expected


def test_clickable_markdown_image_and_ordinary_link():
    assert clean_commit_message(
        "Fix rendering. [![Screenshot](image.png)](https://example.com) "
        "See [guide](https://example.com/docs)."
    ) == "Fix rendering. See guide [URL]."


def test_html_images_and_literal_example():
    assert clean_commit_message(
        'Fix rendering. <IMG height=40 src="https://example.com/image.png"/> '
        'See https://example.com/docs'
    ) == "Fix rendering. See [URL]"
    assert clean_commit_message(
        'Calling `img("http://www.google.com")` returns '
        '`"<img src=\'http://www.google.com\' />"`.'
    ) == 'Calling img("[URL]") returns "<img src=\'[URL]\' />".'


def test_placeholder_bullet_and_line_boundary():
    assert clean_commit_message(
        "Meaningful answer.\n* Put link here, and add [ZEPPELIN-*Jira number*] "
        "in PR title, eg. [ZEPPELIN-533]\nKeep this explanation."
    ) == "Meaningful answer.\nKeep this explanation."
    assert clean_commit_message("username squito\n./dev/run-tests\ntestOnly Suite") == (
        "username squito\n./dev/run-tests\ntestOnly Suite"
    )
