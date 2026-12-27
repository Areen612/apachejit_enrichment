"""URL audit classification for removed embedded images."""

from experiment import preprocess_commit_messages as cleaner
from investigation.investigate_url_cleaning import (
    classify_disappearance,
    trace_cleaning_stages,
)


def test_html_image_disappearance_is_explained():
    message = 'Fix rendering. <img src="https://example.com/image.png"> Done.'
    trace = trace_cleaning_stages(message, cleaner)

    assert trace["replayed_cleaned"] == trace["expected_cleaned"]
    assert classify_disappearance(
        message, trace["expected_cleaned"], trace["stages"]
    ) == ("html_image_removed_before_url_replacement", "html_image_removal")


def test_replay_uses_production_issue_recognition_after_urls():
    message = (
        "[UTF-8] [SPARK-123] Fix hadoop-1 build on hadoop-3.0. "
        "See https://example.com/HIVE-456"
    )
    trace = trace_cleaning_stages(message, cleaner)
    assert trace["replayed_cleaned"] == trace["expected_cleaned"] == (
        "[UTF-8] [ISSUE] Fix hadoop-1 build on hadoop-3.0. See [URL]"
    )


def test_replay_of_refined_tracker_policy():
    trace = trace_cleaning_stages(
        "[TEZ-2004] Support Tez-0.5 RC with JDK-8232167. See https://example.com/ARROW-2141",
        cleaner,
    )
    assert trace["replayed_cleaned"] == trace["expected_cleaned"] == (
        "[ISSUE] Support Tez-0.5 RC with JDK-8232167. See [URL]"
    )
