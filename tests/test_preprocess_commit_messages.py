"""Regression tests for commit-message placeholder replacement."""

import pandas as pd
import pytest

from experiment.preprocess_commit_messages import (
    CLEAN_COLUMN,
    ISSUE_PREFIXES,
    MESSAGE_COLUMN,
    preprocess_dataframe,
    clean_commit_message,
)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Fixes BUG-1234", "Fixes BUG-1234"),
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
    "identifier",
    [
        "CAMEL-10", "HBASE-4479", "HIVE-456", "cassandra-21", "FLINK-123",
        "IGNITE-45", "HDFS-490", "YARN-6185", "hadoop-1509", "ZEPPELIN-533",
        "GG-1", "AMQ-123", "GROOVY-7", "SpArK-123", "KAFKA-3051",
        "MAPREDUCE-5531", "ZOOKEEPER-1220", "HDDS-10",
        "HTTPCLIENT-1802", "MCOMPILER-224", "PARQUET-251", "SI-4775",
    ],
)
def test_validated_issue_references(identifier):
    assert clean_commit_message(identifier) == "[ISSUE]"
    assert clean_commit_message(f"See [ {identifier} ].") == "See [ISSUE]."


def test_approved_prefix_count():
    assert len(ISSUE_PREFIXES) == len(set(ISSUE_PREFIXES)) == 37


@pytest.mark.parametrize(
    "identifier",
    [
        "TEZ-2004", "CALCITE-3169", "CALCITE-3170", "ARROW-2141", "THRIFT-144",
        "SUBMARINE-45", "AVRO-1126", "ZK-2757", "SLIDER-875", "ACTIVEMQ-2085",
        "HCATALOG-627", "ARIES-1544", "SMX4-417", "CXF-5449", "ORC-540", "SSHD-268",
    ],
)
def test_phase_two_tracker_references(identifier):
    # Observed IDs with synthetic case and bracket variants.
    for variant in (identifier, identifier.lower(), identifier.capitalize()):
        assert clean_commit_message(variant) == "[ISSUE]"
        assert clean_commit_message(f"[{variant}] Fix") == "[ISSUE] Fix"


@pytest.mark.parametrize(
    ("issue", "description"),
    [
        ("HIVE-6988", ": Hive changes for tez-0.5.x compatibility (Gopal V via Gunther Hagleitner)"),
        ("HIVE-7808", ": Changes to work against Tez-0.5 RC (Siddharth Seth via Gunther Hagleitner)"),
        ("HIVE-13433", ". Fixes for additional incompatible changes in tez-0.8.3. "
                       "(Siddharth Seth, reviewed by Prasanth Jayachandran)"),
    ],
)
def test_observed_tez_version_contexts(issue, description):
    assert clean_commit_message(issue + description) == "[ISSUE]" + description


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("TEZ-7", "[ISSUE]"),
        ("tez-0.8.3", "tez-0.8.3"),
        ("TEZ-2004. Fix execution failure", "[ISSUE]. Fix execution failure"),
        ("[TEZ-7] Test Tez-0.5 RC and tez-0.8.3", "[ISSUE] Test Tez-0.5 RC and tez-0.8.3"),
        ("Fix JAVA-605 in SPARK-123", "Fix JAVA-605 in [ISSUE]"),
        ("HIVE-20383 addresses BUG-108021 and BUG-108287", "[ISSUE] addresses BUG-108021 and BUG-108287"),
        ("CALCITE-3169 Fix compatibility with java-8", "[ISSUE] Fix compatibility with java-8"),
        ("TEZ-2004 Fix UTF-8 handling", "[ISSUE] Fix UTF-8 handling"),
        ("YARN-5538. Apply SLIDER-875 to yarn-native-services.",
         "[ISSUE]. Apply [ISSUE] to yarn-native-services."),
    ],
)
def test_refined_issue_boundaries_and_mixed_content(original, expected):
    assert clean_commit_message(original) == expected


@pytest.mark.parametrize("identifier", [
    "JAVA-605", "java-8", "java-9", "BUG-108021", "BUG-108287", "JIRA-1266",
    "MR-187", "MR-279", "JDK-8232167", "jdk-11", "KIP-19", "FLIP-6", "IEP-12", "T-7",
])
def test_excluded_prefixes_in_prose_and_brackets(identifier):
    message = f"See {identifier} and [{identifier}]"
    assert clean_commit_message(message) == message


@pytest.mark.parametrize(
    "message",
    [
        "Change the default encoding of source file to UTF-8",
        "Use UTF-8 as the default encoding",
        "removed JavaDoc erroneously stating UTF-16 BOM will be written",
        "ninja fix cassandra-stress pre-2.1.1 compatibility",
        "Remove post-2.1 dead schema migrations and columns",
        "Fix problems with missing files/dependencies with cdh-4 distribution.",
        "Fix hadoop-3.0 profile compile",
        "ignite-gg-8.0.2.ea2 fix query test",
        "sp-25 minor",
        "[hotfix] Improve Flip-6 component logging",
        "Use ISO-8601, AES-256, SHA-256 and AMQP-1.0",
        "Discuss KIP-19, FLIP-6 and IEP-12",
        "Merge sprint-25-6.2.0 into gg-6.5.1-sp28-p1-qry_cache",
        "cassandra-2.1 and ignite-gg-8.0.0.ea1",
        "Apply HIVE-15212.17.patch",
        "[UTF-8] [hadoop-3.0] [BUG-123] [H-5438] C-8789 UNKNOWN-42",
        "Preserve [ISSUE], [EMAIL] and [URL]",
        "Fix compat with hadoop-1 in mapreduce",
        "Compile against Hadoop-1 profile",
        "Call MiniMrShim.getConfiguration() on hadoop-2",
        "Remove MiniLlapCluster from shim layer after hadoop-1\nremoval.",
        "Use jdk-11 with httpclient-3.0.1",
        "Hadoop-2 test failures related to quick stats",
        "Allow testing of both hadoop-1 and hadoop-2 for precommits",
    ],
)
def test_technical_and_uncertain_identifiers_are_preserved(message):
    assert clean_commit_message(message) == message


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("HBASE-4479. Fix test failure", "[ISSUE]. Fix test failure"),
        ("SPARK-123 Fix UTF-8 serialization", "[ISSUE] Fix UTF-8 serialization"),
        ("[SPARK-123] Fix serialization for UTF-8", "[ISSUE] Fix serialization for UTF-8"),
        ("Fix UTF-8 handling in HADOOP-1509", "Fix UTF-8 handling in [ISSUE]"),
        ("Fix SPARK-123 and HIVE-456", "Fix [ISSUE] and [ISSUE]"),
        (
            "HADOOP-1509 Fix compatibility with hadoop-3.0",
            "[ISSUE] Fix compatibility with hadoop-3.0",
        ),
        (
            "HIVE-123 Fix ISO-8601 parsing and AES-256 configuration",
            "[ISSUE] Fix ISO-8601 parsing and AES-256 configuration",
        ),
        (
            "Fix UTF-16 handling. See https://example.com/SPARK-123",
            "Fix UTF-16 handling. See [URL]",
        ),
        (
            "Merge branch 'ignite-gg-8.0.2.ea2' into feature-SPARK-123-fix",
            "Merge branch 'ignite-gg-8.0.2.ea2' into feature-[ISSUE]-fix",
        ),
        ("HIVE-8265: Build failure on hadoop-1", "[ISSUE]: Build failure on hadoop-1"),
        (
            "HIVE-8758: Fix hadoop-1 build [Spark Branch]",
            "[ISSUE]: Fix hadoop-1 build [Spark Branch]",
        ),
        # Without a software cue the default single-digit issue policy applies.
        ("See HADOOP-1 and HADOOP-2.", "See [ISSUE] and [ISSUE]."),
        ("", ""),
        (None, ""),
        (pd.NA, ""),
    ],
)
def test_issue_replacement_boundaries_and_context(message, expected):
    assert clean_commit_message(message) == expected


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
    ("original", "expected"),
    [
        ("[SPARK-2097][SQL] UDF Support", "[ISSUE][SQL] UDF Support"),
        ("[CAMEL-3295][CAMEL-3398] Fix injection in camel-blueprint",
         "[ISSUE][ISSUE] Fix injection in camel-blueprint"),
        ("[FLINK-13096][Deployment/YARN]Typo in Utils",
         "[ISSUE][Deployment/YARN]Typo in Utils"),
        ("[SQL][SPARK-123][API] Fix", "[SQL][ISSUE][API] Fix"),
        ("add [get|set][row|key]cacheSavePeriod to JMX",
         "add [get|set][row|key]cacheSavePeriod to JMX"),
        ("new int[3][2]", "new int[3][2]"),
        ("matrix[i][j][k] = table[row][column]", "matrix[i][j][k] = table[row][column]"),
        ("See [guide][missing] and [guide][]", "See [guide][missing] and [guide][]"),
        ("See [guide][ref]\n[ref]: not a valid definition",
         "See [guide][ref]\n[ref]: not a valid definition"),
        ("[SQL][API] Fix\n[unused]: https://example.com",
         "[SQL][API] Fix\n[unused]: [URL]"),
    ],
)
def test_unresolved_adjacent_brackets_preserve_content(original, expected):
    assert clean_commit_message(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("See the [migration guide][guide] for details.\n\n[guide]: https://example.com/migration",
         "See the migration guide [URL] for details."),
        ('[Guide]: <https://example.com/docs> "Title"\nSee [details][GUIDE].',
         "See details [URL]."),
        ("See [guide][ Ref  Label ] and [API][ref label].\n[REF LABEL]: https://example.com",
         "See guide [URL] and API [URL]."),
        ("[guide][]\n[guide]: https://example.com", "guide [URL]"),
        ("See [https://example.com][guide].\n[guide]: https://example.com", "See [URL]."),
        ("See [docs][ref].\n[ref]: docs/guide.md", "See docs."),
        ("See [SPARK-2097][guide] or contact dev@example.com.\n[guide]: https://example.com/HIVE-123",
         "See [ISSUE] [URL] or contact [EMAIL]."),
        ("[guide]: https://example.com\nSee [migration][guide] and [inline](https://example.com).",
         "See migration [URL] and inline [URL]."),
        ("[IMG]: https://example.com/image.png\n![Screenshot][img] Fix rendering.",
         "Fix rendering."),
        ("See [docs][ref]\n![Screenshot][REF]\n[ref]: https://example.com",
         "See docs [URL]"),
        ("[SPARK-2097][SQL] See [docs][ref].\n[ref]: https://example.com",
         "[ISSUE][SQL] See docs [URL]."),
    ],
)
def test_defined_markdown_references(original, expected):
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
