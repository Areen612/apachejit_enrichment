"""
ApacheJIT Final Commit-Message Cleaning Pipeline
================================================

Input:
    outputs/apachejit_enriched_v2.parquet
    outputs/samples/apachejit_enriched_v2_sample_150.csv

Final cleaned outputs:
    outputs/apachejit_commit_messages_preprocessed.parquet
    outputs/apachejit_commit_messages_preprocessed.csv
    outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv

The original commit_message column is preserved.
The final cleaned column is commit_message_clean.
Any previous intermediate cleaned-message columns are removed from the
processed output before this column is generated from commit_message.

Cleaning strategy:
    1. Normalize Unicode characters and line endings.
    2. Remove invisible control and formatting characters.
    3. Remove recognized metadata trailers; replace URLs with [URL], email
       addresses with [EMAIL], and issue identifiers with [ISSUE].
    4. Remove complete Markdown image expressions, fenced code blocks, and
       identifiable inline code snippets.
    5. Remove identifiable diffs, logs, stack traces, and configuration dumps.
    6. Remove squashed commit-history sections and PR-template prompts.
    7. Preserve developer-written explanations, test descriptions, and benchmark results.
    8. Remove known placeholders and empty template sections.
    9. Normalize whitespace.

The original commit_message column is preserved, and the final cleaned
column is written using the stable output filenames above.
"""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

# Determine the project root from the location of this script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define input and output directories.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = OUTPUT_DIR / "samples"

# Full dataset input.
FULL_INPUT_PATH = OUTPUT_DIR / "apachejit_enriched_v2.parquet"

# Full dataset outputs.
FULL_PARQUET_OUTPUT = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.parquet"
)

FULL_CSV_OUTPUT = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.csv"
)

# Existing 150-row sample input.
SAMPLE_INPUT_PATH = (
    SAMPLES_DIR / "apachejit_enriched_v2_sample_150.csv"
)

# Sample CSV output.
SAMPLE_CSV_OUTPUT = (
    SAMPLES_DIR
    / "apachejit_commit_messages_preprocessed_sample_150.csv"
)

# Sample Parquet output.
SAMPLE_PARQUET_OUTPUT = (
    SAMPLES_DIR
    / "apachejit_commit_messages_preprocessed_sample_150.parquet"
)

# Dataset column names.
MESSAGE_COLUMN = "commit_message"
PROJECT_COLUMN = "project"
CLEAN_COLUMN = "commit_message_clean"


# ==================================================
# 2. REGULAR EXPRESSIONS
# ==================================================

# Cross-project references are common. Only use validated tracker prefixes.
ISSUE_PREFIXES = (
    "CAMEL", "HBASE", "HIVE", "CASSANDRA", "FLINK", "IGNITE",
    "HDFS", "YARN", "HADOOP", "ZEPPELIN", "GG", "AMQ", "GROOVY",
    "SPARK", "KAFKA", "MAPREDUCE", "ZOOKEEPER", "HDDS",
    # Visible references corroborated by tracker links in the prefix review.
    "HTTPCLIENT", "MCOMPILER", "PARQUET", "SI",
    # Additional trackers approved after reviewing the Phase 2 occurrences.
    "TEZ", "CALCITE", "ARROW", "THRIFT", "SUBMARINE", "AVRO", "ZK",
    "SLIDER", "ACTIVEMQ", "HCATALOG", "ARIES", "SMX4", "CXF", "ORC", "SSHD",
)

# Consume brackets only when they enclose a single ID. A numeric component
# after a dot indicates a possible version or patch filename, unlike a full stop.
ISSUE_PATTERN = re.compile(
    r"(?P<bracket>\[\s*)?"
    rf"(?P<identifier>\b(?:{'|'.join(ISSUE_PREFIXES)})-\d+\b)(?!\.\d)"
    r"(?(bracket)\s*\])",
    re.IGNORECASE,
)

# Only protect Hadoop major-version shorthand with local software context.
HADOOP_VERSION_BEFORE = re.compile(
    r"\b(?:compat(?:ibility)? with|(?:compile|compilation) (?:with|against)|"
    r"(?:builds?|failure|failed|jobs|\w+\(\)) on|(?:broken|hangs) with|itests for|"
    r"profiles? \(like|testing of both(?: hadoop-1 and)?)[ \t]+\Z",
    re.IGNORECASE,
)
HADOOP_VERSION_AFTER = re.compile(
    r"(?:[ \t]+(?:build|profile|support|compatibility|test failures)|\s+removal)\b",
    re.IGNORECASE,
)

# Match HTTP, HTTPS, and www URLs.
# Trailing punctuation is handled conservatively because URLs
# may appear inside Markdown links or normal sentences.
URL_PATTERN = re.compile(
    r"""
    \b
    (?:
        https?://
        |
        www\.
    )
    [^\s<>"')\]]+
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

# Match email addresses.
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

ISSUE_PLACEHOLDER = "[ISSUE]"
EMAIL_PLACEHOLDER = "[EMAIL]"

# Recognized metadata trailers that do not describe the change itself.
# These are removed when they appear as complete lines.
METADATA_PATTERNS = [
    re.compile(r"^\s*git-svn-id\s*:.*$", re.IGNORECASE),
    # Signed-off attribution appears in several complete-line forms in the
    # ApacheJIT source data. Keep these anchored to the start of the line so
    # ordinary prose containing the words is not removed.
    re.compile(r"^\s*Signed-off-by\b.*$", re.IGNORECASE),
    re.compile(r"^\s*Signed\s+off\s+by\b.*$", re.IGNORECASE),
    re.compile(r"^\s*Signed-off\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Signed\s+off\s*:.*$", re.IGNORECASE),
    re.compile(
        r"^\s*Signed-off\s+(?=.*(?:<[^>\n]+>|"
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})).*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*Co-authored-by\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Reviewed-by\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Change-Id\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Differential Revision\s*:.*$", re.IGNORECASE),
]

# Recognized PR-template headings.
# These headings help identify empty template sections after Markdown
# heading markers have been removed.
PR_TEMPLATE_HEADINGS = {
    "what is this pr for",
    "what type of pr is it",
    "what is the jira issue",
    "what changes were proposed in this pull request",
    "why are the changes needed",
    "why is this change necessary",
    "how was this patch tested",
    "how should this be tested",
    "does this pr introduce any user-facing change",
    "does this change require a documentation update",
    "does this pr need documentation",
    "is there anything else we should know",
    "todos",
    "todo",
    "screenshots",
    "questions",
    "references",
    "related issues",
    "related issue",
    "additional notes",
    "additional information",
}

# Template headings that should be removed when their sections are empty.
# A heading with actual content is retained.
EMPTY_TEMPLATE_HEADINGS = {
    "screenshots",
    "questions",
    "todos",
    "todo",
    "references",
    "related issues",
    "related issue",
    "additional notes",
    "additional information",
}

# Placeholder instructions that do not contain actual PR information.
# These patterns are intentionally specific to avoid removing
# meaningful descriptions written by developers.
PLACEHOLDER_PATTERNS = [
    re.compile(
        r"^\s*put link here\b.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*add (?:a )?link here\b.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*insert (?:a )?link here\b.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*describe (?:the )?(?:changes|screenshots) here\b.*$",
        re.IGNORECASE,
    ),
]


# ==================================================
# 3. METADATA AND TEMPLATE DETECTION
# ==================================================

def is_metadata_line(line: str) -> bool:
    """
    Determine whether a line contains a recognized metadata trailer.

    Metadata trailers such as git-svn-id, Signed-off-by, and Change-Id
    usually contain repository or contributor information rather than
    information about the defect or implemented change.

    Args:
        line: A single line from the original commit message.

    Returns:
        True if the line matches a recognized metadata pattern.
        False otherwise.
    """

    return any(
        pattern.match(line)
        for pattern in METADATA_PATTERNS
    )


def remove_metadata_lines(text: str) -> str:
    """
    Remove recognized metadata lines from a commit message.

    Only complete lines matching the metadata patterns are removed.
    The remaining message content is preserved.

    Args:
        text: Normalized commit message.

    Returns:
        Commit message without recognized metadata trailers.
    """

    return "\n".join(
        line
        for line in text.split("\n")
        if not is_metadata_line(line)
    )


def remove_placeholder_lines(text: str) -> str:
    """
    Remove predefined PR-template placeholder instructions.

    Examples:
        Put link here, and add the issue reference
        Add link here
        Describe changes here

    Actual developer-written descriptions and answers are retained.

    Args:
        text: Commit message after Markdown cleanup.

    Returns:
        Commit message without recognized placeholder instructions.
    """

    kept_lines = []

    for line in text.split("\n"):

        is_placeholder = any(
            pattern.match(line)
            for pattern in PLACEHOLDER_PATTERNS
        )

        if not is_placeholder:
            kept_lines.append(line)

    return "\n".join(kept_lines)


# ==================================================
# 4. NON-PROSE CONTENT CLEANING
# ==================================================

FENCED_BLOCK_PATTERN = re.compile(
    r"(?ms)^[ \t]{0,3}(```+|~~~+)[^\n]*\n.*?^[ \t]{0,3}\1[ \t]*$"
)

INLINE_CODE_PATTERN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")

SQUASHED_HISTORY_PATTERN = re.compile(
    r"(?im)^\s*(?:"
    r"(?:closes|fixes|resolves)\s+#?\d+.*(?:squash|following commits)"
    r"|squashes the following commits"
    r"|the following commits were squashed"
    r"|squashed commit history"
    r")\s*:?.*$"
)

DIFF_START_PATTERN = re.compile(
    r"^\s*(?:diff --git\s|Index:\s+\S+|@@\s+-?\d|"
    r"\+\+\+\s+(?:[ab]/|\S)|---\s+(?:[ab]/|\S)|"
    r"index\s+[0-9a-f]{6,}|new file mode\s+\d+|deleted file mode\s+\d+|"
    r"similarity index\s+\d+%|rename (?:from|to)\s+|\\ No newline at end)"
)

STACK_TRACE_PATTERN = re.compile(
    r"^\s*(?:at\s+[\w.$<>]+\([^)]*\)|"
    r"Caused by:|Suppressed:|Traceback \(most recent call last\):|"
    r"[\w.]+(?:Error|Exception):)"
)

LOG_PATTERN = re.compile(
    r"(?i)^\s*(?:"
    r"\[ERROR\]|\[WARNING\]|\[INFO\]|ERROR:|WARNING:|"
    r"BUILD (?:FAILURE|SUCCESS)|FAILED:|"
    r"FAILURE: Build failed|"
    r"at\s+[\w.$<>]+\("
    r")"
)

CONFIG_PATTERN = re.compile(
    r"(?i)^\s*(?:"
    r"(?:ldap|shiro|oauth|ssl|tls|jdbc|hadoop|spark)\.[\w.-]+\s*[=:]|"
    r"(?:bindPassword|password|secret|clientSecret)\s*[=:]|"
    r"<(?:configuration|property|bean|entry)\b"
    r")"
)

AUTHOR_OR_REVIEW_METADATA_PATTERN = re.compile(
    r"(?i)^\s*(?:author|reviewable|reviewed by|review link)\s*:\s*.*$"
)


def is_code_like_inline(value: str) -> bool:
    """Identify inline content that is disposable or safely simplifiable.

    Punctuation alone is not enough to classify inline content as disposable.
    Method references, filenames, paths, configuration values, comparisons,
    and other ambiguous technical expressions are preserved by default.
    """
    value = value.strip()

    if not value:
        return False

    if _is_procedural_command(value):
        return True

    if _is_implementation_statement(value):
        return True

    assignment = _assignment_match(value)
    if assignment:
        # Dotted assignments are generally configuration settings. Preserve
        # both their key and value rather than simplifying the expression.
        if "." in assignment.group("name"):
            return False

        # Comparisons are meaningful technical context, not disposable code.
        if re.search(r"(?:==|!=|<=|>=|(?<![=!<>])[<>])", assignment.group("value")):
            return False

        # Simple assignments can be reduced to their identifier; complex
        # assignments are implementation detail unless they match a case
        # handled above.
        return True

    return False


def _assignment_match(value: str):
    """Return a simple assignment match, excluding comparison operators."""
    return re.match(
        r"^(?P<name>[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)"
        r"\s*=\s*(?P<value>.+)$",
        value.strip(),
    )


def _is_procedural_command(value: str) -> bool:
    """Identify commands that are normally instructions rather than context."""
    lowered = value.strip().lower()

    if re.match(r"^(?:cd|find|grep|rg|ls|pwd)\b", lowered):
        return True

    build_or_test = re.match(
        r"^(?:\./dev/run-tests|mvn|gradle|\./gradlew|sbt|pytest|"
        r"npm(?:\s+run)?|make)\b",
        lowered,
    )
    if not build_or_test:
        return False

    # Keep commands with explicit options or defect/error language: they may
    # themselves be the subject of the defect rather than mere instructions.
    if re.search(
        r"(?:^|\s)--?[\w-]+(?:\s|$)|broken|fail(?:s|ed)?|error|wrong|incorrect",
        lowered,
    ):
        return False

    return bool(
        re.search(r"\b(?:test|tests|check|verify|build|compile|package)\b", lowered)
        or lowered == "./dev/run-tests"
    )


def _is_implementation_statement(value: str) -> bool:
    """Identify obvious source declarations and implementation statements."""
    return bool(
        re.match(
            r"^(?:val|var|let|const)\s+[A-Za-z_$][\w$]*\s*=",
            value,
            re.IGNORECASE,
        )
        or re.match(
            r"^(?:public|private|protected|static|final)\s+.*(?:[({;=])",
            value,
            re.IGNORECASE,
        )
    )


def remove_fenced_code_blocks(text: str) -> str:
    """Remove the contents and delimiters of fenced blocks (backticks or tildes)."""
    text = FENCED_BLOCK_PATTERN.sub("\n", text)
    lines = text.split("\n")
    result = []
    inside_fence = False
    fence_token = None
    for line in lines:
        match = re.match(r"^[ \t]{0,3}(```+|~~~+)", line)
        if match:
            token = match.group(1)
            if not inside_fence:
                inside_fence = True
                fence_token = token
            elif token == fence_token:
                inside_fence = False
                fence_token = None
            continue
        if not inside_fence:
            result.append(line)
    return "\n".join(result)


def remove_inline_code_snippets(text: str) -> str:
    """Remove disposable inline code and simplify trivial assignments."""
    def replace(match):
        content = match.group(1).strip()
        if not is_code_like_inline(content):
            return content

        assignment = _assignment_match(content)
        if assignment and "." not in assignment.group("name"):
            if not re.search(
                r"[()[\]{};]|\b(?:new|lambda)\b|[+*/%]",
                assignment.group("value"),
                re.IGNORECASE,
            ):
                return assignment.group("name")

        return " "

    return INLINE_CODE_PATTERN.sub(replace, text)


def remove_squashed_commit_history(text: str) -> str:
    """Remove appended commit-history sections without removing the PR description."""
    match = SQUASHED_HISTORY_PATTERN.search(text)
    if match:
        text = text[:match.start()]
    return text


def remove_non_prose_lines(text: str) -> str:
    """
    Remove identifiable un-fenced diffs, stack traces, logs, and config dumps.
    Detection is intentionally line-based; ordinary explanatory prose is retained.
    """
    lines = text.split("\n")
    kept = []
    removing_block = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if not removing_block:
                kept.append(line)
            continue

        if DIFF_START_PATTERN.match(line):
            removing_block = True
            continue

        if STACK_TRACE_PATTERN.match(line) or LOG_PATTERN.match(line):
            removing_block = True
            continue

        if CONFIG_PATTERN.match(line):
            removing_block = True
            continue

        if removing_block:
            looks_technical = (
                line.startswith((" ", "\t"))
                or re.match(
                    r"^\s*(?:[+-]|at\s|Caused by:|Suppressed:|[+|-]{1,3}\s|"
                    r"index\s+[0-9a-f]{6,}|new file mode\s+\d+|"
                    r"deleted file mode\s+\d+|similarity index\s+\d+%|"
                    r"rename (?:from|to)\s+|\\ No newline at end|"
                    r"[\w./$-]+\s*[=:]\s*\S)",
                    line,
                    re.I,
                )
                or re.match(r"^\s*(?:\[ERROR\]|\[WARNING\]|\[INFO\])", line, re.I)
            )
            if looks_technical:
                continue
            removing_block = False

        if AUTHOR_OR_REVIEW_METADATA_PATTERN.match(line):
            continue

        kept.append(line)

    # Remove consecutive un-fenced source-code lines. Requiring at least
    # two code-like lines reduces the chance of deleting technical prose.
    code_line_pattern = re.compile(
        r"^\s*(?:"
        r"(?:public|private|protected|static|final|class|interface|enum|def|"
        r"function|import|package|return|const|var|let)\b|"
        r"(?:if|for|while|switch)\s*\(|"
        r"[{};]\s*$|"
        r"\w+\s*=\s*[^=].*[;]$"
        r")"
    )
    compacted = []
    index = 0
    while index < len(kept):
        if code_line_pattern.match(kept[index]):
            end = index
            while end < len(kept) and (
                not kept[end].strip()
                or code_line_pattern.match(kept[end])
                or kept[end].lstrip().startswith((".", ")", "}", "else", "catch", "+", "-"))
            ):
                end += 1
            code_lines = [line for line in kept[index:end] if line.strip()]
            if len(code_lines) >= 2:
                index = end
                continue
        compacted.append(kept[index])
        index += 1

    return "\n".join(compacted)


def remove_pr_template_prompts(text: str) -> str:
    """Remove known PR-template questions while preserving their answers."""
    kept = []
    for line in text.split("\n"):
        if normalize_heading(line) in PR_TEMPLATE_HEADINGS:
            continue
        kept.append(line)
    return "\n".join(kept)


# ==================================================
# 4. MARKDOWN CLEANING
# ==================================================

MARKDOWN_IMAGE_PATTERN = re.compile(
    r"!\[[^\]]*\]\(\s*"
    r"(?:<[^>]+>|[^)\s]+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)

MARKDOWN_IMAGE_REFERENCE_PATTERN = re.compile(
    r"!\[([^\]]*)\]\[([^\]]*)\]"
)
CLICKABLE_MARKDOWN_IMAGE_PATTERN = re.compile(
    r"\[!\[[^\]]*\]\([^\n)]*\)\]\([^\n)]*\)"
)
HTML_IMAGE_PATTERN = re.compile(r"<img\b[^>\n]*>", re.IGNORECASE)
CLICKABLE_HTML_IMAGE_PATTERN = re.compile(
    r"\[\s*<img\b[^>\n]*>\s*\]\([^\n)]*\)", re.IGNORECASE
)

MARKDOWN_REFERENCE_DEFINITION_PATTERN = re.compile(
    r"^\s*\[([^\]]+)\]:\s*"
    r"(<[^>]+>|[^\s]+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*$"
)


def normalize_markdown_reference_label(label: str) -> str:
    """Normalize a Markdown reference label for case-insensitive matching."""
    return re.sub(r"\s+", " ", label.strip()).casefold()


def clean_markdown_line(
    line: str,
    references: dict[str, bool] | None = None,
    used_labels: set[str] | None = None,
) -> str:
    """
    Remove Markdown presentation syntax from a single line.

    The actual text and technical content are retained.

    Examples:
        ### Heading                  -> Heading
        - Task                       -> Task
        * Task                       -> Task
        - [x] Completed task         -> Completed task
        1. First item                -> First item
        > Quoted text                -> Quoted text
        [visible text](https://...)  -> visible text
        **Important**                -> Important
        `someFunction()`             -> someFunction()

    Technical punctuation inside the content is not intentionally removed.

    Args:
        line: A single commit-message line.

    Returns:
        Line with Markdown presentation syntax removed.
    """

    line = line.strip()

    # Remove Markdown heading markers.
    # Example: ### Heading -> Heading
    line = re.sub(
        r"^\s{0,3}#{1,6}\s+",
        "",
        line,
    )

    # Remove Markdown checkbox markers.
    # Examples:
    #   - [x] Task -> Task
    #   - [ ] Task -> Task
    line = re.sub(
        r"^\s*[-*+]\s+\[[ xX]\]\s*",
        "",
        line,
    )

    # Remove ordinary Markdown list markers.
    # Examples:
    #   - Task -> Task
    #   * Task -> Task
    #   + Task -> Task
    line = re.sub(
        r"^\s*[-*+]\s+",
        "",
        line,
    )

    # Remove numbered Markdown list markers.
    # Examples:
    #   1. Task -> Task
    #   2) Task -> Task
    line = re.sub(
        r"^\s*\d+[.)]\s+",
        "",
        line,
    )

    # Remove Markdown blockquote markers.
    # Example: > Quoted text -> Quoted text
    line = re.sub(
        r"^\s*>\s?",
        "",
        line,
    )

    # Remove complete Markdown image expressions before ordinary Markdown
    # links and before URL replacement. Image destinations are intentionally
    # discarded rather than converted to [URL].
    line = CLICKABLE_MARKDOWN_IMAGE_PATTERN.sub("", line)
    line = CLICKABLE_HTML_IMAGE_PATTERN.sub("", line)
    line = MARKDOWN_IMAGE_PATTERN.sub("", line)
    line = MARKDOWN_IMAGE_REFERENCE_PATTERN.sub("", line)

    # Preserve meaningful Markdown link text and represent the destination.
    #
    # [migration guide](https://example.com/migration)
    #     -> migration guide [URL]
    #
    # [https://example.com](https://example.com)
    #     -> [URL]
    def replace_markdown_link(match):
        visible_text = match.group(1).strip()

        # If the visible label is itself a URL, avoid duplicating it.
        if URL_PATTERN.fullmatch(visible_text):
            return "[URL]"

        return f"{visible_text} [URL]"

    line = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        replace_markdown_link,
        line,
    )

    # Adjacent component tags and array indices also look like reference
    # links. Resolve only labels defined in this message.
    def replace_reference_link(match):
        label = normalize_markdown_reference_label(match.group(2) or match.group(1))
        if not references or label not in references:
            return match.group(0)
        if used_labels is not None:
            used_labels.add(label)
        if references[label]:
            return replace_markdown_link(match)
        return match.group(1).strip()

    line = re.sub(
        r"\[([^\[\]]+)\]\[([^\[\]]*)\]",
        replace_reference_link,
        line,
    )

    # Remove Markdown bold formatting.
    # Examples:
    #   **important** -> important
    #   __important__ -> important
    line = re.sub(
        r"(\*\*|__)(.*?)\1",
        r"\2",
        line,
    )

    # Remove Markdown italic formatting.
    # Examples:
    #   *important* -> important
    #   _important_ -> important
    line = re.sub(
        r"(?<!\w)(\*|_)(.*?)\1(?!\w)",
        r"\2",
        line,
    )

    # Remove inline-code delimiters while preserving code content.
    # Example: `someFunction()` -> someFunction()
    line = re.sub(
        r"`+",
        "",
        line,
    )

    return line.strip()


def clean_markdown(text: str) -> str:
    """
    Apply Markdown cleanup to every line in a commit message.

    Processing is performed line by line to preserve paragraph
    boundaries and the original ordering of message content.

    Args:
        text: Commit message.

    Returns:
        Commit message with Markdown presentation syntax removed.
    """

    image_reference_labels = set()

    for match in MARKDOWN_IMAGE_REFERENCE_PATTERN.finditer(text):
        label = match.group(2).strip() or match.group(1).strip()
        if label:
            image_reference_labels.add(
                normalize_markdown_reference_label(label)
            )

    # Collect definitions before resolving links so forward references work.
    # The first definition wins. Keep unused definitions as ordinary text.
    lines = text.split("\n")
    references = {}
    definitions = {}
    for index, line in enumerate(lines):
        definition = MARKDOWN_REFERENCE_DEFINITION_PATTERN.match(line)
        if definition:
            label = normalize_markdown_reference_label(definition.group(1))
            if label:
                destination = definition.group(2).removeprefix("<")
                references.setdefault(label, bool(URL_PATTERN.match(destination)))
                definitions[index] = label

    used_labels = set()
    cleaned_lines = [
        clean_markdown_line(line, references, used_labels) for line in lines
    ]
    return "\n".join(
        line for index, line in enumerate(cleaned_lines)
        if definitions.get(index) not in used_labels
        and definitions.get(index) not in image_reference_labels
    )


def remove_embedded_html_images(text: str) -> str:
    """Remove image tags outside the existing single-backtick inline spans."""
    def clean_segment(segment: str) -> str:
        segment = CLICKABLE_HTML_IMAGE_PATTERN.sub(" ", segment)
        return HTML_IMAGE_PATTERN.sub(" ", segment)

    parts = []
    offset = 0
    for match in INLINE_CODE_PATTERN.finditer(text):
        parts.append(clean_segment(text[offset:match.start()]))
        parts.append(match.group(0))
        offset = match.end()
    parts.append(clean_segment(text[offset:]))
    return "".join(parts)


def normalize_heading(line: str) -> str:
    """
    Normalize a possible PR-template heading for comparison.

    Markdown markers, trailing colons, and parenthetical qualifiers
    are removed before checking whether a line matches a known heading.

    Examples:
        ### Screenshots (if appropriate) -> screenshots
        What is this PR for?              -> what is this pr for?
        Todos:                            -> todos

    Args:
        line: Potential heading line.

    Returns:
        Normalized lowercase heading text.
    """

    heading = line.strip()

    # Remove Markdown heading markers if they are still present.
    heading = re.sub(
        r"^\s{0,3}#{1,6}\s+",
        "",
        heading,
    )

    # Remove parenthetical qualifiers.
    # Example: Screenshots (if appropriate) -> Screenshots
    heading = re.sub(
        r"\s*\([^)]*\)",
        "",
        heading,
    )

    # Remove trailing heading punctuation such as colons and question marks.
    heading = heading.rstrip(":?").strip().lower()

    return heading


def remove_empty_template_headings(text: str) -> str:
    """
    Remove recognized PR-template headings that have empty sections.

    A section is considered empty when its heading is followed only by
    blank lines and then another recognized PR-template heading or
    the end of the message.

    Headings with actual content are retained.

    Example:
        Screenshots (if appropriate)

        What is this PR for?
        Fix the parser.

    Becomes:
        What is this PR for?
        Fix the parser.

    Args:
        text: Commit message after Markdown cleanup.

    Returns:
        Commit message without recognized empty PR-template sections.
    """

    lines = text.split("\n")

    result = []

    index = 0

    while index < len(lines):

        line = lines[index]

        # Normalize the current line to detect a known template heading.
        heading = normalize_heading(line)

        # Only consider headings explicitly classified as removable
        # when their sections are empty.
        if heading in EMPTY_TEMPLATE_HEADINGS:

            next_index = index + 1

            # Skip blank lines to find the next meaningful line.
            while (
                next_index < len(lines)
                and not lines[next_index].strip()
            ):
                next_index += 1

            next_is_heading = False

            if next_index < len(lines):

                next_line = lines[next_index].strip()

                next_heading = normalize_heading(next_line)

                # The next line marks a new section if it is either:
                #   1. A Markdown heading.
                #   2. A recognized PR-template heading.
                next_is_heading = (
                    next_line.startswith("#")
                    or next_heading in PR_TEMPLATE_HEADINGS
                )

            # Remove the current empty section heading and its
            # surrounding blank lines if no meaningful content exists.
            if next_index >= len(lines) or next_is_heading:

                index = next_index
                continue

        # Preserve headings that contain content and all other lines.
        result.append(line)

        index += 1

    return "\n".join(result)


# ==================================================
# 5. COMMIT MESSAGE CLEANING
# ==================================================

def replace_urls_with_placeholder(text: str) -> str:
    """
    Replace URL occurrences with [URL] while preserving surrounding prose.

    Parentheses containing only a URL are removed:
        (https://example.com) -> [URL]

    Parentheses containing meaningful text are preserved:
        (available online at https://example.com)
        -> (available online at [URL])

    Trailing sentence punctuation remains outside the placeholder.
    """

    def replace_url(match):
        url = match.group(0)
        trailing_punctuation = ""

        # Keep sentence punctuation outside the URL placeholder.
        while url and url[-1] in ".,!?;:":
            trailing_punctuation = url[-1] + trailing_punctuation
            url = url[:-1]

        return "[URL]" + trailing_punctuation

    text = URL_PATTERN.sub(replace_url, text)

    # Remove parentheses only when they contain nothing except [URL].
    text = re.sub(r"\(\s*\[URL\]\s*\)", "[URL]", text)

    return text


EMPTY_URL_PARENS_PATTERN = re.compile(
    r"\\(\\s*(\\[URL\\])\\s*\\)",
    flags=re.IGNORECASE,
)


def remove_empty_url_parentheses(text: str) -> str:
    """
    Remove parentheses whose only remaining content is a URL placeholder.

    Apply this after issue-ID placeholder replacement because earlier
    transformations can leave an otherwise empty pair of parentheses around
    [URL].
    Repeating the substitution handles nested parentheses of any depth:
        ([URL])       -> [URL]
        (([URL]))     -> [URL]
        ((([URL])))   -> [URL]

    Parentheses containing meaningful text are preserved.
    """
    while EMPTY_URL_PARENS_PATTERN.search(text):
        text = EMPTY_URL_PARENS_PATTERN.sub(r"\\1", text)

    return text


EMPTY_URL_PARENS_PATTERN = re.compile(
    r"\(\s*(\[URL\])\s*\)",
    flags=re.IGNORECASE,
)


def remove_empty_url_parentheses(text: str) -> str:
    """
    Remove parentheses whose only remaining content is a URL placeholder.

    Run after placeholder replacement. Repeated substitution handles nested pairs
    while preserving parentheses that contain meaningful text.
    """
    while EMPTY_URL_PARENS_PATTERN.search(text):
        text = EMPTY_URL_PARENS_PATTERN.sub(r"\1", text)
    return text


def replace_issue_ids(text: str) -> str:
    """Replace validated issue references after URL and email processing."""
    def replace(match: re.Match[str]) -> str:
        if match["identifier"].upper() in ("HADOOP-1", "HADOOP-2") and (
            HADOOP_VERSION_BEFORE.search(text, 0, match.start())
            or HADOOP_VERSION_AFTER.match(text, match.end())
        ):
            return match.group()
        return ISSUE_PLACEHOLDER

    return ISSUE_PATTERN.sub(replace, text)


def clean_commit_message(value) -> str:
    """
    Produce a conservative, normalized commit-message representation.

    The function removes formatting noise and recognized metadata
    while preserving meaningful technical content.

    Cleaning steps:
        1. Handle missing messages.
        2. Normalize Unicode characters.
        3. Normalize line endings.
        4. Remove invisible control and formatting characters.
        5. Remove recognized metadata trailers.
        6. Clean Markdown formatting, remove complete images, and preserve
           ordinary Markdown link text.
        7. Replace URLs with [URL], email addresses with [EMAIL], and issue
           identifiers with [ISSUE].
        8. Remove known placeholder instructions.
        9. Remove recognized empty PR-template headings.
       10. Normalize whitespace.

    Fenced code blocks, identifiable inline code, diffs, logs, stack traces,
    configuration dumps, and appended squashed commit histories are removed.
    Natural-language explanations, test descriptions, and benchmark results
    are retained.

    Args:
        value: Original commit message.

    Returns:
        Cleaned commit message as a string.
        Returns an empty string for missing values.
    """

    # Handle missing values.
    if pd.isna(value):
        return ""

    text = str(value)

    # Normalize Unicode representation.
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove invisible control and formatting characters.
    # Preserve newline and tab characters.
    text = "".join(
        char
        for char in text
        if char in "\n\t"
        or unicodedata.category(char) not in {"Cc", "Cf"}
    )

    # Remove recognized metadata trailers.
    text = remove_metadata_lines(text)

    # Remove appended squashed commit histories before processing the prose.
    text = remove_squashed_commit_history(text)

    # Remove all fenced code blocks, including source listings, logs, and configs.
    text = remove_fenced_code_blocks(text)

    # Remove identifiable un-fenced diffs, logs, stack traces, and config dumps.
    text = remove_non_prose_lines(text)

    # Remove template-only content before Markdown image removal. This keeps a
    # heading that has an image attached to it from becoming indistinguishable
    # from an originally empty template section after the image is removed.
    text = remove_pr_template_prompts(text)
    text = remove_empty_template_headings(text)

    # Protect literal image tags in backticked technical examples.
    text = remove_embedded_html_images(text)

    # Remove inline source expressions before Markdown cleanup strips backticks.
    text = remove_inline_code_snippets(text)

    # Clean Markdown before removing URLs.
    # This preserves visible text from Markdown links.
    text = clean_markdown(text)
    # Bullet markers are gone here; the existing anchored placeholder rules
    # now recognize the normalized PR-template instructions.
    text = remove_placeholder_lines(text)

    # Replace remaining URLs with [URL], preserving surrounding prose.
    # Parentheses are removed only when they contain the URL alone.
    text = replace_urls_with_placeholder(text)

    # Replace email addresses while preserving their presence in the prose.
    text = EMAIL_PATTERN.sub(EMAIL_PLACEHOLDER, text)

    # Remove angle brackets around an email placeholder, without touching
    # generic types or other meaningful angle-bracket expressions.
    text = re.sub(
        rf"<\s*{re.escape(EMAIL_PLACEHOLDER)}\s*>",
        EMAIL_PLACEHOLDER,
        text,
    )

    # Remove empty angle brackets left by other cleanup, without touching
    # generic types or other meaningful angle-bracket expressions.
    text = re.sub(r"<\s*>", " ", text)

    # Replace recognized issue identifiers while preserving punctuation,
    # whitespace, and the surrounding sentence structure. URLs have already
    # become [URL], so issue IDs inside URL destinations are not touched.
    text = replace_issue_ids(text)

    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)

    # Normalize whitespace within each line while preserving
    # paragraph boundaries between non-empty lines.
    normalized_lines = []

    for line in text.split("\n"):

        line = re.sub(
            r"[ \t]+",
            " ",
            line,
        ).strip()

        if line:
            normalized_lines.append(line)

    text = "\n".join(normalized_lines).strip()

    # Apply final URL-parentheses normalization after placeholder processing.
    text = remove_empty_url_parentheses(text)

    # A URL placeholder carries no useful commit-message meaning by itself.
    # Treat one or more URL placeholders (with only surrounding punctuation/
    # whitespace) as an empty cleaned message.
    if not re.sub(r"[\s\W_]+", "", re.sub(r"\[URL\]", "", text, flags=re.IGNORECASE)):
        return ""

    return text


# ==================================================
# 6. UNIT TESTS
# ==================================================

def run_tests():
    """
    Validate the preprocessing rules using representative test cases.

    Tests cover:
        - URL, issue-ID, and email placeholder replacement.
        - Metadata removal.
        - Email placeholder replacement.
        - Empty email-bracket cleanup.
        - Preservation of technical symbols.
        - Preservation of negation.
        - Markdown list and checkbox cleanup.
        - Markdown heading cleanup.
        - Markdown link cleanup.
        - Empty PR-template section removal.
        - Fenced code/log removal.
        - Inline-code preservation, simplification, and removal.
        - Fenced-code matching and mismatched-fence handling.
        - PR-template prompt removal.
        - Squashed commit-history removal.
        - Un-fenced stack-trace, diff, and source-code removal.

    Raises:
        AssertionError if any test produces an unexpected result.
    """

    test_messages = [

        # Test 1: Replace the URL while leaving its issue identifier in the URL
        # destination protected by the URL placeholder.
        (
            "Fix bug in parser. "
            "https://issues.apache.org/jira/browse/GROOVY-41",
            "Fix bug in parser. [URL]",
        ),

        # URL policy: bare URL in prose.
        (
            "See https://example.com for details.",
            "See [URL] for details.",
        ),

        # URL policy: URL surrounded by parentheses only.
        (
            "See (https://example.com) for details.",
            "See [URL] for details.",
        ),

        # URL policy: URL inside meaningful parentheses.
        (
            "See the documentation (available online at https://example.com) "
            "before proceeding.",
            "See the documentation (available online at [URL]) before proceeding.",
        ),

        # URL policy: descriptive Markdown link text is preserved.
        (
            "See the [migration guide](https://example.com/migration) for details.",
            "See the migration guide [URL] for details.",
        ),

        # URL policy: URL used as the visible Markdown link text.
        (
            "Visit [https://example.com](https://example.com) for details.",
            "Visit [URL] for details.",
        ),

        # URL policy: each URL occurrence receives its own placeholder.
        (
            "Compare https://one.example and https://two.example.",
            "Compare [URL] and [URL].",
        ),

        # URL policy: a commit message containing only a URL becomes empty.
        (
            "http://jira.activemq.org/jira/browse/AMQ-612",
            "",
        ),

        # URL policy: multiple URL-only lines also become empty.
        (
            "http://example.com/one\\nhttps://example.com/two",
            "",
        ),

        # Test 2: Remove git-svn-id metadata.
        (
            "Fixing some debug stuff.\n\n"
            "git-svn-id: http://svn.codehaus.org/groovy/trunk@50 abc123",
            "Fixing some debug stuff.",
        ),

        # Test 3: Remove the complete Signed-off-by metadata line.
        (
            "Fix null handling.\n\n"
            "Signed-off-by: Developer <dev@example.com>",
            "Fix null handling.",
        ),

        # Confirmed Signed-off variations are removed as complete lines.
        (
            "Signed off by : Developer <dev@example.com>",
            "",
        ),
        (
            "Signed-off Duo Zhang, Anoop Sam John <one@example.com, two@example.com>",
            "",
        ),

        # Ambiguous attribution prose remains intact.
        (
            "The patch was reviewed by the test harness.",
            "The patch was reviewed by the test harness.",
        ),

        # Test 4: Preserve meaningful technical operators and replace issue IDs.
        (
            "Backend borks on && binary op.\n\n"
            "See GROOVY-41 for details.",
            "Backend borks on && binary op.\nSee [ISSUE] for details.",
        ),

        # Test 5: Remove a standalone URL completely.
        (
            "https://issues.apache.org/jira/browse/AMQ-4909",
            "",
        ),

        # Test 6: Preserve negation and sentence punctuation.
        (
            "Do not remove this functionality!",
            "Do not remove this functionality!",
        ),

        # Test 7: Remove a leading Markdown list marker and replace the issue ID.
        (
            "- improve kahadb archive logs. This closes #50 AMQ-5438",
            "improve kahadb archive logs. This closes #50 [ISSUE]",
        ),

        # Test 8: Remove Markdown heading markers but retain heading text.
        (
            "### What is this PR for?\n"
            "Add support for Point and Date types.",
            "Add support for Point and Date types.",
        ),

        # Markdown images are removed without converting their destinations
        # into URL placeholders.
        (
            "Screenshots (if appropriate)![](screenshot.png)",
            "Screenshots (if appropriate)",
        ),
        (
            "![Screenshot](https://example.com/image.png) Fix the rendering issue.",
            "Fix the rendering issue.",
        ),

        # Test 9: Remove checkbox and list formatting.
        (
            "* [x] Added new data types to test\n"
            "* [ ] Update documentation",
            "Added new data types to test\n"
            "Update documentation",
        ),

        # Test 10: Replace issue identifiers in Markdown link text.
        (
            "See [ZEPPELIN-3882](https://example.com/ZEPPELIN-3882)",
            "See [ISSUE] [URL]",
        ),

        # Test 11: Remove an empty PR-template section.
        (
            "### Screenshots (if appropriate)\n\n"
            "### What is this PR for?\n"
            "Fix the parser.",
            "Fix the parser.",
        ),

        # Test 12: Remove inline-code formatting while preserving operators.
        (
            "Use `&&` instead of `and`.",
            "Use && instead of and.",
        ),

        # Test 13: Replace multiple issue identifiers independently.
        (
            "Fix AMQ-123 and AMQ-456.",
            "Fix [ISSUE] and [ISSUE].",
        ),

        # Test 14: Remove a fenced source-code block but preserve explanation.
        (
            "Avoid boxing primitive values.\n```java\nint x = 1;\n```\nThis improves runtime.",
            "Avoid boxing primitive values.\nThis improves runtime.",
        ),

        # Test 15: Remove fenced compiler output.
        (
            "The build failed in CI.\n```text\n[ERROR] compilation failed\n```\nFixed the dependency.",
            "The build failed in CI.\nFixed the dependency.",
        ),

        # Test 16: Preserve an API reference and surrounding prose.
        (
            "Call `poll()` to inspect the result.",
            "Call poll() to inspect the result.",
        ),

        # Test 17: Remove a standard PR prompt while preserving its answer.
        (
            "## What changes were proposed in this pull request?\nFix primitive array handling.",
            "Fix primitive array handling.",
        ),

        # Test 18: Remove appended squashed commit history.
        (
            "Improve shuffle performance.\nCloses #123 from user/branch and squashes the following commits:\n- first change\n- second change",
            "Improve shuffle performance.",
        ),

        # Test 19: Remove an un-fenced stack trace.
        (
            "The test exposed a failure.\nat org.example.Test.run(Test.java:10)\nCaused by: java.lang.IllegalStateException",
            "The test exposed a failure.",
        ),

        # Test 20: Remove an appended un-fenced diff.
        (
            "Fix the parser.\ndiff --git a/src/Parser.java b/src/Parser.java\nindex abcdef123456..123456abcdef 100644\n--- a/src/Parser.java\n+++ b/src/Parser.java\n@@ -1 +1 @@\n-oldValue();\n+newValue();",
            "Fix the parser.",
        ),

        # Test 21: Remove a consecutive un-fenced source-code listing.
        (
            "The method now handles null values.\npublic void parse() {\n    return null;\n}",
            "The method now handles null values.",
        ),

        # Test 22: Replace visible issue text but not the URL destination.
        (
            "Fix parser. See [SPARK-123](https://issues.apache.org/jira/browse/SPARK-123)",
            "Fix parser. See [ISSUE] [URL]",
        ),

        # Test 23: Replace an issue identifier inside brackets.
        (
            "[AMQ-123] Fix the parser.",
            "[ISSUE] Fix the parser.",
        ),

        # Test 28: Preserve punctuation after a leading issue identifier.
        (
            "HDFS-490. Eliminate the deprecated warnings.",
            "[ISSUE]. Eliminate the deprecated warnings.",
        ),

        # Test 29: Preserve a semicolon after a leading issue identifier.
        (
            "AMQ-123; Garbage collect expired messages.",
            "[ISSUE]; Garbage collect expired messages.",
        ),

        # Test 30: Preserve a colon after a leading issue identifier.
        (
            "GROOVY-41: patch applied",
            "[ISSUE]: patch applied",
        ),

        # Test 32: Preserve the leading dot in the .Net technology name.
        (
            "IGNITE-1768 .Net: Review portable configuration.",
            "[ISSUE].Net: Review portable configuration.",
        ),

        # Test 33: Preserve the ./ prefix in a relative script path.
        (
            "ZOOKEEPER-1220. ./zkCli.sh 'create' command",
            "[ISSUE]../zkCli.sh 'create' command",
        ),

        # Test 39: Preserve punctuation attached directly to the issue ID.
        (
            "HDFS-1638.DataNode should recover the block.",
            "[ISSUE].DataNode should recover the block.",
        ),

        # Test 40: Preserve an attached colon before text with no intervening space.
        (
            "CAMEL-1614:Fixed bug in the route.",
            "[ISSUE]:Fixed bug in the route.",
        ),

        # Test 41: Preserve a technology name whose leading dot follows whitespace.
        (
            "IGNITE-1768 .Net: Review portable configuration.",
            "[ISSUE].Net: Review portable configuration.",
        ),

        # Test 42: Preserve a configuration-directory token beginning with a dot.
        (
            "HBASE-1334 .META. directory handling.",
            "[ISSUE].META. directory handling.",
        ),

        # Test 43: Preserve the issue separator and relative path punctuation.
        (
            "ZOOKEEPER-1220. ./zkCli.sh 'create' command",
            "[ISSUE]../zkCli.sh 'create' command",
        ),

        # Preserve an ellipsis after a leading issue ID; it is punctuation, not a separator.
        (
            "CAMEL-469 ... and one more.",
            "[ISSUE]... and one more.",
        ),
        (
            "HBASE-2935 ... missing file",
            "[ISSUE]... missing file",
        ),

        # Test 40: Preserve a separator after repeated leading issue IDs.
        (
            "GROOVY-4213 GROOVY-4213: add a logger transform",
            "[ISSUE] [ISSUE]: add a logger transform",
        ),

        # Test 41: Preserve a semicolon after repeated leading Kafka issue IDs.
        (
            "KAFKA-2663 KAFKA-2664; Add quota-delay handling",
            "[ISSUE] [ISSUE]; Add quota-delay handling",
        ),

        # Test 42: Preserve a semicolon after another repeated Kafka issue-ID pair.
        (
            "KAFKA-2456 KAFKA-2472; SSL clean-ups",
            "[ISSUE] [ISSUE]; SSL clean-ups",
        ),

        # Test 43: Preserve a semicolon after repeated security-config issue IDs.
        (
            "KAFKA-3051 KAFKA-3048; Security config validation",
            "[ISSUE] [ISSUE]; Security config validation",
        ),

        # Test 31: Preserve punctuation elsewhere after issue-ID replacement.
        (
            "Fix AMQ-123. Preserve this; punctuation: exactly!",
            "Fix [ISSUE]. Preserve this; punctuation: exactly!",
        ),

        # Test 24: Replace an email address and remove its surrounding brackets.
        (
            "Chris Egerton <email@example.com>",
            "Chris Egerton [EMAIL]",
        ),

        # Test 25: Replace an email address inside whitespace-only brackets.
        (
            "Chris Egerton <  email@example.com  >",
            "Chris Egerton [EMAIL]",
        ),

        # Test 26: Preserve API, type, and filename context.
        (
            "Use `getAggregationBuffer()` with `Supplier<T>` in `ALS.scala`.",
            "Use getAggregationBuffer() with Supplier<T> in ALS.scala.",
        ),

        # Test 27: Preserve configuration values and comparisons.
        (
            "Keep `spark.sql.files.maxPartitionBytes=268435456` when `NaN > anything`.",
            "Keep spark.sql.files.maxPartitionBytes=268435456 when NaN > anything.",
        ),

        # Test 32: Simplify a simple implementation assignment.
        (
            "The option is `auto_convert = True`.",
            "The option is auto_convert.",
        ),

        # Test 33: Remove a procedural build/test command.
        (
            "Run `./dev/run-tests` after the change.",
            "Run after the change.",
        ),

        # Test 34: Remove directory navigation instructions.
        (
            "Then run `cd zeppelin-jupyter/target`.",
            "Then run.",
        ),

        # Test 35: Remove an obvious implementation assignment.
        (
            "The example uses `val a = z.checkbox(...)`.",
            "The example uses.",
        ),

        # Test 36: Preserve an ambiguous command that may be the defect.
        (
            "The broken command is `tool --bad-option`.",
            "The broken command is tool --bad-option.",
        ),

        # Test 37: Preserve a valid matching fence.
        (
            "Before\n```\nimplementation\n```\nAfter",
            "Before\nAfter",
        ),

        # Test 38: Do not close a fence with a different-length delimiter.
        (
            "Before\n```\nimplementation\n````\nAfter",
            "Before",
        ),
        # URL/issue-ID interaction: retain meaningful parentheses around the
        # issue placeholder and URL placeholder.
        (
            "There's an open JIRA ([SPARK-6026](https://issues.apache.org/jira/browse/SPARK-6026))",
            "There's an open JIRA ([ISSUE] [URL])",
        ),

        # Nested URL-only parentheses are removed at any depth.
        ("JIRA ((https://example.com))", "JIRA [URL]"),
        ("JIRA (((https://example.com)))", "JIRA [URL]"),

        # Meaningful parentheses remain intact.
        (
            "See documentation (available at https://example.com) before proceeding.",
            "See documentation (available at [URL]) before proceeding.",
        ),
    ]

    print("\nRUNNING PREPROCESSING TESTS")
    print("=" * 65)

    passed = 0

    for index, (original, expected) in enumerate(
        test_messages,
        start=1,
    ):

        actual = clean_commit_message(original)

        success = actual == expected

        if success:
            passed += 1

        print(
            f"\nTest {index}: "
            f"{'PASSED' if success else 'FAILED'}"
        )

        print(f"Expected: {repr(expected)}")
        print(f"Actual:   {repr(actual)}")

    print("\n" + "=" * 65)

    print(
        f"Tests passed: {passed}/{len(test_messages)}"
    )

    if passed != len(test_messages):
        raise AssertionError(
            "Some preprocessing tests failed."
        )

    print("All preprocessing tests passed.")

    run_schema_regression_test()


def run_schema_regression_test():
    """Verify the final cleaned-message schema without reading or writing data."""

    input_df = pd.DataFrame(
        {
            "commit_id": ["a", "b"],
            PROJECT_COLUMN: ["apache/test", "apache/test"],
            MESSAGE_COLUMN: [
                "Fix AMQ-123 https://issues.apache.org/jira/browse/AMQ-123",
                "Do not remove this functionality!",
            ],
            "unrelated_column": [10, 20],
            "commit_message_clean_v2": ["stale value", "stale value"],
            "commit_message_clean_v3": ["stale value", "stale value"],
        }
    )

    processed_df = preprocess_dataframe(input_df)

    cleaned_columns = [
        column
        for column in processed_df.columns
        if column.startswith("commit_message_clean")
    ]
    assert cleaned_columns == [CLEAN_COLUMN]
    assert "commit_message_clean_v2" not in processed_df.columns
    assert "commit_message_clean_v3" not in processed_df.columns
    assert processed_df[MESSAGE_COLUMN].equals(input_df[MESSAGE_COLUMN])
    assert processed_df["unrelated_column"].equals(input_df["unrelated_column"])

    expected_clean = input_df[MESSAGE_COLUMN].apply(clean_commit_message)
    assert processed_df[CLEAN_COLUMN].equals(expected_clean)

    print("Schema regression test passed.")


# ==================================================
# 7. DATASET VALIDATION
# ==================================================

def validate_input_dataset(df: pd.DataFrame, source: Path):
    """
    Validate the input dataset before preprocessing.

    Checks:
        1. The commit-message column exists.
        2. The project column exists.
        3. Any existing cleaned-message columns can be safely removed and
           recomputed from the original commit_message column.

    Args:
        df: Input dataset.
        source: Dataset file path, used in error messages.

    Raises:
        ValueError if required input columns are missing.
    """

    required_columns = [
        MESSAGE_COLUMN,
        PROJECT_COLUMN,
    ]

    # Identify missing required columns.
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {source}: {missing_columns}"
        )

    # Existing cleaned-message columns are handled in preprocess_dataframe.


# ==================================================
# 8. DATAFRAME PREPROCESSING
# ==================================================

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the final cleaned commit-message column to a dataset.

    The original dataset columns are retained except for obsolete
    intermediate cleaned-message columns (for example, *_v2 or *_v3).
    The final commit_message_clean column is generated directly from the
    original commit_message column.

    Args:
        df: Input DataFrame.

    Returns:
        Copy of the input DataFrame with the cleaned message column.
    """

    # Work on a copy to avoid modifying the original DataFrame.
    df = df.copy()

    # Remove only intermediate cleaned-message columns. The source message
    # and every unrelated dataset column remain unchanged.
    intermediate_columns = [
        column
        for column in df.columns
        if column.startswith(f"{CLEAN_COLUMN}_")
    ]
    if intermediate_columns:
        df = df.drop(columns=intermediate_columns)

    # Apply the same cleaning function to every commit message.
    df[CLEAN_COLUMN] = df[MESSAGE_COLUMN].apply(
        clean_commit_message
    )

    return df


# ==================================================
# 9. SUMMARY REPORT
# ==================================================

def print_summary(df: pd.DataFrame, dataset_name: str):
    """
    Print a preprocessing summary and message-length distribution.

    The report includes:
        - Dataset size and project count.
        - Missing and empty original messages.
        - Empty cleaned messages.
        - Number of URLs and email addresses detected.
        - Original and cleaned word counts.
        - Average message lengths.
        - Cleaned-message length percentiles.

    Word counts are calculated using whitespace-separated tokens.
    They are descriptive statistics, not model tokenizer lengths.

    Args:
        df: Processed dataset.
        dataset_name: Descriptive name of the dataset.
    """

    original = (
        df[MESSAGE_COLUMN]
        .fillna("")
        .astype(str)
    )

    cleaned = (
        df[CLEAN_COLUMN]
        .fillna("")
        .astype(str)
    )

    # Calculate whitespace-separated word counts.
    original_word_counts = original.str.split().str.len()
    cleaned_word_counts = cleaned.str.split().str.len()

    # Collect summary statistics.
    summary = {
        "Rows": len(df),

        "Projects": df[PROJECT_COLUMN].nunique(),

        "Missing original messages": int(
            df[MESSAGE_COLUMN].isna().sum()
        ),

        "Empty original messages": int(
            (original.str.strip() == "").sum()
        ),

        "Empty cleaned messages": int(
            (cleaned.str.strip() == "").sum()
        ),

        "URLs found": int(
            original.str.count(URL_PATTERN).sum()
        ),

        "Emails found": int(
            original.str.count(EMAIL_PATTERN).sum()
        ),

        "Original total words": int(
            original_word_counts.sum()
        ),

        "Cleaned total words": int(
            cleaned_word_counts.sum()
        ),

        "Average original words": round(
            original_word_counts.mean(), 2
        ),

        "Average cleaned words": round(
            cleaned_word_counts.mean(), 2
        ),
    }

    print(f"\n{dataset_name} SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("=" * 65)

    # Display the cleaned-message length distribution.
    print("\nCLEANED MESSAGE LENGTH DISTRIBUTION")

    print(
        cleaned_word_counts.describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        ).round(2).to_string()
    )


# ==================================================
# 10. FULL DATASET PROCESSING
# ==================================================

def preprocess_full_dataset():
    """
    Load and preprocess the complete ApacheJIT dataset.

    Input:
        outputs/apachejit_enriched_v2.parquet

    Outputs:
        outputs/apachejit_commit_messages_preprocessed.parquet
        outputs/apachejit_commit_messages_preprocessed.csv

    The original dataset is not modified.
    """

    # Verify that the input dataset exists.
    if not FULL_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Full input dataset not found: {FULL_INPUT_PATH}"
        )

    print("\nLOADING FULL DATASET")

    # Load the enriched dataset.
    df = pd.read_parquet(FULL_INPUT_PATH)

    print(f"Original shape: {df.shape}")

    # Validate the dataset structure.
    validate_input_dataset(df, FULL_INPUT_PATH)

    # Apply final commit-message cleaning.
    processed_df = preprocess_dataframe(df)

    # Ensure the output directory exists before saving the full dataset.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the processed dataset in Parquet format.
    processed_df.to_parquet(
        FULL_PARQUET_OUTPUT,
        index=False,
    )

    # Save a CSV copy for inspection and compatibility.
    processed_df.to_csv(
        FULL_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    # Display preprocessing statistics.
    print_summary(
        processed_df,
        "FULL DATASET",
    )

    print("\nFull dataset outputs:")
    print(f"Parquet: {FULL_PARQUET_OUTPUT}")
    print(f"CSV:     {FULL_CSV_OUTPUT}")


# ==================================================
# 11. SAMPLE DATASET PROCESSING
# ==================================================

def preprocess_sample_dataset():
    """
    Retrieve and preprocess the original 150 sampled commits
    from the full Parquet dataset.

    Inputs:
        outputs/samples/apachejit_enriched_v2_sample_150.csv
        outputs/apachejit_enriched_v2.parquet

    Outputs:
        outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv
        outputs/samples/apachejit_commit_messages_preprocessed_sample_150.parquet

    The sample must contain exactly:
        - 150 rows.
        - 15 projects.
        - 10 commits per project.

    The existing CSV sample is used only to identify the
    selected commits and preserve their original ordering.

    The same cleaning function used for the full dataset is applied.
    """

    # Verify that both input datasets exist.
    if not SAMPLE_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Sample input dataset not found: {SAMPLE_INPUT_PATH}"
        )

    if not FULL_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Full input dataset not found: {FULL_INPUT_PATH}"
        )

    print("\nLOADING EXISTING SAMPLE IDENTITIES")

    # Define the composite key identifying each commit.
    key_columns = [PROJECT_COLUMN, "commit_id"]

    # Load only the commit identities from the CSV sample.
    sample_keys = pd.read_csv(
        SAMPLE_INPUT_PATH,
        usecols=key_columns,
    )[key_columns]

    # Verify the expected sample size.
    if len(sample_keys) != 150:
        raise ValueError(
            f"Expected 150 sample rows, found {len(sample_keys)}."
        )

    # Verify that sample keys contain no missing values.
    if sample_keys.isna().any().any():
        raise ValueError(
            "Missing values found in sample commit identities."
        )

    # Verify that sample commit identities are unique.
    if sample_keys.duplicated().any():
        raise ValueError(
            "Duplicate commit identities found in the sample."
        )

    print("\nLOADING FULL PARQUET DATASET")

    # Load the original dataset to preserve complete values
    # and native column data types.
    full_df = pd.read_parquet(FULL_INPUT_PATH)

    # Validate the dataset structure.
    validate_input_dataset(full_df, FULL_INPUT_PATH)

    # Retrieve the original sampled commits.
    df = sample_keys.merge(
        full_df,
        on=key_columns,
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )

    # Verify that every sampled commit was found.
    unmatched = df.loc[
        df["_merge"] != "both",
        key_columns,
    ]

    if not unmatched.empty:
        raise ValueError(
            "Some sampled commits were not found in the "
            f"full dataset:\n{unmatched}"
        )

    # Remove the temporary merge indicator.
    df = df.drop(columns="_merge")

    # Restore the original dataset column order.
    df = df[full_df.columns]

    # Release the full dataset reference.
    del full_df

    print(f"Original sample shape: {df.shape}")

    # Validate the recovered sample structure.
    validate_input_dataset(df, FULL_INPUT_PATH)

    # Verify that the original sample ordering is preserved.
    if not df[key_columns].reset_index(drop=True).equals(
        sample_keys.reset_index(drop=True)
    ):
        raise ValueError(
            "Recovered sample identities or ordering do not "
            "match the original CSV sample."
        )

    # Calculate the number of rows per project.
    project_counts = df[PROJECT_COLUMN].value_counts()

    print("\nSAMPLE PROJECT DISTRIBUTION")
    print("=" * 65)
    print(project_counts.to_string())
    print("=" * 65)

    # Verify the expected number of projects.
    if df[PROJECT_COLUMN].nunique() != 15:
        raise ValueError(
            "Expected exactly 15 projects."
        )

    # Verify that every project contributes exactly 10 commits.
    invalid_projects = project_counts[
        project_counts != 10
    ]

    if not invalid_projects.empty:
        raise ValueError(
            "Expected exactly 10 rows per project.\n"
            f"Projects with incorrect counts:\n{invalid_projects}"
        )

    print(
        f"Validated: {df[PROJECT_COLUMN].nunique()} projects, "
        "10 rows per project."
    )

    # Apply the same preprocessing function used for the full dataset.
    processed_df = preprocess_dataframe(df)

    # Ensure that the sample output directory exists.
    SAMPLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the processed sample as Parquet.
    processed_df.to_parquet(
        SAMPLE_PARQUET_OUTPUT,
        index=False,
    )

    # Save the processed sample as CSV for inspection.
    processed_df.to_csv(
        SAMPLE_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    # Read the Parquet output back and validate its contents.
    saved_df = pd.read_parquet(SAMPLE_PARQUET_OUTPUT)

    pd.testing.assert_frame_equal(
        processed_df.reset_index(drop=True),
        saved_df.reset_index(drop=True),
        check_dtype=True,
        check_exact=True,
    )

    print("\nParquet read-back validation: PASSED")

    # Display preprocessing statistics.
    print_summary(
        processed_df,
        "SAMPLE DATASET",
    )

    print(f"\nSample CSV: {SAMPLE_CSV_OUTPUT}")
    print(f"Sample Parquet: {SAMPLE_PARQUET_OUTPUT}")


# ==================================================
# 12. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="ApacheJIT final commit-message cleaning pipeline"
    )

    # Run only the unit tests without loading any datasets.
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Run unit tests without processing datasets",
    )

    # Process only the 150-row sample dataset.
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Process only the 150-row sample",
    )

    args = parser.parse_args()

    # Always run the tests before processing datasets.
    run_tests()

    # Execute the requested processing operation.
    if args.test_only:

        print("\nTests completed. Dataset processing skipped.")

    elif args.sample_only:

        preprocess_sample_dataset()

    else:

        preprocess_full_dataset()
        preprocess_sample_dataset()

        print("\nALL PREPROCESSING TASKS COMPLETED.")
