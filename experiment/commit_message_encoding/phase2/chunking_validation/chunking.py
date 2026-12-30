"""Lossless zero-overlap partitioning with final, untruncated production checks."""

from dataclasses import dataclass
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..tokenizer_audit.token_lengths import tokenize_batch

HIERARCHIES = {
    "default": ("\n\n", "\n", " ", ""),
    "custom": ("\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""),
}


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int
    end: int
    tokens: int
    content: int
    usable: int
    fallback_depth: int


@dataclass(frozen=True)
class Plan:
    route: str
    tokens: int
    chunks: tuple[Chunk, ...]


def splitter(pipeline, hierarchy):
    @lru_cache(maxsize=4096)
    def cost(fragment):
        if not fragment:
            return 0
        ids = pipeline.tokenizer(fragment, add_special_tokens=False, padding=False,
                                 truncation=False, verbose=False)["input_ids"]
        # LangChain's merge loop can retain zero-cost suffixes even at overlap 0.
        return max(1, len(ids))

    return RecursiveCharacterTextSplitter(
        separators=list(HIERARCHIES[hierarchy]), keep_separator="end", strip_whitespace=False,
        is_separator_regex=False, chunk_size=pipeline.spec.limit - pipeline.overhead,
        chunk_overlap=0, length_function=cost,
    )


def checked_parts(pipeline, text, start, depth=0):
    total, _, content, _, _, usable = tokenize_batch(pipeline, [text])[0]
    if total <= pipeline.spec.limit:
        yield Chunk(text, start, start + len(text), total, content, usable, depth)
        return
    # Both children strictly shrink. No assumption of monotone prefix lengths.
    mid = len(text) // 2
    if not mid:
        raise ValueError(f"Unsplittable character at offset {start}, {total} formatted tokens")
    yield from checked_parts(pipeline, text[:mid], start, depth + 1)
    yield from checked_parts(pipeline, text[mid:], start + mid, depth + 1)


def plan_message(text, pipeline, recursive):
    if not isinstance(text, str):
        raise TypeError("A non-missing cleaned string is required")
    if text and not text.strip():
        raise ValueError("Whitespace-only messages are outside the approved empty policy")
    total, _, content, _, _, usable = tokenize_batch(pipeline, [text])[0]
    if text == "":
        return Plan("zero", total, ())
    if total <= pipeline.spec.limit:
        if not usable:
            raise ValueError("No usable content for standard encoding")
        return Plan("standard", total, (Chunk(text, 0, len(text), total, content, usable, 0),))

    parts = recursive.split_text(text)
    if any(not part for part in parts) or "".join(parts) != text:
        raise ValueError("Recursive splitter failed exact reconstruction")
    chunks = []
    offset = 0
    for part in parts:
        for chunk in checked_parts(pipeline, part, offset):
            if chunk.start != offset or text[offset:chunk.end] != chunk.text:
                raise ValueError(f"Partition gap or overlap at {offset}")
            chunks.append(chunk)
            offset = chunk.end
    if offset != len(text) or "".join(chunk.text for chunk in chunks) != text:
        raise ValueError("Final partition failed exact reconstruction")
    if not any(chunk.usable for chunk in chunks):
        raise ValueError("No usable fragments for aggregation")
    return Plan("chunked", total, tuple(chunks))
