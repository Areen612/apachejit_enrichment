
"""
ApacheJIT Commit Message Embedding Generation
==============================================

Encoder:
    sentence-transformers/all-mpnet-base-v2

Input:
    outputs/apachejit_commit_messages_preprocessed.parquet

Output:
    outputs/apachejit_commit_message_embeddings.parquet

Each commit receives one 768-dimensional embedding.

Long messages are split into token chunks.
Their chunk embeddings are averaged to produce one
embedding per commit.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

INPUT_PATH = (
    OUTPUT_DIR
    / "apachejit_commit_messages_preprocessed.parquet"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "apachejit_commit_message_embeddings.parquet"
)

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

MESSAGE_COLUMN = "commit_message_clean"

BATCH_SIZE = 64

# One embedding per commit, with chunk averaging for long messages.
MODEL_MAX_LENGTH = 384


# ==================================================
# 2. LOAD MODEL
# ==================================================

def load_model():

    print(f"Loading encoder: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    # Read the model's actual configured maximum length.
    actual_max_length = model.max_seq_length

    print(f"Model maximum sequence length: {actual_max_length}")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
    print(f"Device: {model.device}")

    if actual_max_length != MODEL_MAX_LENGTH:
        raise ValueError(
            f"Expected {MODEL_MAX_LENGTH} tokens, "
            f"but the model reports {actual_max_length}."
        )

    return model


# ==================================================
# 3. SPLIT LONG MESSAGES INTO TOKEN CHUNKS
# ==================================================

def split_into_chunks(message, tokenizer, max_length):

    token_ids = tokenizer.encode(
        message,
        add_special_tokens=False,
        truncation=False,
    )

    # Reserve space for model special tokens.
    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    chunk_size = max_length - special_tokens

    chunks = []

    for start in range(0, len(token_ids), chunk_size):

        chunk_ids = token_ids[start:start + chunk_size]

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        chunks.append(chunk_text)

    return chunks, len(token_ids)


# ==================================================
# 4. GENERATE EMBEDDINGS
# ==================================================

def generate_embeddings(df, model):

    messages = df[MESSAGE_COLUMN].fillna("").astype(str).tolist()

    tokenizer = model.tokenizer
    embedding_dimension = model.get_sentence_embedding_dimension()

    # Store chunks and their corresponding original row.
    all_chunks = []
    chunk_to_row = []

    token_counts = []
    chunk_counts = []

    print("\nPreparing messages and measuring token lengths...")

    for row_index, message in enumerate(messages):

        if not message.strip():
            token_counts.append(0)
            chunk_counts.append(0)
            continue

        chunks, token_count = split_into_chunks(
            message,
            tokenizer,
            MODEL_MAX_LENGTH,
        )

        token_counts.append(token_count)
        chunk_counts.append(len(chunks))

        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_to_row.append(row_index)

    print(f"Total messages: {len(messages):,}")
    print(f"Total chunks: {len(all_chunks):,}")

    # Generate chunk embeddings in batches.
    print("\nGenerating embeddings...")

    chunk_embeddings = model.encode(
        all_chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    # Aggregate chunk embeddings into one vector per commit.
    print("\nAggregating chunk embeddings per commit...")

    embeddings = np.zeros(
        (len(messages), embedding_dimension),
        dtype=np.float32,
    )

    embedding_sums = np.zeros_like(embeddings)
    counts = np.zeros(len(messages), dtype=np.int32)

    for chunk_embedding, row_index in zip(
        chunk_embeddings,
        chunk_to_row,
    ):

        embedding_sums[row_index] += chunk_embedding
        counts[row_index] += 1

    nonempty_rows = counts > 0

    embeddings[nonempty_rows] = (
        embedding_sums[nonempty_rows]
        / counts[nonempty_rows, None]
    )

    return embeddings, token_counts, chunk_counts


# ==================================================
# 5. MAIN WORKFLOW
# ==================================================

def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    print(f"Loading dataset: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH)

    if MESSAGE_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{MESSAGE_COLUMN}' not found."
        )

    if "commit_id" not in df.columns:
        raise ValueError("Required column 'commit_id' not found.")

    model = load_model()

    embeddings, token_counts, chunk_counts = generate_embeddings(
        df,
        model,
    )

    # Store token and chunk metadata.
    df["commit_message_token_count"] = token_counts
    df["commit_message_chunk_count"] = chunk_counts

    # Add one column per embedding dimension.
    embedding_columns = [
        f"commit_msg_emb_{i:03d}"
        for i in range(embeddings.shape[1])
    ]

    embedding_df = pd.DataFrame(
        embeddings,
        columns=embedding_columns,
        index=df.index,
    )

    result = pd.concat(
        [df, embedding_df],
        axis=1,
    )

    # Save result.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    # Summary.
    token_array = np.asarray(token_counts)

    print("\nEMBEDDING SUMMARY")
    print("=" * 65)

    print(f"Commits processed: {len(df):,}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Maximum observed token count: {token_array.max():,}")
    print(f"Messages requiring multiple chunks: {sum(c > 1 for c in chunk_counts):,}")
    print(f"Empty messages: {sum(c == 0 for c in chunk_counts):,}")

    print("\nToken count percentiles:")

    print(
        pd.Series(token_array)
        .describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
        )
        .round(2)
    )

    print("=" * 65)
    print(f"Saved embeddings to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
