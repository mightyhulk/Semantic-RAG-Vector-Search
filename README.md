# GenAI RAG & Vector Search Assessment

This repository contains a local Retrieval-Augmented Generation (RAG) pipeline demonstrating embedding generation, vector storage, and a comparison of two semantic search strategies.

## Overview

1. **Strategy A (Raw Vector Search)**: Directly embeds the user query and searches the vector store.
2. **Strategy B (AI-Enhanced Retrieval)**: Uses a mocked LLM (`GenerativeModel`) to rewrite and expand the query with relevant technical keywords before embedding and searching.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running Benchmarks

Run the benchmark script to ingest the sample corpus, execute test queries using both strategies, and generate a comparison report:

```bash
python benchmark.py
```
This will produce `retrieval_benchmark.md` and `benchmark_results.json`.

## Testing

Run the pytest suite:

```bash
pytest tests/ -v
```

## Architectural Decisions

### Similarity Metric: Cosine Similarity
We use **Cosine Similarity** (via FAISS `IndexFlatIP` with L2-normalized embeddings) rather than Euclidean Distance (L2) for the following reasons:
1. **Magnitude Invariance**: Cosine similarity measures the angle between vectors, disregarding their length. In text embeddings, vector length can correlate with sequence length or word frequency, which isn't always semantically relevant.
2. **Industry Standard**: It is the default and recommended metric for models like `sentence-transformers` and Google's `textembedding-gecko`.

### Migration to Vertex AI (Production)

To migrate this local setup to Google Cloud Platform (GCP) for production:

1. **Embeddings**: Replace the local `sentence-transformers` with `vertexai.language_models.TextEmbeddingModel` (`textembedding-gecko`).
2. **Query Expansion**: Replace `MockGenerativeModel` with `vertexai.generative_models.GenerativeModel` (e.g., `gemini-1.5-pro` or `gemini-1.0-pro`).
3. **Vector Database**: Migrate from local FAISS to **Vertex AI Vector Search (Matching Engine)**. This involves:
   - Creating an Index (Tree-AH algorithm for approximate nearest neighbor).
   - Deploying the Index to an `IndexEndpoint`.
   - Streaming or batch-uploading embeddings to the Index.
4. **Data Storage**: Store the raw corpus in **Google Cloud Storage (GCS)** or **Firestore** and keep document IDs synchronized with the Vector Search Index.
5. **Security**: Ensure the service runs with a dedicated GCP Service Account with `roles/aiplatform.user` and necessary IAM permissions.
