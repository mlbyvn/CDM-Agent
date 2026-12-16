# CDM RAG service

**AI Assistant that answers questions regarding the Common Data Model (CDM).**

## High-level overview

![img.png](images/overview.png)

## Features

1. **Configurable CDM scope**: different Common Data Models can be selected as a scope in `config.yaml` file. Set the desired models, create a new collection in Qdrant and run the ingestion pipeline. The model will be then grounded exclusively on chosen CDMs. For the current collection `RetailBankingCoreDataModel` and `applicationCommon` are explicitely selected as scope
2. **Structured CDM extraction**: Extracts validated entities, declared attributes, inheritance information,
   entity references, and end-to-end relationships from CDM definitions using the CDM's python SDK
3. **Domain-aware chunking**: Creates separate, self-contained chunks for entity summaries, individual
   attributes, and directed relationships instead of applying generic splitting
4. **Hybrid retrieval with metadata context expansion**: Combines OpenAI dense embeddings with Qdrant BM25 sparse retrieval and
   Reciprocal Rank Fusion (RRF).  Expands initially retrieved candidates with related entity summaries,
   relevant attributes, and relationship chunks using indexed CDM metadata.
5. **Cohere reranking**  
   Uses a cross-encoder reranker to select the most relevant context after
   hybrid retrieval and structural expansion
6. **Cloud / Local Qdrant clients**: The service supports both cloud and local Qdrant clients. For cloud clients, set the `QDRANT_URL` and `QDRANT_API_KEY` environment variables. For local clients, set the `QDRANT_URL` environment variable to the local Qdrant instance URL.
7. **Pre-chunked Data for Testset Generation**: The chunking strategy is domain-specific. For such cases, [RAGAS provides functionality](https://docs.ragas.io/en/stable/howtos/customizations/testgenerator/prechunked_data/) to generate test cases using pre-chunked data.

## Evaluation

The project uses [Ragas](https://docs.ragas.io/) to evaluate both retrieval and
the complete retrieval-and-answer pipeline. Each evaluation case contains a
question, a reference answer and, optionally, a CDM model filter

### Retrieval metrics

The production retriever is evaluated before answer generation with:

- **Context Precision**: measures whether relevant chunks are ranked ahead of
  irrelevant chunks. A low score indicates noisy context or useful evidence
  appearing too far down the result list.
- **Context Recall**: measures whether the retrieved chunks contain the
  information required by the reference answer. A low score indicates that
  important CDM facts were not retrieved.
- **Current metrics results**: Precision = 0.72, Recall = 0.85

### End-to-end metrics

The complete retriever and answer service are evaluated with the Ragas NVIDIA
metric suite:

- **Answer Accuracy**: measures how correctly the generated response answers
  the question compared with the reference answer
- **Context Relevance**: measures how relevant the retrieved CDM chunks are to
  the question and penalizes unnecessary context
- **Response Groundedness**: measures whether the claims in the generated
  response are supported by the retrieved CDM context

The configured LLM acts as the metric judge. Generated reports include scores
for every test case, aggregate averages, retrieved chunk IDs and total
evaluation duration, making low-scoring retrieval and generation cases
traceable.

## Tests

- Implemented minimal Pytest isolated unit tests for the API and retrieval, intended to catch small bugs and validate reverts. 
- The real logic is tested and validated by the metric suite under `evaluation/`

## Covered edge cases

1. **Unrelated question**: When an unrelated question is asked, the model refuses to answer it
![img.png](images/unrelated_question.png)
2. **Ambiguous cases**: When several different CDM documents have the same name, e.g. `Account`, the model explicitly highlights it
![img.png](images/ambiguous.png)
3. **Cases with not enough context**: When the question is too broad or the retrieved context is not enough, the model explicitly states it
![img.png](images/not_enough_context.png)

## Limitations & Potential Improvements

- **Partial CDM semantic coverage**: The retrieval focuses on declared
  attributes, entity references and end-to-end relationships. May be addressed with metadata engineering and more precise filtering
  does not fully resolve every advanced CDM construct or unfold indirect relationships
- **Fixed chunk granularity**: some large chunks may have a long attribute list, while small chunks on the other hand may provide too little context. Can address it by implementing a parent-child chunking
- **Currently no chat memory**: each question - another query
- **Synthetic eval bias**: Ragas test cases and metrics rely on LLM
  generation and judging. A manually reviewed golden set benchmark and human evaluation
  should complement the automated metrics

## API authentication

Every `/api/v1` endpoint except `/api/v1/health` requires the request header `X-API-Key` with the value of the
`API_KEY` environment variable, compared exactly (case-sensitive, no trimming). A request with a missing or wrong key
is rejected with `401 Unauthorized` and is never answered. The key is accepted only in that header, never in the URL,
and is never written to logs. `API_KEY` must be set to a non-empty value; without it the API refuses every query
instead of running unprotected.

## Configuration

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `COHERE_API_KEY`.
OpenAI provides embeddings and answer generation; Cohere reranks the hybrid
retrieval candidates. The default Qdrant URL is `http://localhost:6333`; set
`QDRANT_URL` and optionally `QDRANT_API_KEY` for a cloud instance.

`configs/config.yaml` points to `/app/vendor/cdm/schemaDocuments`, which is
populated automatically by the Docker build. For a local, non-Docker run,
change `cdm.schema_root` to your local checkout's `schemaDocuments` directory.

## Docker build

The Docker build downloads the CDM repository at the same pinned revision used
by `configs/config.yaml`:

```bash
docker build -t cdm-rag .
```

### Run ingestion from Docker

The ingestion command loads the configured CDM manifests, creates chunks and
embeddings, creates the Qdrant collection and payload indexes when necessary,
and uploads the resulting points.

For Qdrant Cloud, set `QDRANT_URL` and `QDRANT_API_KEY` in `.env`, then run:

```bash
docker run --rm \
  --env-file .env \
  cdm-rag:latest \
  cdm-rag ingest --recreate
```

For Qdrant running directly on the Docker host, override its URL:

```bash
docker run --rm \
  --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  cdm-rag:latest \
  cdm-rag ingest --recreate
```

When ingestion finishes, it prints the numbers of manifests, entities,
relationships and chunks, the embedding vector size, token usage, and elapsed
time. A successful run should report a non-zero `chunk_count`.

Test the complete retrieval and answer flow interactively:

For local Qdrant:
```bash
docker run --rm -it \
  --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  cdm-rag:latest cdm-rag chat
```

For cloud Qdrant client:
```bash
docker run --rm -it \
  --env-file .env \
  cdm-rag \
  cdm-rag chat
```

Start the API:

```bash
docker run --rm -p 8000:8000 \
  --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  cdm-rag:latest
```

To use another CDM revision, update `ingestion.source_revision` in the YAML and
pass the same revision during the build:

```bash
docker build \
  --build-arg CDM_REVISION=<commit-sha> \
  -t cdm-rag .
```
