# CDM RAG service



## Configuration

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The default Qdrant URL
is `http://localhost:6333`; set `QDRANT_URL` and optionally `QDRANT_API_KEY` for
a different instance.

`configs/config.yaml` points to `/app/vendor/cdm/schemaDocuments`, which is
populated automatically by the Docker build. For a local, non-Docker run,
change `cdm.schema_root` to your local checkout's `schemaDocuments` directory.

## Local CLI

Install dependencies:

```bash
uv sync
```

Ingest or replace the CDM collection:

```bash
uv run cdm-rag ingest --recreate
```

Start interactive chat:

```bash
uv run cdm-rag chat
```

Limit chat to one configured model when useful:

```bash
uv run cdm-rag chat --model-id retail_banking
```

## API

Start the API locally:

```bash
uv run uvicorn cdm_rag.main:app --reload
```

Query it:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the core attributes of Account?"}'
```

The OpenAPI UI is available at `http://localhost:8000/docs`.

## Docker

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

```bash
docker run --rm -it \
  --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  cdm-rag:latest cdm-rag chat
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
