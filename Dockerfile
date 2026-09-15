FROM debian:bookworm-slim AS cdm-schemas

ARG CDM_REVISION=dd21d715e05ebf740a11356c80b5c3b4c38a89c2

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/cdm \
    && curl --fail --location --silent --show-error \
        "https://github.com/microsoft/CDM/archive/${CDM_REVISION}.tar.gz" \
        --output /tmp/cdm.tar.gz \
    && tar --extract --gzip --file /tmp/cdm.tar.gz \
        --strip-components=1 --directory /opt/cdm


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

RUN pip install --no-cache-dir uv==0.7.11

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-cache

COPY configs ./configs
COPY --from=cdm-schemas \
    /opt/cdm/schemaDocuments \
    /app/vendor/cdm/schemaDocuments

EXPOSE 8000

CMD ["uvicorn", "cdm_rag.main:app", "--host", "0.0.0.0", "--port", "8000"]
