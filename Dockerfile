FROM python:3.12-slim AS base

# Torch pulls CUDA wheels by default, which would add gigabytes to a CPU-only
# image. Set to "false" for a keyword-only build with no ML dependencies.
ARG INSTALL_EMBEDDINGS=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SME_DATA=/data/default \
    SME_DATA_ROOT=/data \
    SME_DOCUMENTS=/documents \
    HF_HOME=/models

WORKDIR /app

COPY pyproject.toml README.md ./
COPY subject_matter_expert ./subject_matter_expert

RUN if [ "$INSTALL_EMBEDDINGS" = "true" ]; then \
        pip install --index-url https://download.pytorch.org/whl/cpu torch && \
        pip install ".[embeddings]"; \
    else \
        pip install "."; \
    fi

# Bake the embedding model into the image so containers start offline and a
# cold start does not wait on a 130 MB download.
ARG PRELOAD_MODEL=true
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN if [ "$INSTALL_EMBEDDINGS" = "true" ] && [ "$PRELOAD_MODEL" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('${EMBEDDING_MODEL}')"; \
    fi

COPY scripts ./scripts

RUN useradd --create-home --uid 1000 sme \
    && mkdir -p /data /documents /models \
    && chown -R sme:sme /data /documents /models /app
USER sme

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"

ENTRYPOINT ["python", "-m", "subject_matter_expert"]
# The web command serves the UI and one MCP endpoint per subject on one port.
CMD ["web", "--host", "0.0.0.0", "--port", "8000"]
