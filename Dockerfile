FROM python:3.12-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY requirements.txt requirements-local-reranker.txt ./
ARG INSTALL_LOCAL_MODELS=false
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install -r requirements.txt \
    && if [ "$INSTALL_LOCAL_MODELS" = "true" ]; then \
        /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.11,<2.12' \
        && /opt/venv/bin/pip install -r requirements-local-reranker.txt; \
    fi

FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv/knowledge
RUN groupadd --gid 10001 knowledge \
    && useradd --uid 10001 --gid knowledge --create-home knowledge \
    && mkdir -p data/models \
    && chown -R knowledge:knowledge data
COPY --from=builder /opt/venv /opt/venv
COPY app app
COPY frontend frontend
COPY sample_data sample_data
COPY scripts scripts
USER knowledge
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
