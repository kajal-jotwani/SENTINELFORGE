# Two stages: node builds the SPA, python runs everything. The node toolchain is 300 MB and
# has no business in a runtime image that has 512 MB of RAM to work with.

# --- the web app --------------------------------------------------------------------------

FROM node:22-alpine AS web

# Mirrors the repo layout, so vite's `outDir: "../../static"` means here what it means there.
WORKDIR /build/apps/web
# The lockfile alone first, so a source edit does not re-resolve the dependency tree.
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY apps/web/ ./
# `npm run build` is `tsc --noEmit && vite build`, so a type error fails the image rather
# than shipping a bundle nobody typechecked.
RUN npm run build && test -f /build/static/index.html


# --- the service --------------------------------------------------------------------------

FROM python:3.12-slim AS runtime

# node is on the sandbox command allowlist, so the image has to have it or a `node` run is
# "command not found" reported as a failing test. curl is for HEALTHCHECK.
RUN apt-get update \
    && apt-get install --no-install-recommends -y nodejs curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies before source: the layer survives every code change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The embedding model, baked in. §12.3 requires a cold start with no network fetch, and
# OFFLINE=1 refuses to download one at runtime — so if this is not here, the deployed
# service starts and then cannot answer a single question.
ENV EMBEDDING_MODEL_PATH=/opt/models/potion-base-8M
RUN python -c "\
from model2vec import StaticModel; \
StaticModel.from_pretrained('minishlab/potion-base-8M').save_pretrained('/opt/models/potion-base-8M')" \
    && test -s /opt/models/potion-base-8M/model.safetensors

COPY packages/ ./packages/
COPY services/ ./services/
COPY sample_data/ ./sample_data/
COPY eval/ ./eval/
COPY --from=web /build/static ./static/

# Unprivileged, and it matters here rather than as hygiene: RLIMIT_NPROC does not apply to
# root, so a sandbox running as root has no fork-bomb control at all. `system_status`
# reports which of the two this is.
# /opt/models is chowned as well as /app. The model is written by root during the build; if
# the runtime user cannot read it, the service starts, indexes nothing, and answers 503 to
# every question — which is exactly what the image did before this line existed.
RUN useradd --create-home --uid 10001 sentinel \
    && chown -R sentinel:sentinel /app /opt/models \
    && chmod -R a+rX /opt/models
USER sentinel

# /tmp because the free tier has no persistent disk; the index is rebuilt from sample_data
# at every cold start, which is what makes that survivable.
ENV DB_PATH=/tmp/sentinelforge.db \
    REPO_PATH=/app/sample_data/repo \
    OFFLINE=1 \
    DEFAULT_PROVIDER=deterministic \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

# `degraded` is a 200, so this checks the field rather than the status: a health check that
# passes while the MCP child is down is the failure mode /api/health exists to catch.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health | grep -q '"status":"ok"'

# One worker. The free tier is 0.1 CPU and the MCP client holds one stdio session, so a
# second worker would spawn a second server and halve the memory for no throughput.
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
