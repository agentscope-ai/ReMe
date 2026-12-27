# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm AS python-builder
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
COPY pyproject.toml README.md LICENSE ./
COPY reme/ reme/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip \
    && python -m pip install --only-binary=reme-engine ".[core,python]" \
    && python -m pip check
# Check installed resources away from the checkout, so source files cannot mask
# incomplete wheels.
WORKDIR /tmp
RUN python -I -c "from reme.app import Application; assert not Application.plan({}).plugins.loaded; import reme_engine; from reme import ReMe; assert 'search' in reme_engine.engine_info().supported_operations; assert 'shell' in ReMe.plan({'config': 'file_system'}).config.jobs"

FROM python:3.11-slim-bookworm AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libgomp1 libstdc++6 tini tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 reme \
    && useradd --uid 1000 --gid reme --no-create-home reme \
    && mkdir -p /app /data \
    && chown reme:reme /app /data
COPY --from=python-builder /opt/venv /opt/venv
COPY scripts/reme_container.py /usr/local/lib/reme_container.py
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp/reme-home \
    REME_WORKSPACE_DIR=/data \
    REME_PORT=2333 \
    REME_HOST=0.0.0.0
WORKDIR /app
USER reme
EXPOSE 2333
HEALTHCHECK --interval=30s --timeout=15s --start-period=120s --retries=3 \
    CMD ["python", "/usr/local/lib/reme_container.py", "--healthcheck"]
ENTRYPOINT ["/usr/bin/tini", "--", "python", "/usr/local/lib/reme_container.py"]
CMD ["start"]
