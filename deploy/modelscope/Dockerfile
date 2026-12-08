FROM python:3.12-slim-bookworm
ENV PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple/ \
    PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY *.whl ./
RUN set -- reme_ai-*.whl && python -m pip install --no-cache-dir --extra-index-url https://pypi.org/simple "./${1}[as,web]" ./reme_studio-*.whl \
        'openai-codex>=0.174.0' 'claude-agent-sdk>=0.2.189' 'dashscope>=1.26.0' && python -m pip check
RUN useradd --create-home --uid 1000 reme && mkdir -p /mnt/workspace/reme-data \
    && chown reme:reme /mnt/workspace/reme-data
COPY app.py hosted.py workspace_snapshots.py workspace_runtime.py reme.yaml reme-space.json ./
RUN chmod a+r *.py *.whl reme.yaml reme-space.json
USER reme
RUN python -c "import reme; from reme_studio import static_dir; assert (static_dir() / 'index.html').is_file()"
EXPOSE 7860
CMD ["python", "app.py"]
