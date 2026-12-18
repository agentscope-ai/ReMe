FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv ca-certificates curl git ripgrep bash \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "agentscope==2.0.11" "pydantic==2.13.4" "pyyaml==6.0.3"
COPY data/ /app/workspace/
RUN cp -a /app/workspace /opt/baseline
WORKDIR /app/workspace
