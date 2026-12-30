FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY simpac ./simpac

RUN pip install --no-cache-dir . \
    && useradd --create-home --shell /usr/sbin/nologin simpac \
    && mkdir -p /data \
    && chown -R simpac:simpac /data \
    && chmod 700 /data

USER simpac

ENTRYPOINT ["simpac", "mcp", "/data/brain.simpac"]
