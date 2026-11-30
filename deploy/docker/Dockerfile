# T2PW web server image (web + worker use the same image). Build from the repo root:
#   docker build -f deploy/docker/Dockerfile -t t2pw-web .
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src:/app/deploy/docker
WORKDIR /app
# The web server needs no streamlit (t2pw.app is never imported) and no test/lint tools.
COPY requirements.txt .
RUN grep -viE '^(streamlit|pytest|ruff)' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt && rm /tmp/req.txt
COPY src ./src
# The tracked data files the server reads (allow-list, not all of data/).
COPY data/enrichment_cache.json data/id_mapping_cache.json data/pathwhiz_id_db.json data/pwc_id_skip.json ./data/
COPY data/webserver/organisms.json ./data/webserver/organisms.json
COPY reference/PW000001.pwml reference/PW012926.pwml ./reference/
COPY deploy/docker/t2pw_container.py ./deploy/docker/t2pw_container.py
RUN useradd --create-home --uid 10001 t2pw && chown -R t2pw:t2pw /app && mkdir /data && chown t2pw:t2pw /data
USER t2pw
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "--factory", "t2pw_container:create_app", "--host", "0.0.0.0", "--port", "8000"]
