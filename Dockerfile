# The website and the worker in one image. On the Pi the app runs from a
# virtualenv (see scripts/deploy_pi.sh); this image is for trying the site on
# any machine and for running it somewhere other than a Pi.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POLO_DATA_DIR=/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY polo/ polo/

# Not root: the app only ever writes to /data.
RUN useradd --system --uid 10001 --home-dir /app polo \
    && mkdir /data && chown polo /data
USER polo
VOLUME /data
EXPOSE 8000

ARG RELEASE=dev
ENV POLO_RELEASE=$RELEASE

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status != 200)"]

CMD ["uvicorn", "polo.web.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
