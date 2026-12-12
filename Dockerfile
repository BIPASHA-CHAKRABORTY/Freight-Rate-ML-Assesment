# Container image used by Render (and reproducible locally):
#   docker build -t freight-rate . && docker run -p 8000:8000 freight-rate
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime, which the slim image does not ship.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as an ordinary user rather than root.
RUN useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["python", "src/serve.py", "--host", "0.0.0.0", "--no-browser"]
