FROM python:3.10-slim

WORKDIR /app

# Install OpenMP runtime required by LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ ./app/
COPY models/ensemble_artifacts.joblib ./models/ensemble_artifacts.joblib
COPY models/inference_lookup.json ./models/inference_lookup.json
COPY models/model_comparison.json ./models/model_comparison.json

# Hugging Face Spaces uses port 7860; Render injects $PORT (default 8000)
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
