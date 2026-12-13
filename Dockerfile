
FROM python:3.11.4-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY pipeline/ ./pipeline/

COPY models/candidate_v2.joblib ./models/candidate_v2.joblib
COPY artifacts/release.json ./artifacts/release.json

ENV MODEL_SOURCE=local
ENV MODEL_PATH=models/candidate_v2.joblib
ENV LOG_DIR=logs

RUN mkdir -p logs

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
