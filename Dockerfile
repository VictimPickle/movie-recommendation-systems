FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY recommender recommender
COPY frontend frontend
COPY experiments experiments
COPY scripts scripts
CMD ["python", "-m", "uvicorn", "backend.app:app_factory", "--factory", "--host", "0.0.0.0"]
