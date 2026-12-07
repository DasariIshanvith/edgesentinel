FROM python:3.14-slim
# libgomp1: OpenMP runtime for XGBoost on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
RUN pip install --no-cache-dir --no-deps -e .
# models/, data/ and reports/ are mounted at runtime (see docker-compose.yml)
EXPOSE 8000 8501
CMD ["uvicorn", "edgesentinel.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
