# FILE: Dockerfile - packages the chatbot as a container. Data, certificate and .env are mounted at run time.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY requirements-optional.txt .
RUN grep -E '^[a-z]' requirements-optional.txt | while read pkg; do pip install --no-cache-dir "$pkg" || echo "skipped $pkg"; done
COPY . .
RUN useradd -m appuser && mkdir -p results data/index && chown -R appuser /app
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
