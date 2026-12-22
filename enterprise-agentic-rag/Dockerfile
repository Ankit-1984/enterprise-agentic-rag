FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY enterprise_rag ./enterprise_rag
COPY data ./data
RUN useradd -m app && mkdir /app/var && chown app /app/var
USER app
ENV RAG_DB_PATH=/app/var/rag.db
EXPOSE 8000
CMD ["uvicorn", "enterprise_rag.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
