FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home app && mkdir var && chown app var
USER app
# Download the embedding model at build time so the first visitor doesn't wait for it.
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ONNXMiniLM_L6_V2()(['warm up'])"
COPY . .
EXPOSE 8000
CMD ["uvicorn", "apps.api:app", "--host", "0.0.0.0", "--port", "8000"]
