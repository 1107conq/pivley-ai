# The Pivley model server, as run on a Hugging Face Space (CPU only).
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-server.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-server.txt

COPY --chown=user pivley ./pivley
COPY --chown=user server.py .

USER user
ENV HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
