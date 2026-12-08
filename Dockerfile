FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=7860

# CPU-only PyTorch keeps the image small enough for free hosting
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Run as a non-root user (required by Hugging Face Spaces, safer everywhere)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user . .
# Bake the embedding model into the image so the first request isn't slow
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn neuroroute.api:app --host 0.0.0.0 --port ${PORT}"]
