# Using a slim Python 3.11 image — small enough to be reasonable,
# new enough for the match syntax we use in the cache module.
FROM python:3.11-slim

WORKDIR /app

# system deps for sentence-transformers (torch ships with native libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-build: the embeddings and chroma store need to exist before the API
# starts. In a real deployment you'd mount a volume here.
# For the purposes of this submission, run prepare_embeddings.py and
# clustering.py locally first, then docker build.
# If you want a fully self-contained image, uncomment the two lines below:
# RUN python prepare_embeddings.py
# RUN python clustering.py

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
