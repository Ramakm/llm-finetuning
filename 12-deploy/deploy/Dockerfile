# The small CPU server. Build from the Fine-tuning folder, after project 02 has made runs/merged:
#   docker build -f 12-deploy/deploy/Dockerfile -t nimbu .
#   docker run -e API_KEY=choose-a-strong-key -p 8000:8000 nimbu
FROM python:3.13-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers fastapi uvicorn
WORKDIR /app
COPY 05-openai-serving/serve/ serve/
COPY 02-lora-qlora/runs/merged/ runs/merged/
RUN useradd --create-home nimbu
USER nimbu
EXPOSE 8000
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
