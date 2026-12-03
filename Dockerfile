FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY nutrivision ./nutrivision
COPY research/phase2 ./research/phase2
COPY research/phase3 ./research/phase3
COPY research/phase4 ./research/phase4
COPY research/fresh_benchmark ./research/fresh_benchmark
COPY research/results/phase4_v1/application_evaluations ./evaluation
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir '.[benchmark,barcode-cv]'
ENV NUTRIVISION_RUN=/app/runs/selected NUTRIVISION_DATABASE=/app/var/history.sqlite3 TORCH_HOME=/app/data/pretrained
RUN useradd --create-home appuser && mkdir /app/var /app/runs && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "nutrivision.api:app", "--host", "0.0.0.0", "--port", "8000"]
