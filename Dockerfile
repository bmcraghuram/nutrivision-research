FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY nutrivision ./nutrivision
ENV NUTRIVISION_RUN=/app/runs/historical_seed42 NUTRIVISION_DATABASE=/app/var/history.sqlite3
RUN useradd --create-home appuser && mkdir /app/var /app/runs && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "nutrivision.api:app", "--host", "0.0.0.0", "--port", "8000"]
