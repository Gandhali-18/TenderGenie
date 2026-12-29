FROM python:3.11-slim

WORKDIR /app

# Install dependencies in a separate layer
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy API code
COPY main.py .

# Create non-root user
RUN useradd --create-home appuser

RUN chown -R appuser:appuser /app

USER appuser

ENV MODEL_PATH=/models/best_model.pth

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
