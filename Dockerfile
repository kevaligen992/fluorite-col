FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY src ./src
COPY tests ./tests
COPY pyproject.toml ./pyproject.toml

EXPOSE 18615

CMD ["python3", "-m", "fluorite_col.cli", "serve", "--host", "0.0.0.0", "--port", "18615"]
