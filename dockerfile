# Use Python 3.11 (required for compatibility with JAX/moscot)
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Create directories for data
RUN mkdir -p /app/data/raw/datasets /app/data/processed

# Set environment variables
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Default command (override with docker run)
CMD ["python", "scripts/run_pipeline.py", "--config", "configs/default.yaml", "--time-key", "day"]