# Use an official, lightweight Python image as a foundation
FROM python:3.10-slim

# Install the critical Linux system dependencies required for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set our working directory inside the container
WORKDIR /app

# Copy the requirements file first to cache the heavy installations
COPY requirements.txt .

# Install all the Python packages (FastAPI, Ultralytics, OpenCV, etc.)
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your framework (models, test videos, main.py, etc.)
COPY . .

# Expose the port FastAPI uses to communicate
EXPOSE 8000

# The command to start the engine when the container wakes up on AWS
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]