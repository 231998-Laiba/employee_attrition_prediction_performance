# Backend image: Flask API that serves the attrition model
# 1. Start from a small official Python image
FROM python:3.12-slim

# 2. Work inside /app in the container
WORKDIR /app

# 3. Install the Python packages first (Docker caches this step)
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=300 --retries 10 -r requirements.txt

# 4. Copy the backend code and the trained model
COPY . .

# 5. The API listens on port 5000
EXPOSE 5000

# 6. Start the API (gunicorn = production web server for Flask; 0.0.0.0 = reachable from outside the container)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
