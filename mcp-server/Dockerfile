FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy server code and env
COPY server.py .
COPY .env .

# Expose port
EXPOSE 3001

# Run server
CMD ["python", "server.py"]
