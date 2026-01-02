# Gunakan Python versi ringan
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .

# Install dependencies
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose port 8080
EXPOSE 8080

# Perintah untuk menjalankan aplikasi saat container nyala
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]