FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model at build time so the image is ready to serve immediately.
RUN python data/generate_data.py && python src/train.py

EXPOSE 5000

CMD ["python", "api/app.py"]
