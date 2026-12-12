# docker build -t ropk .
# docker run --rm -v "$PWD":/projeto ropk python validacao/rodar_todas.py
FROM python:3.11-slim
WORKDIR /projeto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["python", "validacao/rodar_todas.py"]
