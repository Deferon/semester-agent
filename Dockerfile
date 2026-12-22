FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 IBYM_BIND=0.0.0.0 IBYM_DATA=/state
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
RUN useradd --uid 10001 --create-home semester && mkdir /state && chown semester:semester /state
COPY *.py *.html *.txt materials.json ./
COPY demo/ demo/
USER semester
EXPOSE 8779
HEALTHCHECK --interval=10s --timeout=4s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8779/', timeout=3)"
CMD ["python","app.py"]
