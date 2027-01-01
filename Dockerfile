FROM python:3.12-slim

# System deps: FFmpeg (existing renders) + Node 22 + Chrome libraries for
# Remotion (/story and /manim renders run HERE on EC2, not on TG_TAG/Heroku).
# Manim fallback libs (cairo/pango) are included too; manim itself is
# installed from requirements.txt.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    fontconfig \
    curl \
    ca-certificates \
    gcc \
    g++ \
    libcairo2-dev \
    libpango1.0-dev \
    pkg-config \
    python3-dev \
    libnss3 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libxkbcommon0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libasound2 \
    libpangocairo-1.0-0 \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Remotion deps for /story + /manim (package.json + lockfile copied from TG_TAG).
COPY package.json package-lock.json ./
RUN npm install --no-audit --no-fund \
    && npx remotion browser ensure

COPY . .
# node_modules from the layer above must survive the source copy.
RUN chmod +x /app/docker-entrypoint.sh
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "bot.py"]
