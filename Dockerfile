# --- Étape 1 : Compilation de l'interface React / Tailwind ---
FROM node:20-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# --- Étape 2 : Backend FastAPI + PyTorch CPU + Modèles GMM-512 ---
FROM python:3.11-slim

# Dépendances système pour PyAV / soundfile / librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

# Utilisateur non-root (UID 1000 obligatoire sur Hugging Face Spaces)
RUN useradd -m -u 1000 user

WORKDIR /app

# PyTorch version CPU uniquement (image 3x plus légère et build rapide)
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r backend/requirements.txt

# Copie du code backend, des modèles GMM-512 et du frontend compilé
COPY backend/ ./backend/
COPY 4_models_gmm/gmm_512/ ./4_models_gmm/gmm_512/
COPY 4_models_gmm/calibration.pkl ./4_models_gmm/calibration.pkl
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Création des dossiers d'écriture avec les droits pour l'utilisateur 1000
RUN mkdir -p 5_transcriptions 6_traductions 7_synthese_vocale backend/temp_uploads && \
    chown -R user:user /app

USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["uvicorn", "main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
