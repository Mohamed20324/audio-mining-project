# Audio Mining Studio — Identification de la Langue (MFCC–GMM) & Pipeline Hybride Speech-to-Speech

![Python](https://img.shields.io/badge/Python-3.10+-1B365D?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Tailwind_CSS-0F172A?style=flat-square&logo=react&logoColor=white)
![PyTorch](https://img.shields.io/badge/Whisper-FP32_PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

Système complet d'**Audio Mining** développé dans le cadre du **Master Sciences des Données et Systèmes Intelligents (SDSI — S3)** à la **Faculté des Sciences et Techniques de Fès (FST Fès)**.

Le projet associe un classifieur acoustique statistique (**39 MFCC + CMVN + GMM-512**) conçu de zéro sur un corpus multi-locuteurs multilingue à un pipeline hybride de **transcription (OpenAI Whisper)**, **traduction automatique multilingue** et **synthèse vocale neuronale (Edge-TTS)**, piloté via une application Web **FastAPI / React**.

> **Démo en ligne :** `[https://huggingface.co/spaces/Moha23/audio-mining-project]`

---

## Aperçu de l'interface Web

L'interface (React + Vite + Tailwind CSS) permet d'importer un fichier audio (`.wav`, `.mp3`, `.m4a`, `.ogg`) ou d'enregistrer directement au microphone (`WebM/Opus` décodé via `PyAV`), de comparer en direct les décisions **GMM Brut** vs **Calibré**, d'activer le **garde-fou anti-Domain Shift** et d'écouter la synthèse vocale traduite (avec prise en charge RTL pour l'Arabe).

| Paramétrage & Source Audio | Résultats LID, Transcription, Traduction & TTS |
| :---: | :---: |
| ![Interface Paramètres](assets/interface_pipeline.png) | ![Interface Résultats](assets/interface_resultat.png) |

---

## Architecture du Pipeline

![Architecture Globale](assets/fig1_architecture.png)

| Étape | Rôle | Technologie / Méthode | Coût VRAM |
| :--- | :--- | :--- | :---: |
| **1. Prétraitement** | Nettoyage acoustique | Mono 16 kHz, RMS locale (blocs 5 s, cible 0,1), VAD (`top_db=25`), fondu 10 ms | 0 Mo (CPU) |
| **2. Paramétrisation** | Extraction acoustique | 39 paramètres (13 MFCC + 13 $\Delta$ + 13 $\Delta\Delta$), Hamming 25 ms / pas 10 ms, CMVN locale (5 s) | 0 Mo (CPU) |
| **3. LID** | Identification de langue | 5 modèles **GMM-512** (covariance diagonale, EM) + calibration `LogisticRegression` | 0 Mo (CPU) |
| **4. Garde-fou** | Sécurité *Domain Shift* | Bascule vers l'auto-détection Whisper si confiance $< 55\,\%$ ou marge $< 0{,}15$ | 0 Mo (CPU) |
| **5. ASR** | Transcription parole $\rightarrow$ texte | **OpenAI `whisper-small` en FP32** (évite l'overflow NaN FP16 sur GTX 1650 4 Go) | ~1,1 Go GPU |
| **6. MT & TTS** | Traduction & Synthèse vocale | Cascade API JSON / MyMemory + voix neuronales **Edge-TTS** (repli `pyttsx3`) | 0 Mo (CPU) |

---

## Résultats Expérimentaux (5 Langues — Locuteurs Inédits)

Corpus équilibré multi-locuteurs (*speaker-disjoint*) couvrant **Allemand, Anglais, Arabe (MSA), Espagnol et Français** (~60 min utiles par langue issues de LibriSpeech, Multilingual LibriSpeech et SADA22-MSA, soit 1 047 500 trames en Train et 526 000 trames en Test).

### Évolution sur Test selon la durée de segmentation (`GMM-512`)

| Durée d'analyse | Trames | Segments Test | TIC Brut (`argmax`) | TIC Calibré (`LogReg`) |
| :--- | :---: | :---: | :---: | :---: |
| **5 secondes** | 500 | 1 052 | 87,55 % | 83,27 % |
| **10 secondes (Retenu)** | 1 000 | 526 | **89,92 %** | **85,93 %** |
| **15 secondes** | 1 500 | 350 | 90,29 % | 86,00 % |

* **Choix de 10 s :** gain net de +2,37 pts par rapport à 5 s (réduction de variance par la loi des grands nombres), alors que 15 s n'apporte que +0,37 pt pour +50 % de latence.
* **Mode Brut vs Calibré :** le mode Brut (`argmax`) est retenu par défaut pour la décision finale (89,92 %), tandis que le calibrateur fournit la distribution de confiance pour l'interface et le garde-fou.

| Validation selon $M$ et temps EM | Matrice de Confusion — Test 10 s (`GMM-512`) | Architecture du Pipeline |
| :---: | :---: | :---: |
| ![Validation GMM](assets/image.png) | ![Matrice de Confusion](assets/Matrice_confusion.png) | ![Architecture du Pipeline](assets/pipeline.png) |


## Installation et Lancement en Local

### 1. Cloner le dépôt
```bash
git clone [https://github.com/Mohamed20324/audio-mining-project.git](https://github.com/Mohamed20324/audio-mining-project.git)
cd audio-mining-project
```

### 2. Lancer le Backend (FastAPI — Port `8000`)
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
* Vérification santé API : `http://127.0.0.1:8000/api/health`
* Documentation Swagger interactive : `http://127.0.0.1:8000/docs`

### 3. Lancer le Frontend (React + Vite — Port `5173`)
Dans un second terminal :
```bash
cd frontend
npm install
npm run dev
```
Ouvrir **`http://localhost:5173`** dans le navigateur.

---

## Équipe & Encadrement

Ce projet a été réalisé en binôme dans le cadre du module **Audio Mining (Master SDSI — S3, FST Fès, 2026–2027)** :

* **Mohamed El Mardi** — [@Mohamed20324](https://github.com/Mohamed20324)
* **Arraoui Abderrahmane** — [@abderrahmanearraoui](https://github.com/abderrahmanearraoui)

**Encadré par :** Pr. Kharroubi Jamal (Faculté des Sciences et Techniques de Fès).
