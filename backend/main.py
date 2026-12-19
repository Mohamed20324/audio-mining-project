import os
import re
import time
import shutil
import asyncio
import warnings
import concurrent.futures
from typing import Optional
from fastapi.staticfiles import StaticFiles
import av
import joblib
import requests
import torch
import librosa
import soundfile as sf
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from deep_translator import MyMemoryTranslator

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CHEMINS DU PROJET & CONSTANTES ACOUSTIQUES (COMPATIBLE JUPYTER & UVICORN)
# ==============================================================================
if "__file__" in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

DOSSIER_PROJET = (
    os.path.abspath(os.path.join(BASE_DIR, ".."))
    if os.path.basename(BASE_DIR).lower() == "backend"
    else BASE_DIR
)

DOSSIER_MFCC           = os.path.join(DOSSIER_PROJET, "3_dataset_mfcc")
DOSSIER_GMM            = os.path.join(DOSSIER_PROJET, "4_models_gmm")
DOSSIER_TRANSCRIPTIONS = os.path.join(DOSSIER_PROJET, "5_transcriptions")
DOSSIER_TRADUCTIONS    = os.path.join(DOSSIER_PROJET, "6_traductions")
DOSSIER_SYNTHESE       = os.path.join(DOSSIER_PROJET, "7_synthese_vocale")
DOSSIER_UPLOADS        = os.path.join(DOSSIER_PROJET, "backend", "temp_uploads")

for d in [DOSSIER_TRANSCRIPTIONS, DOSSIER_TRADUCTIONS, DOSSIER_SYNTHESE, DOSSIER_UPLOADS]:
    os.makedirs(d, exist_ok=True)

SR = 16000
MEILLEUR_N = 512
LANGUES = ["Allemand", "Anglais", "Arabe", "Espagnol", "Français"]
LANGUE_VERS_CODE = {
    "Allemand": "de", "Anglais": "en", "Arabe": "ar", "Espagnol": "es", "Français": "fr"
}

VOIX_NEURALES = {
    "fr": {"Femme": "fr-FR-DeniseNeural",  "Homme": "fr-FR-HenriNeural"},
    "ar": {"Femme": "ar-SA-ZariyahNeural", "Homme": "ar-SA-HamedNeural"},
    "en": {"Femme": "en-US-JennyNeural",   "Homme": "en-US-GuyNeural"},
    "es": {"Femme": "es-ES-ElviraNeural",  "Homme": "es-ES-AlvaroNeural"},
    "de": {"Femme": "de-DE-KatjaNeural",   "Homme": "de-DE-ConradNeural"},
}

CODES_MYMEMORY = {
    "fr": "french", "ar": "arabic", "en": "english", "es": "spanish", "de": "german"
}

WIN_LENGTH   = int(0.025 * SR)
HOP_LENGTH   = int(0.010 * SR)
FADE_SAMPLES = int(0.010 * SR)

# ==============================================================================
# 2. CHARGEMENT DES MODÈLES (GMM-512 + CALIBRATEUR + WHISPER FP32)
# ==============================================================================
print(f"[*] Initialisation depuis : {DOSSIER_PROJET}")
gmms_512 = {
    l: joblib.load(os.path.join(DOSSIER_GMM, f"gmm_{MEILLEUR_N}", f"{l}.pkl"))
    for l in LANGUES
}

chemin_cal = os.path.join(DOSSIER_GMM, "calibration.pkl")
if os.path.exists(chemin_cal):
    meta = joblib.load(chemin_cal)
    calibrateur_10s = meta.get("calibrateur_10s") or meta["calibrateurs"][10]
else:
    segs_val = []
    for l in LANGUES:
        arr = np.load(os.path.join(DOSSIER_MFCC, l, "val_mfcc.npy")).astype(np.float64)
        for i in range(len(arr) // 1000):
            segs_val.append((arr[i * 1000 : (i + 1) * 1000], l))
    Xv = np.array([[gmms_512[l].score(seg) for l in LANGUES] for seg, _ in segs_val])
    yv = [lv for _, lv in segs_val]
    calibrateur_10s = LogisticRegression(max_iter=1000).fit(Xv, yv)
    joblib.dump({"meilleur_n": MEILLEUR_N, "calibrateur_10s": calibrateur_10s}, chemin_cal)

# FP32 (float32) pour éviter l'overflow NaN ('!!!!') sur GTX 1650
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOM_MODELE_WHISPER = "openai/whisper-small"

print(f"[*] Chargement de {NOM_MODELE_WHISPER} sur {DEVICE.upper()} en FP32...")
whisper_processor = WhisperProcessor.from_pretrained(NOM_MODELE_WHISPER)
whisper_model = WhisperForConditionalGeneration.from_pretrained(NOM_MODELE_WHISPER).to(DEVICE)
whisper_model.eval()
print("[OK] Backend prêt !")

# ==============================================================================
# 3. FONCTIONS AUDIO, LID, ASR, MT ET TTS
# ==============================================================================
def lire_audio_universel(chemin: str, sr_cible: int = SR) -> np.ndarray:
    """Lit WAV, MP3, OGG, FLAC ainsi que les flux WebM enregistrés depuis le navigateur."""
    try:
        with open(chemin, "rb") as f:
            y, sr_orig = sf.read(f, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr_orig != sr_cible:
            y = librosa.resample(y, orig_sr=sr_orig, target_sr=sr_cible)
        if y.size > 0:
            return y.astype(np.float32)
    except Exception:
        pass

    try:
        container = av.open(chemin)
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=sr_cible)
        frames = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                frames.append(resampled.to_ndarray().flatten())
        container.close()
        if frames:
            return np.concatenate(frames).astype(np.float32)
    except Exception:
        pass

    y, _ = librosa.load(chemin, sr=sr_cible, mono=True)
    return y.astype(np.float32)


def nettoyer_audio_local(y_raw: np.ndarray, bloc_s: int = 5) -> np.ndarray:
    taille_bloc = bloc_s * SR
    morceaux = []
    for i in range(0, len(y_raw), taille_bloc):
        bloc = y_raw[i : i + taille_bloc]
        rms = np.sqrt(np.mean(bloc ** 2))
        if rms < 1e-4:
            continue
        bloc_norm = np.clip(bloc * (0.1 / rms), -0.99, 0.99)
        for debut, fin in librosa.effects.split(bloc_norm, top_db=25):
            seg = bloc_norm[debut:fin].copy()
            if len(seg) < int(0.1 * SR):
                continue
            if len(seg) > 2 * FADE_SAMPLES:
                rampe = np.linspace(0.0, 1.0, FADE_SAMPLES, dtype=np.float32)
                seg[:FADE_SAMPLES] *= rampe
                seg[-FADE_SAMPLES:] *= rampe[::-1]
            morceaux.append(seg)
    return np.concatenate(morceaux) if morceaux else np.array([], dtype=np.float32)


def extraire_mfcc_39(y: np.ndarray, taille_bloc: int = 500, garder_reste: bool = True) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=y, sr=SR, n_mfcc=13, n_fft=512,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH, window="hamming"
    )
    X = np.vstack([mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2)]).T.astype(np.float64)
    nb_blocs = len(X) // taille_bloc
    if nb_blocs == 0:
        return (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    blocs = []
    for i in range(nb_blocs):
        b = X[i * taille_bloc : (i + 1) * taille_bloc]
        blocs.append((b - b.mean(axis=0, keepdims=True)) / (b.std(axis=0, keepdims=True) + 1e-8))
    if garder_reste and (len(X) % taille_bloc) >= 100:
        b = X[nb_blocs * taille_bloc :]
        blocs.append((b - b.mean(axis=0, keepdims=True)) / (b.std(axis=0, keepdims=True) + 1e-8))
    return np.vstack(blocs)


def transcrire_signal(y_raw: np.ndarray, code_langue: Optional[str] = None) -> str:
    taille_chunk = 30 * SR
    morceaux = []
    for debut in range(0, len(y_raw), taille_chunk):
        chunk = y_raw[debut : debut + taille_chunk].astype(np.float32)
        if len(chunk) < int(0.4 * SR):
            continue
        inputs = whisper_processor(chunk, sampling_rate=SR, return_tensors="pt")
        input_features = inputs.input_features.to(DEVICE, dtype=torch.float32)

        gen_kwargs = {"task": "transcribe"}
        if code_langue is not None:
            gen_kwargs["language"] = code_langue

        with torch.no_grad():
            pred_ids = whisper_model.generate(input_features, **gen_kwargs)

        txt = whisper_processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        if txt:
            morceaux.append(txt)

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return " ".join(morceaux).strip()


def decouper_texte(texte: str, taille_max: int = 1500):
    mots = texte.split()
    blocs, courant, longueur = [], [], 0
    for mot in mots:
        if longueur + len(mot) + 1 > taille_max and courant:
            blocs.append(" ".join(courant))
            courant, longueur = [mot], len(mot)
        else:
            courant.append(mot)
            longueur += len(mot) + 1
    if courant:
        blocs.append(" ".join(courant))
    return blocs


def traduire_texte_safe(texte: str, code_source: str = "auto", code_cible: str = "fr") -> str:
    texte = texte.strip()
    if not texte or code_cible == "none" or code_source == code_cible:
        return texte
    try:
        url = "https://translate.googleapis.com/translate_a/single"
        sorties = []
        for b in decouper_texte(texte, 1500):
            r = requests.get(
                url,
                params={"client": "gtx", "sl": code_source, "tl": code_cible, "dt": "t", "q": b},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            sorties.append("".join(seg[0] for seg in data[0] if seg and seg[0]))
            time.sleep(0.4)
        return " ".join(sorties)
    except Exception:
        src = CODES_MYMEMORY.get(code_source, "french")
        tgt = CODES_MYMEMORY.get(code_cible, "french")
        if src == tgt:
            return texte
        mm = MyMemoryTranslator(source=src, target=tgt)
        return " ".join(mm.translate(b) for b in decouper_texte(texte, 450))


def _run_async_thread(coro):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


async def _edge_tts_async(texte: str, voix: str, chemin_mp3: str):
    import edge_tts
    await edge_tts.Communicate(text=texte, voice=voix).save(chemin_mp3)


def generer_tts(texte: str, code_langue: str = "fr", genre: str = "Femme", prefixe: str = "demo") -> Optional[str]:
    texte = texte.strip()
    if not texte:
        return None
    code = code_langue if code_langue in VOIX_NEURALES else "fr"
    voix = VOIX_NEURALES[code][genre]
    horodatage = time.strftime("%Y%m%d_%H%M%S")
    nom_mp3 = f"{prefixe}_{code}_{horodatage}.mp3"
    chemin_mp3 = os.path.join(DOSSIER_SYNTHESE, nom_mp3)
    try:
        _run_async_thread(_edge_tts_async(texte, voix, chemin_mp3))
        return nom_mp3
    except Exception:
        import pyttsx3
        nom_wav = f"{prefixe}_{code}_{horodatage}.wav"
        chemin_wav = os.path.join(DOSSIER_SYNTHESE, nom_wav)
        eng = pyttsx3.init()
        eng.save_to_file(texte, chemin_wav)
        eng.runAndWait()
        return nom_wav


# ==============================================================================
# 4. APPLICATION FASTAPI & ENDPOINTS
# ==============================================================================
app = FastAPI(title="Audio Mining Hybrid API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media/synthese", StaticFiles(directory=DOSSIER_SYNTHESE), name="synthese")
app.mount("/media/uploads", StaticFiles(directory=DOSSIER_UPLOADS), name="uploads")


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "device": DEVICE.upper(),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "gmm_model": f"GMM-{MEILLEUR_N}",
        "whisper_model": f"{NOM_MODELE_WHISPER} (FP32)",
        "langues": LANGUES,
    }


@app.post("/api/pipeline")
async def run_audio_pipeline(
    file: UploadFile = File(...),
    mode_gmm: str = Form("brut"),
    activer_gardefou: bool = Form(True),
    langue_trad: str = Form("fr"),
    activer_tts: bool = Form(True),
    genre_voix: str = Form("Femme"),
):
    t0 = time.time()
    nom_orig = file.filename or f"micro_{int(time.time())}.webm"
    nom_propre = re.sub(r"[^\w\-.]", "_", nom_orig)
    chemin_upload = os.path.join(DOSSIER_UPLOADS, f"{int(time.time())}_{nom_propre}")

    with open(chemin_upload, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        y_raw = lire_audio_universel(chemin_upload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Impossible de décoder l'audio : {e}")

    y_clean = nettoyer_audio_local(y_raw)
    if len(y_clean) < SR:
        raise HTTPException(status_code=422, detail="Moins d'une seconde de parole active détectée.")

        # 1. Identification de la langue (GMM-512)
    feats = extraire_mfcc_39(y_clean, garder_reste=True)
    scores = np.array([[gmms_512[l].score(feats) for l in LANGUES]])

    langue_brute = LANGUES[int(np.argmax(scores))]
    langue_calibree = str(calibrateur_10s.predict(scores)[0])
    langue_pred = langue_brute if mode_gmm == "brut" else langue_calibree
    code_src = LANGUE_VERS_CODE[langue_pred]

    if mode_gmm == "brut":
        # Softmax sur les log-vraisemblances brutes (même ordre garanti que argmax)
        s_shift = (scores[0] - np.max(scores[0])) * 2.0
        probas_aff = np.exp(s_shift) / np.sum(np.exp(s_shift))
        classes_aff = LANGUES
    else:
        probas_aff = calibrateur_10s.predict_proba(scores)[0]
        classes_aff = calibrateur_10s.classes_

    probabilites = sorted(
        [{"langue": str(l), "code": LANGUE_VERS_CODE[str(l)], "probabilite": round(float(p) * 100, 1)}
         for l, p in zip(classes_aff, probas_aff)],
        key=lambda x: x["probabilite"],
        reverse=True,
    )

    conf_max = probabilites[0]["probabilite"] / 100.0
    scores_tries = np.sort(scores[0])[::-1]
    marge = float(scores_tries[0] - scores_tries[1])

    gardefou_declenche = bool(activer_gardefou and (conf_max < 0.55 or marge < 0.15))
    code_whisper = None if gardefou_declenche else code_src


    # 2. Transcription Whisper (FP32)
    texte_transcrit = transcrire_signal(y_raw, code_langue=code_whisper)

    base_nom = os.path.splitext(nom_propre)[0]
    chemin_txt = os.path.join(DOSSIER_TRANSCRIPTIONS, f"{base_nom}_{code_src}.txt")
    with open(chemin_txt, "w", encoding="utf-8") as f:
        f.write(texte_transcrit)

    # 3. Traduction
    texte_traduit = ""
    chemin_trad = None
    if langue_trad != "none" and texte_transcrit:
        src_trad = code_src if not gardefou_declenche else "auto"
        texte_traduit = traduire_texte_safe(texte_transcrit, code_source=src_trad, code_cible=langue_trad)
        chemin_trad = os.path.join(DOSSIER_TRADUCTIONS, f"{base_nom}_trad_{langue_trad}.txt")
        with open(chemin_trad, "w", encoding="utf-8") as f:
            f.write(texte_traduit)
        langue_tts = langue_trad
        texte_tts = texte_traduit
    else:
        langue_tts = code_src
        texte_tts = texte_transcrit

    # 4. Synthèse vocale (TTS)
    tts_url = None
    if activer_tts and texte_tts:
        nom_tts = generer_tts(texte_tts, code_langue=langue_tts, genre=genre_voix, prefixe=base_nom)
        if nom_tts:
            tts_url = f"/media/synthese/{nom_tts}"


    return {
        "fichier": nom_orig,
        "duree_brute_s": round(len(y_raw) / SR, 1),
        "duree_active_s": round(len(y_clean) / SR, 1),
        "langue_predite": langue_pred,
        "code_langue": code_src,
        "langue_brute": langue_brute,
        "langue_calibree": langue_calibree,
        "confiance": round(conf_max * 100, 1),
        "gardefou_declenche": gardefou_declenche,
        "probabilites": probabilites,
        "transcription": texte_transcrit,
        "traduction": texte_traduit,
        "langue_cible": langue_trad,
        "tts_url": tts_url,
        "temps_total_s": round(time.time() - t0, 2),
        "fichiers_sauvegardes": {
            "transcription": chemin_txt,
            "traduction": chemin_trad,
        },
    }


class TextRequest(BaseModel):
    texte: str
    langue_cible: str = "ar"
    genre_voix: str = "Femme"


@app.post("/api/text-pipeline")
def run_text_pipeline(req: TextRequest):
    if not req.texte.strip():
        raise HTTPException(status_code=400, detail="Le texte est vide.")
    traduit = traduire_texte_safe(req.texte, code_source="auto", code_cible=req.langue_cible)
    horodatage = time.strftime("%Y%m%d_%H%M%S")
    chemin_trad = os.path.join(DOSSIER_TRADUCTIONS, f"texte_{horodatage}_trad_{req.langue_cible}.txt")
    with open(chemin_trad, "w", encoding="utf-8") as f:
        f.write(traduit)

    nom_tts = generer_tts(traduit, code_langue=req.langue_cible, genre=req.genre_voix, prefixe="texte")
    tts_url = f"http://127.0.0.1:8000/media/synthese/{nom_tts}" if nom_tts else None
    return {
        "traduction": traduit,
        "tts_url": tts_url,
        "fichier_traduction": chemin_trad,
    }
FRONTEND_DIST = os.path.join(DOSSIER_PROJET, "frontend", "dist")
if os.path.exists(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")