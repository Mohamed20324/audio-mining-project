import spaces  # DOIT être importé avant torch/transformers sur ZeroGPU
import os
import time
import asyncio
import tempfile
import unicodedata
import joblib
import requests
import av
import librosa
import edge_tts
import numpy as np
import torch
import gradio as gr
from transformers import pipeline
from deep_translator import MyMemoryTranslator

# ==============================================================================
# 1. CONFIGURATION & CHARGEMENT DES MODÈLES
# ==============================================================================
SR = 16000
WIN_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512

LANGUES = ["Allemand", "Anglais", "Arabe", "Espagnol", "Français"]
LANGUE_VERS_CODE = {
    "Allemand": "de", "Anglais": "en", "Arabe": "ar",
    "Espagnol": "es", "Français": "fr",
}
VOIX_EDGE = {
    "fr": {"Femme": "fr-FR-DeniseNeural", "Homme": "fr-FR-HenriNeural"},
    "ar": {"Femme": "ar-SA-ZariyahNeural", "Homme": "ar-SA-HamedNeural"},
    "en": {"Femme": "en-US-AriaNeural", "Homme": "en-US-GuyNeural"},
    "es": {"Femme": "es-ES-ElviraNeural", "Homme": "es-ES-AlvaroNeural"},
    "de": {"Femme": "de-DE-KatjaNeural", "Homme": "de-DE-ConradNeural"},
}
CIBLES_TRAD = {
    "Aucune traduction": "none",
    "Français (FR)": "fr",
    "Arabe (AR)": "ar",
    "Anglais (EN)": "en",
    "Espagnol (ES)": "es",
    "Allemand (DE)": "de",
}

def _norm(txt: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", txt.lower()) if unicodedata.category(c) != "Mn")

# Chargement des 5 GMM-512 (insensible à la casse/accents des noms de fichiers)
DOSSIER_GMM = os.path.join("4_models_gmm", "gmm_512")
fichiers_pkl = {_norm(os.path.splitext(f)[0]): os.path.join(DOSSIER_GMM, f)
                for f in os.listdir(DOSSIER_GMM) if f.endswith(".pkl")}
gmms_512 = {l: joblib.load(fichiers_pkl[_norm(l)]) for l in LANGUES}

# Chargement du calibrateur
cal_obj = joblib.load(os.path.join("4_models_gmm", "calibration.pkl"))
calibrateur_10s = cal_obj[10] if isinstance(cal_obj, dict) else cal_obj

# Chargement de Whisper-small en FP32
DEVICE = 0 if torch.cuda.is_available() else -1
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    torch_dtype=torch.float32,
    device=DEVICE,
    chunk_length_s=30,
)

# ==============================================================================
# 2. FONCTIONS AUDIO, MFCC, TRADUCTION & TTS
# ==============================================================================
def charger_audio_16k(chemin: str) -> np.ndarray:
    container = av.open(chemin)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
    chunks = []
    for frame in container.decode(audio=0):
        for r in resampler.resample(frame):
            chunks.append(r.to_ndarray().flatten())
    container.close()
    if not chunks:
        raise ValueError("Fichier audio vide ou illisible.")
    return np.concatenate(chunks).astype(np.float32)

def nettoyer_audio_local(y: np.ndarray) -> np.ndarray:
    bloc_len = 5 * SR
    fade_len = int(0.010 * SR)
    segments = []
    for start in range(0, len(y), bloc_len):
        bloc = y[start:start + bloc_len]
        rms = float(np.sqrt(np.mean(bloc ** 2)))
        if rms < 1e-4:
            continue
        bloc = np.clip(bloc * (0.1 / rms), -0.99, 0.99)
        for s, e in librosa.effects.split(bloc, top_db=25):
            if (e - s) < int(0.100 * SR):
                continue
            seg = bloc[s:e].copy()
            fl = min(fade_len, len(seg) // 2)
            seg[:fl] *= np.linspace(0.0, 1.0, fl)
            seg[-fl:] *= np.linspace(1.0, 0.0, fl)
            segments.append(seg)
    return np.concatenate(segments) if segments else y

def extraire_mfcc_39(y: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=y, sr=SR, n_mfcc=13, n_fft=N_FFT,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH, window="hamming"
    )
    delta = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    feats = np.vstack([mfcc, delta, delta2]).T.astype(np.float64)
    # CMVN locale par blocs de 500 trames (5 s)
    blocs = []
    for i in range(0, len(feats), 500):
        b = feats[i:i + 500]
        if len(b) < 2:
            continue
        mu = b.mean(axis=0, keepdims=True)
        sd = b.std(axis=0, keepdims=True)
        blocs.append((b - mu) / (sd + 1e-8))
    return np.vstack(blocs) if blocs else feats

def traduire_texte(texte: str, cible: str) -> str:
    if not texte.strip() or cible == "none":
        return ""
    try:
        url = "https://translate.googleapis.com/translate_a/single"
        r = requests.get(url, params={"client": "gtx", "sl": "auto", "tl": cible, "dt": "t", "q": texte}, timeout=10)
        if r.status_code == 200:
            return "".join(part[0] for part in r.json()[0] if part[0])
    except Exception:
        pass
    try:
        return MyMemoryTranslator(source="autodetect", target=cible).translate(texte)
    except Exception:
        return texte

def generer_tts(texte: str, code_lang: str, genre: str):
    if not texte.strip():
        return None
    voix = VOIX_EDGE.get(code_lang, VOIX_EDGE["fr"]).get(genre, "fr-FR-DeniseNeural")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(edge_tts.Communicate(texte, voix).save(tmp.name))
    finally:
        loop.close()
    return tmp.name

# ==============================================================================
# 3. HANDLERS GRADIO (DÉCORATEUR @spaces.GPU OBLIGATOIRE SUR ZEROGPU)
# ==============================================================================
@spaces.GPU(duration=60)
def lancer_pipeline(audio_path, mode_gmm, activer_gardefou, langue_trad_label, activer_tts, genre_voix):
    if not audio_path:
        raise gr.Error("Importe un fichier audio ou enregistre ta voix au microphone.")

    t0 = time.time()
    y_raw = charger_audio_16k(audio_path)
    y_clean = nettoyer_audio_local(y_raw)
    duree_brute = round(len(y_raw) / SR, 1)
    duree_active = round(len(y_clean) / SR, 1)

    # 1. LID (GMM-512)
    feats = extraire_mfcc_39(y_clean)
    scores = np.array([[gmms_512[l].score(feats) for l in LANGUES]])

    langue_brute = LANGUES[int(np.argmax(scores))]
    langue_calibree = str(calibrateur_10s.predict(scores)[0])
    langue_pred = langue_brute if mode_gmm == "Brut (argmax)" else langue_calibree
    code_src = LANGUE_VERS_CODE[langue_pred]

    if mode_gmm == "Brut (argmax)":
        s_shift = (scores[0] - np.max(scores[0])) * 2.0
        probas_aff = np.exp(s_shift) / np.sum(np.exp(s_shift))
        classes_aff = LANGUES
    else:
        probas_aff = calibrateur_10s.predict_proba(scores)[0]
        classes_aff = calibrateur_10s.classes_

    probas_dict = {str(l): float(p) for l, p in zip(classes_aff, probas_aff)}
    conf_max = max(probas_dict.values())
    scores_tries = np.sort(scores[0])[::-1]
    marge = float(scores_tries[0] - scores_tries[1])

    gardefou_declenche = bool(activer_gardefou and (conf_max < 0.55 or marge < 0.15))
    code_whisper = None if gardefou_declenche else code_src

    # 2. ASR (Whisper FP32)
    gen_kwargs = {"task": "transcribe"}
    if code_whisper:
        gen_kwargs["language"] = code_whisper
    asr_out = asr_pipe({"array": y_raw, "sampling_rate": SR}, generate_kwargs=gen_kwargs)
    transcription = asr_out.get("text", "").strip()

    # 3. Traduction (MT)
    code_cible = CIBLES_TRAD[langue_trad_label]
    traduction = traduire_texte(transcription, code_cible) if (code_cible != "none" and code_cible != code_src) else ""

    # 4. Synthèse vocale (TTS)
    audio_tts = None
    if activer_tts:
        texte_tts = traduction if traduction else transcription
        lang_tts = code_cible if traduction else code_src
        audio_tts = generer_tts(texte_tts, lang_tts, genre_voix)

    temps_total = round(time.time() - t0, 2)
    statut = f"**Langue détectée : {langue_pred} ({code_src.upper()})** — Parole active : {duree_active} s / {duree_brute} s • Temps : {temps_total} s"
    if gardefou_declenche:
        statut += "\n\n⚠️ **Garde-fou activé** (confiance GMM faible) : bascule automatique vers l'auto-détection Whisper."

    return statut, probas_dict, transcription, traduction, audio_tts

def lancer_texte_direct(texte, langue_cible_label, genre_voix):
    if not texte.strip():
        raise gr.Error("Saisis un texte à traduire.")
    code_cible = CIBLES_TRAD[langue_cible_label]
    trad = traduire_texte(texte, code_cible)
    audio_tts = generer_tts(trad, code_cible, genre_voix)
    return trad, audio_tts

# ==============================================================================
# 4. INTERFACE GRADIO CLAIRE ET ÉPURÉE (DOIT S'APPELER `demo` SUR ZEROGPU)
# ==============================================================================
with gr.Blocks(theme=gr.themes.Base(primary_hue="slate", neutral_hue="slate"), title="Audio Mining Studio") as demo:
    gr.Markdown("## Audio Mining Studio\n**MFCC-39 + CMVN + GMM-512 • Whisper-small (FP32) • Traduction Cascade • Edge-TTS**")

    with gr.Tabs():
        with gr.Tab("Pipeline Audio Complet"):
            with gr.Row():
                with gr.Column(scale=5):
                    inp_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="1. Source Audio (Fichier ou Micro)")
                    inp_mode = gr.Radio(["Brut (argmax)", "Calibré (LogReg)"], value="Brut (argmax)", label="Décision GMM-512 (LID)")
                    inp_gf = gr.Checkbox(value=True, label="Garde-fou anti-Domain Shift (auto-détection Whisper si confiance faible)")
                    inp_trad = gr.Dropdown(list(CIBLES_TRAD.keys()), value="Français (FR)", label="Langue cible (Traduction)")
                    with gr.Row():
                        inp_tts = gr.Checkbox(value=True, label="Synthèse vocale (TTS)")
                        inp_voix = gr.Radio(["Femme", "Homme"], value="Femme", label="Voix")
                    btn_run = gr.Button("Lancer le Pipeline Complet", variant="primary")

                with gr.Column(scale=7):
                    out_statut = gr.Markdown("En attente d'un signal audio...")
                    out_probas = gr.Label(num_top_classes=5, label="Distribution des probabilités (LID)")
                    out_trans = gr.Textbox(label="Transcription (Whisper FP32)", lines=3)
                    out_trad = gr.Textbox(label="Traduction", lines=3)
                    out_tts = gr.Audio(label="Synthèse Vocale (Edge-TTS)", autoplay=True)

            btn_run.click(
                fn=lancer_pipeline,
                inputs=[inp_audio, inp_mode, inp_gf, inp_trad, inp_tts, inp_voix],
                outputs=[out_statut, out_probas, out_trans, out_trad, out_tts],
            )

        with gr.Tab("Traduction & Synthèse Texte"):
            with gr.Row():
                with gr.Column():
                    txt_in = gr.Textbox(label="Texte source", lines=5, placeholder="Colle ici un texte...")
                    txt_lang = gr.Dropdown([k for k in CIBLES_TRAD if k != "Aucune traduction"], value="Arabe (AR)", label="Langue cible")
                    txt_voix = gr.Radio(["Femme", "Homme"], value="Femme", label="Voix TTS")
                    btn_txt = gr.Button("Traduire et Synthétiser", variant="primary")
                with gr.Column():
                    txt_out = gr.Textbox(label="Texte traduit", lines=5)
                    txt_audio = gr.Audio(label="Audio synthétisé", autoplay=True)

            btn_txt.click(fn=lancer_texte_direct, inputs=[txt_in, txt_lang, txt_voix], outputs=[txt_out, txt_audio])

if __name__ == "__main__":
    demo.launch()
