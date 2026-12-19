import React, { useState, useEffect, useRef } from 'react';
import {
  Mic, Square, Upload, Play, AudioWaveform, Languages, Volume2,
  CheckCircle2, AlertTriangle, Copy, Check, Cpu, FileAudio,
  FileText, RefreshCw, ShieldAlert
} from 'lucide-react';

const API_BASE = import.meta.env.DEV ? 'http://127.0.0.1:8000' : '';


const TARGET_LANGUAGES = [
  { code: 'none', label: 'Aucune traduction' },
  { code: 'fr', label: 'Français (FR)' },
  { code: 'ar', label: 'Arabe (AR)' },
  { code: 'en', label: 'Anglais (EN)' },
  { code: 'es', label: 'Espagnol (ES)' },
  { code: 'de', label: 'Allemand (DE)' },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [activeTab, setActiveTab] = useState('audio');

  // États audio
  const [audioFile, setAudioFile] = useState(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);

  // Paramètres du pipeline
  const [modeGmm, setModeGmm] = useState('brut');
  const [gardefou, setGardefou] = useState(true);
  const [langueTrad, setLangueTrad] = useState('fr');
  const [activerTts, setActiverTts] = useState(true);
  const [genreVoix, setGenreVoix] = useState('Femme');

  // Résultats & retour UI
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [copiedField, setCopiedField] = useState('');

  // Onglet 2 : Traduction & TTS direct depuis texte
  const [directText, setDirectText] = useState('');
  const [directTargetLang, setDirectTargetLang] = useState('ar');
  const [directVoice, setDirectVoice] = useState('Femme');
  const [directLoading, setDirectLoading] = useState(false);
  const [directResult, setDirectResult] = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((res) => res.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth(null));
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setAudioFile(file);
    setAudioPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError('');
  };

  const startRecording = async () => {
    setError('');
    setResult(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        const recordedFile = new File([blob], `micro_${Date.now()}.webm`, { type: 'audio/webm' });
        setAudioFile(recordedFile);
        setAudioPreviewUrl(URL.createObjectURL(blob));
        stream.getTracks().forEach((t) => t.stop());
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
      setRecordSeconds(0);
      timerRef.current = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    } catch {
      setError("Accès au microphone refusé ou indisponible dans le navigateur.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      clearInterval(timerRef.current);
    }
  };

  const runPipeline = async () => {
    if (!audioFile) {
      setError("Sélectionne un fichier audio ou enregistre ta voix au microphone.");
      return;
    }
    setLoading(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('file', audioFile);
      formData.append('mode_gmm', modeGmm);
      formData.append('activer_gardefou', gardefou);
      formData.append('langue_trad', langueTrad);
      formData.append('activer_tts', activerTts);
      formData.append('genre_voix', genreVoix);

      const res = await fetch(`${API_BASE}/api/pipeline`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Erreur lors du traitement');
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const runDirectTextPipeline = async () => {
    if (!directText.trim()) return;
    setDirectLoading(true);
    setError('');
    try {
      const res = await fetch(`${API_BASE}/api/text-pipeline`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          texte: directText,
          langue_cible: directTargetLang,
          genre_voix: directVoice,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Erreur de traduction');
      setDirectResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setDirectLoading(false);
    }
  };

  const handleTxtUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => setDirectText(ev.target.result || '');
    reader.readAsText(file, 'utf-8');
  };

  const copyText = (text, field) => {
    navigator.clipboard.writeText(text);
    setCopiedField(field);
    setTimeout(() => setCopiedField(''), 1800);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans antialiased">
      {/* Barre supérieure épurée */}
      <header className="border-b border-slate-200 bg-white sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-slate-900 flex items-center justify-center">
              <AudioWaveform className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">
                Audio Mining Studio
              </h1>
              <p className="text-xs text-slate-500">
                MFCC-39 + GMM-512 • Whisper ASR • Traduction • Synthèse Vocale
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {health ? (
              <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-100 text-slate-700 border border-slate-200 font-medium">
                <span className="w-2 h-2 rounded-full bg-emerald-600" />
                <Cpu className="w-3.5 h-3.5 text-slate-500" />
                {health.gpu_name} • {health.whisper_model}
              </span>
            ) : (
              <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200">
                <span className="w-2 h-2 rounded-full bg-rose-600" />
                Backend hors-ligne (port 8000)
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-8">
        {/* Sélecteur d'onglets sobre */}
        <div className="inline-flex gap-1 p-1 bg-slate-100 border border-slate-200 rounded-xl mb-8">
          <button
            onClick={() => { setActiveTab('audio'); setError(''); }}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition cursor-pointer ${
              activeTab === 'audio'
                ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <FileAudio className="w-4 h-4" />
            Pipeline Audio Complet
          </button>
          <button
            onClick={() => { setActiveTab('text'); setError(''); }}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition cursor-pointer ${
              activeTab === 'text'
                ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <FileText className="w-4 h-4" />
            Traduction & Synthèse Texte
          </button>
        </div>

        {error && (
          <div className="mb-6 p-4 rounded-xl bg-white border border-rose-300 text-rose-700 flex items-center gap-3 text-sm shadow-xs">
            <AlertTriangle className="w-5 h-5 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        {activeTab === 'audio' ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Colonne Gauche : Entrée & Paramètres */}
            <div className="lg:col-span-5 space-y-5">
              {/* Carte Source Audio */}
              <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  1. Source Audio (Fichier ou Micro)
                </h2>

                <label className="flex flex-col items-center justify-center p-6 border-2 border-dashed border-slate-300 hover:border-slate-500 rounded-xl cursor-pointer transition bg-slate-50/70">
                  <Upload className="w-6 h-6 text-slate-700 mb-2" />
                  <span className="text-sm font-medium text-slate-800 text-center">
                    {audioFile ? audioFile.name : 'Importer un fichier (.wav, .mp3, .m4a, .ogg)'}
                  </span>
                  <span className="text-xs text-slate-500 mt-1">
                    Clique pour parcourir ton ordinateur
                  </span>
                  <input type="file" accept="audio/*" onChange={handleFileChange} className="hidden" />
                </label>

                <div className="flex items-center justify-between gap-3 pt-1">
                  {!isRecording ? (
                    <button
                      onClick={startRecording}
                      className="flex-1 flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-white hover:bg-slate-50 text-slate-800 text-sm font-medium transition border border-slate-300 cursor-pointer"
                    >
                      <Mic className="w-4 h-4 text-slate-700" />
                      Enregistrer au micro
                    </button>
                  ) : (
                    <button
                      onClick={stopRecording}
                      className="flex-1 flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium transition cursor-pointer"
                    >
                      <span className="w-2 h-2 rounded-full bg-rose-500 animate-ping" />
                      <Square className="w-4 h-4" />
                      Arrêter ({recordSeconds}s)
                    </button>
                  )}
                </div>

                {audioPreviewUrl && (
                  <div className="pt-1">
                    <audio controls src={audioPreviewUrl} className="w-full h-10 rounded-lg" />
                  </div>
                )}
              </div>

              {/* Carte Paramètres */}
              <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  2. Paramètres du Pipeline
                </h2>

                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1.5">
                    Décision GMM-512 (LID)
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      { id: 'brut', label: 'Brut (argmax)' },
                      { id: 'calibre', label: 'Calibré (LogReg)' },
                    ].map((m) => (
                      <button
                        key={m.id}
                        onClick={() => setModeGmm(m.id)}
                        className={`py-2 px-3 rounded-lg text-xs font-medium border transition cursor-pointer ${
                          modeGmm === m.id
                            ? 'bg-slate-900 border-slate-900 text-white'
                            : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="flex items-center justify-between p-3 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer">
                  <div>
                    <div className="text-xs font-medium text-slate-800">Garde-fou anti-Domain Shift</div>
                    <div className="text-[11px] text-slate-500">Auto-détection Whisper si confiance GMM faible</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={gardefou}
                    onChange={(e) => setGardefou(e.target.checked)}
                    className="w-4 h-4 accent-slate-900"
                  />
                </label>

                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1.5">
                    Langue cible (Traduction)
                  </label>
                  <select
                    value={langueTrad}
                    onChange={(e) => setLangueTrad(e.target.value)}
                    className="w-full bg-white border border-slate-300 rounded-xl px-3 py-2.5 text-sm text-slate-800 focus:outline-none focus:border-slate-900"
                  >
                    {TARGET_LANGUAGES.map((l) => (
                      <option key={l.code} value={l.code}>{l.label}</option>
                    ))}
                  </select>
                </div>

                <div className="flex items-center justify-between gap-3 pt-1">
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={activerTts}
                      onChange={(e) => setActiverTts(e.target.checked)}
                      className="w-4 h-4 accent-slate-900"
                    />
                    Synthèse vocale (TTS)
                  </label>

                  <div className="flex gap-1.5">
                    {['Femme', 'Homme'].map((v) => (
                      <button
                        key={v}
                        onClick={() => setGenreVoix(v)}
                        className={`px-3 py-1 rounded-lg text-xs font-medium border transition cursor-pointer ${
                          genreVoix === v
                            ? 'bg-slate-900 border-slate-900 text-white'
                            : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        {v}
                      </button>
                    ))}
                  </div>
                </div>

                <button
                  onClick={runPipeline}
                  disabled={loading || !audioFile}
                  className="w-full py-3 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-white font-semibold text-sm flex items-center justify-center gap-2 transition cursor-pointer"
                >
                  {loading ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Analyse en cours (LID → ASR → MT → TTS)...
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4" />
                      Lancer le Pipeline Complet
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Colonne Droite : Résultats */}
            <div className="lg:col-span-7 space-y-5">
              {!result ? (
                <div className="h-full min-h-[420px] rounded-2xl bg-white border border-slate-200 flex flex-col items-center justify-center p-8 text-center">
                  <div className="w-12 h-12 rounded-xl bg-slate-100 border border-slate-200 flex items-center justify-center mb-4">
                    <Languages className="w-6 h-6 text-slate-500" />
                  </div>
                  <h3 className="text-sm font-semibold text-slate-800">En attente d'un signal audio</h3>
                  <p className="text-xs text-slate-500 max-w-sm mt-1.5 leading-relaxed">
                    Importe un extrait de <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700">test_externe/</code> ou enregistre ta voix pour afficher la langue détectée, la transcription, la traduction et l'audio synthétisé.
                  </p>
                </div>
              ) : (
                <>
                  {/* Étape 1 : Probabilités LID */}
                  <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-100">
                      <div className="flex items-center gap-2">
                        <CheckCircle2 className="w-5 h-5 text-slate-800" />
                        <span className="text-sm font-semibold text-slate-900">
                          Langue détectée : <span className="underline decoration-slate-400 underline-offset-4">{result.langue_predite}</span> ({result.code_langue.toUpperCase()})
                        </span>
                      </div>
                      <span className="text-xs text-slate-500">
                        Parole active : {result.duree_active_s}s / {result.duree_brute_s}s • {result.temps_total_s}s
                      </span>
                    </div>

                    {result.gardefou_declenche && (
                      <div className="p-3 rounded-xl bg-slate-100 border border-slate-300 text-slate-700 text-xs flex items-center gap-2">
                        <ShieldAlert className="w-4 h-4 shrink-0 text-slate-700" />
                        Garde-fou activé (confiance GMM faible) : bascule automatique vers l'auto-détection Whisper.
                      </div>
                    )}

                    <div className="space-y-2.5">
                      {result.probabilites.map((item) => {
                        const isTop = item.langue === result.langue_predite;
                        return (
                          <div key={item.code} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className={isTop ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                                {item.langue}
                              </span>
                              <span className={isTop ? 'font-semibold text-slate-900' : 'text-slate-500'}>
                                {item.probabilite}%
                              </span>
                            </div>
                            <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                              <div
                                className={`h-full rounded-full transition-all duration-500 ${
                                  isTop ? 'bg-slate-900' : 'bg-slate-300'
                                }`}
                                style={{ width: `${Math.max(item.probabilite, 2)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Étape 2 : Transcription */}
                  <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Transcription (Whisper FP32)
                      </span>
                      <button
                        onClick={() => copyText(result.transcription, 'trans')}
                        className="text-xs text-slate-500 hover:text-slate-900 flex items-center gap-1 cursor-pointer"
                      >
                        {copiedField === 'trans' ? <Check className="w-3.5 h-3.5 text-slate-900" /> : <Copy className="w-3.5 h-3.5" />}
                        {copiedField === 'trans' ? 'Copié' : 'Copier'}
                      </button>
                    </div>
                    <p
                      dir={result.code_langue === 'ar' ? 'rtl' : 'ltr'}
                      className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 text-sm leading-relaxed text-slate-900"
                    >
                      {result.transcription || '—'}
                    </p>
                  </div>

                  {/* Étape 3 : Traduction */}
                  {result.traduction && (
                    <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                          Traduction ({result.langue_cible.toUpperCase()})
                        </span>
                        <button
                          onClick={() => copyText(result.traduction, 'trad')}
                          className="text-xs text-slate-500 hover:text-slate-900 flex items-center gap-1 cursor-pointer"
                        >
                          {copiedField === 'trad' ? <Check className="w-3.5 h-3.5 text-slate-900" /> : <Copy className="w-3.5 h-3.5" />}
                          {copiedField === 'trad' ? 'Copié' : 'Copier'}
                        </button>
                      </div>
                      <p
                        dir={result.langue_cible === 'ar' ? 'rtl' : 'ltr'}
                        className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 text-sm leading-relaxed text-slate-900"
                      >
                        {result.traduction}
                      </p>
                    </div>
                  )}

                  {/* Étape 4 : Audio TTS */}
                  {result.tts_url && (
                    <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-3">
                      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600">
                        <Volume2 className="w-4 h-4 text-slate-800" />
                        Synthèse Vocale Générée (Neural TTS)
                      </div>
                      <audio controls autoPlay src={result.tts_url} className="w-full h-10" />
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        ) : (
          /* Onglet 2 : Traduction & Synthèse directe depuis Texte / .txt */
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Texte Source ou Fichier .txt
                </h2>
                <label className="text-xs font-medium text-slate-700 hover:text-slate-900 cursor-pointer underline">
                  Charger un .txt
                  <input type="file" accept=".txt" onChange={handleTxtUpload} className="hidden" />
                </label>
              </div>

              <textarea
                rows={6}
                value={directText}
                onChange={(e) => setDirectText(e.target.value)}
                placeholder="Colle ici une transcription existante..."
                className="w-full bg-slate-50 border border-slate-300 rounded-xl p-3.5 text-sm text-slate-900 focus:outline-none focus:border-slate-900"
              />

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Langue cible</label>
                  <select
                    value={directTargetLang}
                    onChange={(e) => setDirectTargetLang(e.target.value)}
                    className="w-full bg-white border border-slate-300 rounded-xl px-3 py-2 text-sm text-slate-800 focus:outline-none focus:border-slate-900"
                  >
                    {TARGET_LANGUAGES.filter((l) => l.code !== 'none').map((l) => (
                      <option key={l.code} value={l.code}>{l.label}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Voix TTS</label>
                  <select
                    value={directVoice}
                    onChange={(e) => setDirectVoice(e.target.value)}
                    className="w-full bg-white border border-slate-300 rounded-xl px-3 py-2 text-sm text-slate-800 focus:outline-none focus:border-slate-900"
                  >
                    <option value="Femme">Voix Féminine</option>
                    <option value="Homme">Voix Masculine</option>
                  </select>
                </div>
              </div>

              <button
                onClick={runDirectTextPipeline}
                disabled={directLoading || !directText.trim()}
                className="w-full py-3 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-white font-semibold text-sm flex items-center justify-center gap-2 transition cursor-pointer"
              >
                {directLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Languages className="w-4 h-4" />}
                {directLoading ? 'Traduction & synthèse...' : 'Traduire et Synthétiser'}
              </button>
            </div>

            <div className="p-5 rounded-2xl bg-white border border-slate-200 shadow-xs space-y-4">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Résultat Traduit & Audio
              </h2>
              {directResult ? (
                <>
                  <p
                    dir={directTargetLang === 'ar' ? 'rtl' : 'ltr'}
                    className="p-4 rounded-xl bg-slate-50 border border-slate-200 text-sm leading-relaxed text-slate-900 min-h-[140px]"
                  >
                    {directResult.traduction}
                  </p>
                  {directResult.tts_url && (
                    <audio controls autoPlay src={directResult.tts_url} className="w-full h-10" />
                  )}
                </>
              ) : (
                <div className="h-48 flex items-center justify-center text-xs text-slate-500">
                  Le texte traduit et le lecteur vocal apparaîtront ici.
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
