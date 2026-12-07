"""Reconocedor en español e inglés: Whisper large-v3-turbo (versión CTranslate2 de faster-whisper).

Whisper sabe unos 99 idiomas, pero aquí solo elige entre los dos del proyecto. Medido con 478 frases
en español: eligiendo libre, confundió 21 con otro idioma (casi siempre islandés) y las escribió en ese
idioma; limitado a español o inglés, el error por palabra bajó de 6.3 % a 5.9 %.
"""
from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np

from .audio import read_audio
from .features import resample
from .vad import VADConfig, detect_speech

MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
SAMPLE_RATE = 16000
IDIOMAS = {"es": "español", "en": "inglés"}


def elegir_idioma(probabilidades, idioma="auto"):
    """Devuelve (código, probabilidad relativa entre español e inglés). Con idioma fijo, la probabilidad es None."""
    if idioma != "auto":
        if idioma not in IDIOMAS:
            raise ValueError(f"Idioma no soportado: {idioma}. Usa auto, es o en")
        return idioma, None
    total = sum(probabilidades.get(codigo, 0.0) for codigo in IDIOMAS)
    elegido = max(IDIOMAS, key=lambda codigo: probabilidades.get(codigo, 0.0))
    return elegido, (round(probabilidades.get(elegido, 0.0) / total, 4) if total else None)


def _cuda_de_pytorch():
    """faster-whisper necesita cuBLAS y cuDNN; PyTorch ya las trae, así que no hace falta otra descarga."""
    try:
        import torch
    except ImportError:
        return
    carpeta = Path(torch.__file__).parent / "lib"
    if carpeta.is_dir() and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(carpeta))


def _model_folder():
    """Carpeta local del modelo; solo la primera vez hace falta internet."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(MODEL, revision=REVISION)


@lru_cache(maxsize=2)
def load_whisper(device_name="auto"):
    """Carga Whisper en la tarjeta (float16) o, si no hay CUDA, en el procesador (int8)."""
    _cuda_de_pytorch()
    import ctranslate2
    from faster_whisper import WhisperModel
    hay_cuda = ctranslate2.get_cuda_device_count() > 0
    if device_name == "auto":
        device_name = "cuda" if hay_cuda else "cpu"
    if device_name == "cuda" and not hay_cuda:
        raise ValueError("CUDA no está disponible; utiliza el procesador")
    return WhisperModel(_model_folder(), device=device_name, compute_type="float16" if device_name == "cuda" else "int8")


def transcribe_whisper(audio_path, idioma="auto", device_name="auto", min_confidence=0.15, vad_config=None):
    """Transcribe en español o inglés. `idioma`: "auto" (elige entre los dos), "es" o "en"."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("Parámetros de decodificación no válidos")
    if idioma != "auto":
        elegir_idioma({}, idioma)  # Validar antes de leer el audio o cargar el modelo.
    audio, rate = read_audio(audio_path)
    samples = resample(audio, rate, SAMPLE_RATE).astype(np.float32)
    voz, vad = detect_speech(samples, SAMPLE_RATE, vad_config or VADConfig())
    base = {"motor": MODEL, "vad": vad}
    if not voz:  # Whisper inventa texto con el silencio: sin voz, no se ejecuta.
        return {"texto": "", "idioma": None, "prob_idioma": None, "confianza": 0.0, "estado": "sin habla", **base,
                "nota": "El VAD no encontró voz; no se ejecutó reconocimiento"}
    model = load_whisper(device_name)
    if idioma == "auto":
        _, _, todas = model.detect_language(samples)
        codigo, prob_idioma = elegir_idioma(dict(todas))
    else:
        codigo, prob_idioma = elegir_idioma({}, idioma)
    segmentos, _ = model.transcribe(samples, language=codigo, task="transcribe", beam_size=5,
                                    condition_on_previous_text=False)
    segmentos = list(segmentos)
    texto = " ".join(s.text.strip() for s in segmentos if s.text.strip())
    tokens = sum(len(s.tokens) for s in segmentos)
    # Promedio geométrico de la probabilidad de cada token (pedazo de palabra) elegido.
    confianza = round(math.exp(sum(s.avg_logprob * len(s.tokens) for s in segmentos) / tokens), 4) if tokens else 0.0
    if not texto:
        estado = "sin texto"
    elif confianza < min_confidence:
        texto, estado = "", "voz rechazada por baja confianza"
    else:
        estado = "hipótesis del modelo"
    return {"texto": texto, "idioma": codigo, "prob_idioma": prob_idioma, "confianza": confianza, "estado": estado,
            **base, "nota": "Confianza heurística por token; debe calibrarse con un conjunto independiente"}
