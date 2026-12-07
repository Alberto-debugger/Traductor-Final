"""Reconocedor de voz: wav2vec2 preentrenado en español, con la librería Transformers.

La revisión del modelo va fija para que los resultados medidos no cambien si el autor
lo actualiza en Hugging Face.
"""
from functools import lru_cache
import logging
import os
from pathlib import Path
import re

import numpy as np
import torch

from .audio import read_audio
from .features import resample
from .text import normalize_text
from .vad import VADConfig, detect_speech

MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-spanish"
REVISION = "96d7e9b4e4a78af515a3c6d3cee7c0826045d276"
SAMPLE_RATE = 16000
# Hasta aquí el modelo recibe el audio completo: así se midió. Cortado por el VAD, el ruido
# suelto se volvía palabras inventadas ("hola cómo estás" pasó a "holal cómo estás scuela").
WHOLE_SECONDS = 30
FILES = ["config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json", "pytorch_model.bin"]


def choose_device(value="auto"):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no está disponible; utiliza --device cpu")
    return torch.device(value)


def merge_transcripts(left, right, maximum_overlap=6):
    """Une dos tramos sin repetir las palabras del solapamiento."""
    left_words, right_words = left.split(), right.split()
    for size in range(min(maximum_overlap, len(left_words), len(right_words)), 0, -1):
        if left_words[-size:] == right_words[:size]:
            right_words = right_words[size:]
            break
    return " ".join(left_words + right_words)


def clean_text(text):
    """Pasa la salida del modelo a nuestro alfabeto; su vocabulario además trae la ö."""
    text = re.sub(r"[^\w\s]|\d|_", " ", text.lower().replace("ö", "o"))
    return normalize_text(text) if text.strip() else ""


def _model_folder():
    """Carpeta local del modelo; solo la primera vez hace falta internet.

    Con la variable ASR_MODELO los archivos van directo a esa carpeta, sin la caché de
    Hugging Face, cuyas rutas anidadas pasan el límite de 260 caracteres de Windows.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    local = os.environ.get("ASR_MODELO")
    if local:
        if all((Path(local) / name).is_file() for name in FILES):
            return local
        return snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, local_dir=local)
    try:
        return snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES)


@lru_cache(maxsize=2)
def load_recognizer(device_name="auto"):
    """Carga el modelo y devuelve una función: muestras a 16 kHz -> (texto, confianza)."""
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    from transformers.utils import logging as transformers_logging
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    device = choose_device(device_name)
    folder = _model_folder()
    processor = Wav2Vec2Processor.from_pretrained(folder)
    model = Wav2Vec2ForCTC.from_pretrained(folder).to(device).eval()
    if device.type == "cuda":
        model = model.half()  # Mitad de memoria; la tarjeta de la laptop tiene 6 GB.
    blank = processor.tokenizer.pad_token_id

    def recognize(samples):
        values = processor(np.asarray(samples, dtype=np.float32), sampling_rate=SAMPLE_RATE,
                           return_tensors="pt").input_values.to(device, model.dtype)
        with torch.inference_mode():
            probabilities = model(values).logits[0].float().softmax(-1)
        best = probabilities.max(-1)
        spoken = best.indices != blank
        confidence = float(best.values[spoken].mean()) if spoken.any() else 0.0
        return clean_text(processor.batch_decode(best.indices[None])[0]), confidence

    return recognize


def transcribe_wav2vec(audio_path, device_name="auto", min_confidence=0.15, vad_config=None):
    if not 0 <= min_confidence <= 1:
        raise ValueError("Parámetros de decodificación no válidos")
    audio, rate = read_audio(audio_path)
    if len(audio) / rate > 2 * 60 * 60:
        raise ValueError("Divide archivos de más de dos horas antes de transcribir")
    samples = resample(audio, rate, SAMPLE_RATE)
    segments, vad = detect_speech(samples, SAMPLE_RATE, vad_config or VADConfig())
    if not segments:
        return {"texto": "", "segmentos": [], "confianza": 0.0, "estado": "sin habla", "vad": vad,
                "motor": MODEL, "nota": "El VAD no encontró voz; no se ejecutó reconocimiento"}
    recognize = load_recognizer(device_name)
    spans = ([(0, len(samples))] if len(samples) <= WHOLE_SECONDS * SAMPLE_RATE
             else [(s.start_sample, s.end_sample) for s in segments])
    transcript, items = "", []
    for first, last in spans:
        text, confidence = recognize(samples[first:last])
        start, end = first / SAMPLE_RATE, last / SAMPLE_RATE
        rejected = not text or confidence < min_confidence
        items.append({"inicio": round(start, 3), "fin": round(end, 3), "texto": text,
                      "confianza": round(confidence, 4), "rechazado": rejected})
        if not rejected:
            transcript = merge_transcripts(transcript, text) if transcript else text
    usable = [item["confianza"] for item in items if not item["rechazado"]]
    return {"texto": transcript, "segmentos": items, "confianza": round(float(np.mean(usable)), 4) if usable else 0.0,
            "estado": "hipótesis del modelo" if usable else "voz rechazada por baja confianza", "vad": vad,
            "motor": MODEL, "nota": "Confianza acústica heurística; debe calibrarse con un conjunto independiente"}
