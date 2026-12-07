"""Etapa 1: reconocer vocales aisladas (a, e, i, o, u).

Reutiliza lo del ASR: remuestreo, FFT, filtros Mel y detector de voz propios.
El clasificador es una regresión logística multiclase escrita con NumPy.

Representación (elegida solo con datos italianos: hablantes nuevos y Parkinson):
media y desviación de las bandas Mel por debajo de 4 kHz, en ventanas de 0.5 s.
Ahí están los dos primeros formantes, que son los que distinguen a las vocales;
las bandas altas dependen sobre todo del micrófono.
"""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .audio import read_audio
from .features import FeatureConfig, extract_features, mel_filters, resample
from .vad import detect_speech

VOWELS = "aeiou"
MAX_HZ = 4000
WINDOW_FRAMES = 50  # 0.5 s con saltos de 10 ms
WINDOW_HOP = 25
MAX_WINDOWS = 12  # Las grabaciones largas no deben pesar más que las cortas.
COPY_SUFFIX = re.compile(r"_(pitch|speed)$")  # Copias aumentadas del proyecto de vocales.


@dataclass
class VowelRecording:
    windows: np.ndarray  # (ventanas, características)
    label: int
    speaker: str
    name: str


def low_bands(config=FeatureConfig()):
    """Bandas Mel cuyo centro queda por debajo de MAX_HZ."""
    centers = mel_filters(config).argmax(axis=1) * config.sample_rate / config.n_fft
    return centers < MAX_HZ


def vowel_windows(samples, rate, config=FeatureConfig()):
    """Recorta la voz, calcula log-Mel y resume cada ventana de 0.5 s."""
    x = resample(np.asarray(samples, dtype=np.float64), rate, config.sample_rate)
    segments, _ = detect_speech(x, config.sample_rate)
    if segments:
        longest = max(segments, key=lambda s: s.end_sample - s.start_sample)
        x = x[longest.start_sample:longest.end_sample]
    features = extract_features(x, config.sample_rate, config)[:, low_bands(config)]
    starts = list(range(0, max(1, len(features) - WINDOW_FRAMES + 1), WINDOW_HOP))
    if len(starts) > MAX_WINDOWS:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, MAX_WINDOWS).round().astype(int)]
    windows = [features[s:s + WINDOW_FRAMES] for s in starts]
    return np.array([np.concatenate([w.mean(axis=0), w.std(axis=0)]) for w in windows], dtype=np.float32)


def load_italian(root, group="22 Elderly Healthy Control"):
    """Vocales sostenidas del dataset Italian Parkinson's Voice and Speech (archivos V[AEIOU][12]*.wav)."""
    folder = Path(root) / group
    paths = sorted(folder.rglob("V[AEIOU][12]*.wav"))
    if not paths:
        raise ValueError(f"No hay vocales V[AEIOU][12]*.wav en {folder}")
    recordings = []
    for path in paths:
        samples, rate = read_audio(path)
        recordings.append(VowelRecording(vowel_windows(samples, rate), VOWELS.index(path.name[1].lower()),
                                         path.parent.name, path.name))
    return recordings


def load_folder(root, speaker=None):
    """Carpeta con subcarpetas a/ e/ i/ o/ u/; ignora las copias _pitch y _speed."""
    root = Path(root)
    recordings = []
    for label, vowel in enumerate(VOWELS):
        for path in sorted((root / vowel).glob("*.wav")):
            if COPY_SUFFIX.search(path.stem):
                continue
            samples, rate = read_audio(path)
            recordings.append(VowelRecording(vowel_windows(samples, rate), label, speaker or root.name,
                                             f"{vowel}/{path.name}"))
    if not recordings:
        raise ValueError(f"No hay audios en {root}/a, e, i, o, u")
    return recordings


class VowelClassifier:
    """Regresión logística multiclase (softmax) con descenso de gradiente."""

    def __init__(self, mean, std, weights, bias):
        self.mean, self.std, self.weights, self.bias = mean, std, weights, bias

    @classmethod
    def fit(cls, recordings, epochs=400, learning_rate=0.5, l2=1e-3):
        X = np.concatenate([r.windows for r in recordings]).astype(np.float64)
        y = np.concatenate([np.full(len(r.windows), r.label) for r in recordings])
        mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
        Z = (X - mean) / std
        model = cls(mean, std, np.zeros((Z.shape[1], len(VOWELS))), np.zeros(len(VOWELS)))
        targets = np.eye(len(VOWELS))[y]
        for _ in range(epochs):
            gradient = (model._softmax(Z) - targets) / len(Z)
            model.weights -= learning_rate * (Z.T @ gradient + l2 * model.weights)
            model.bias -= learning_rate * gradient.sum(axis=0)
        return model

    def _softmax(self, Z):
        scores = Z @ self.weights + self.bias
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def probabilities(self, windows):
        """Promedia las probabilidades de todas las ventanas de una grabación."""
        return self._softmax((np.asarray(windows, dtype=np.float64) - self.mean) / self.std).mean(axis=0)

    def predict(self, windows):
        probabilities = self.probabilities(windows)
        return VOWELS[int(probabilities.argmax())], probabilities

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, weights=self.weights, bias=self.bias)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        return cls(data["mean"], data["std"], data["weights"], data["bias"])


def score(predictions, labels):
    """Precisión global, por vocal y matriz de confusión (filas = real, columnas = predicha)."""
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    confusion = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
    for real, predicted in zip(labels, predictions):
        confusion[real, predicted] += 1
    per_vowel = {v: round(float(confusion[i, i] / confusion[i].sum()), 4) if confusion[i].sum() else None
                 for i, v in enumerate(VOWELS)}
    return {"precision": round(float(np.mean(predictions == labels)), 4), "grabaciones": int(len(labels)),
            "por_vocal": per_vowel,
            "confusion": {v: dict(zip(VOWELS, map(int, confusion[i]))) for i, v in enumerate(VOWELS)}}


def evaluate(model, recordings):
    predictions = [int(model.probabilities(r.windows).argmax()) for r in recordings]
    return score(predictions, [r.label for r in recordings])


def cross_validate_by_speaker(recordings, **fit_options):
    """Deja fuera a un hablante cada vez: mide qué tan bien reconoce voces que nunca oyó."""
    speakers = sorted({r.speaker for r in recordings})
    if len(speakers) < 2:
        raise ValueError("La validación por hablante necesita al menos dos hablantes")
    predictions, labels = [], []
    for speaker in speakers:
        model = VowelClassifier.fit([r for r in recordings if r.speaker != speaker], **fit_options)
        for recording in (r for r in recordings if r.speaker == speaker):
            predictions.append(int(model.probabilities(recording.windows).argmax()))
            labels.append(recording.label)
    return {"hablantes": len(speakers), **score(predictions, labels)}
