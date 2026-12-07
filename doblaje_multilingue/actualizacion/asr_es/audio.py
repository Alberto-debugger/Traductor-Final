"""Entrada/salida de audio. No contiene reconocimiento ni modelos."""
import math
from pathlib import Path
import wave

import numpy as np

from .vad import VADConfig


def read_audio(path):
    """Lee WAV PCM con la biblioteca estándar; otros formatos usan soundfile."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as source:
            rate, channels = source.getframerate(), source.getnchannels()
            width = source.getsampwidth()
            raw = source.readframes(source.getnframes())
        if width == 1:
            samples = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
        elif width in (2, 4):
            samples = np.frombuffer(raw, f"<i{width}").astype(np.float64)
            samples /= 2 ** (width * 8 - 1)
        elif width == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            values = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            samples = ((values ^ 0x800000) - 0x800000) / 8388608.0
        else:
            raise ValueError(f"WAV PCM de {width} bytes no soportado")
        samples = samples.reshape(-1, channels).mean(axis=1)
    except (wave.Error, EOFError):
        try:
            import soundfile as sf
        except ImportError as error:
            raise ValueError("Este formato necesita soundfile; instala requirements_asr.txt") from error
        samples, rate = sf.read(str(path), dtype="float64", always_2d=True)
        samples = samples.mean(axis=1)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Audio vacío o no finito: {path}")
    return samples, int(rate)


def write_wav(path, samples, rate=16000):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"El archivo ya existe: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())


def record(path, seconds=5.0):
    if not 0.5 <= seconds <= 30:
        raise ValueError("La grabación debe durar entre 0.5 y 30 segundos")
    if Path(path).exists():
        raise FileExistsError(f"El archivo ya existe: {path}")
    try:
        import sounddevice as sd
    except ImportError as error:
        raise ValueError("Instala sounddevice con requirements_asr.txt para usar el micrófono") from error
    # Grabar a la frecuencia nativa evita exigir soporte de 16 kHz al dispositivo.
    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    print(f"Grabando {seconds:g} segundos. Habla ahora...", flush=True)
    samples = sd.rec(round(seconds * rate), samplerate=rate, channels=1, dtype="float32")
    sd.wait()
    write_wav(path, samples[:, 0], rate)
    return {"archivo": str(Path(path).resolve()), "segundos": seconds, "frecuencia": rate}


class SilenceStopper:
    """Decide, cuadro por cuadro de 30 ms, cuándo dejar de grabar.

    Usa los umbrales de vad.py: es voz si la energía supera en 10 dB al ruido del cuarto
    (y nunca menos de -55 dB), y solo cuenta si dura al menos 180 ms seguidos, para que un
    golpe no cuente. A diferencia de vad.py, aquí el ruido se estima solo con los cuadros
    que NO son voz: si alguien habla sin pausas, su voz no puede volverse "ruido" y cortar
    la grabación a media frase.
    """
    FRAME_MS = 30

    def __init__(self, rate, silence_seconds=1.5, wait_seconds=10.0, max_seconds=30.0, config=VADConfig()):
        if not 0 < silence_seconds <= 10 or not 0 < wait_seconds <= 30 or not 0.5 <= max_seconds <= 30:
            raise ValueError("Silencio de 0 a 10 s, espera de 0 a 30 s y máximo de 0.5 a 30 s")
        self.rate, self.config = rate, config
        self.wait_seconds, self.max_seconds = wait_seconds, max_seconds
        self.frame = round(rate * self.FRAME_MS / 1000)
        self.silence_frames = math.ceil(silence_seconds * 1000 / self.FRAME_MS)
        self.speech_frames = math.ceil(config.min_speech_ms / self.FRAME_MS)
        self.samples, self.pending, self.quiet = 0, np.empty(0), []
        self.voice_run = self.silence_run = 0
        self.heard_voice = False

    @property
    def seconds(self):
        return self.samples / self.rate

    def push(self, block):
        """Recibe un bloque del micrófono; devuelve el motivo para parar o None para seguir."""
        x = np.concatenate([self.pending, np.asarray(block, dtype=np.float64).ravel()])
        used = 0
        while len(x) - used >= self.frame:
            reason = self._next_frame(x[used:used + self.frame])
            used += self.frame
            if reason:
                return reason
        self.pending = x[used:]
        return None

    def _next_frame(self, frame):
        self.samples += len(frame)
        frame = frame - frame.mean()
        energy_db = 20 * math.log10(max(math.sqrt(float(np.mean(frame * frame))), 1e-10))
        noise_db = float(np.percentile(self.quiet, 20)) if self.quiet else energy_db
        threshold_db = max(self.config.absolute_threshold_db, noise_db + self.config.relative_threshold_db)
        if energy_db >= threshold_db:
            self.voice_run += 1
            self.silence_run += 1  # Aún no se sabe si es voz o un golpe.
            if self.voice_run >= self.speech_frames:
                self.heard_voice, self.silence_run = True, 0
        else:
            self.voice_run = 0
            self.silence_run += 1
            if energy_db > self.config.digital_silence_db:  # El micrófono arrancando no es el cuarto.
                self.quiet.append(energy_db)
        if self.seconds >= self.max_seconds - 1e-9:
            return "máximo"
        if self.heard_voice and self.silence_run >= self.silence_frames:
            return "silencio"
        if not self.heard_voice and self.seconds >= self.wait_seconds:
            return "sin voz"
        return None


def record_until_silence(path, silence_seconds=1.5, wait_seconds=10.0, max_seconds=30.0, stop=None):
    """Graba hasta que, después de hablar, pasan `silence_seconds` sin voz.

    `stop` es opcional: una función que devuelve True para cortar antes (el botón de la interfaz).
    """
    if Path(path).exists():
        raise FileExistsError(f"El archivo ya existe: {path}")
    try:
        import sounddevice as sd
    except ImportError as error:
        raise ValueError("Instala sounddevice con requirements_asr.txt para usar el micrófono") from error
    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    stopper = SilenceStopper(rate, silence_seconds, wait_seconds, max_seconds)
    blocks, reason = [], None
    print(f"Habla ahora... la grabación se corta sola tras {silence_seconds:g} s de silencio "
          f"(máximo {max_seconds:g} s).", flush=True)
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32") as stream:
        while not reason:
            block, _ = stream.read(round(rate * 0.05))
            blocks.append(block[:, 0].copy())
            reason = stopper.push(block[:, 0]) or (stop and stop() and "detenido")
    samples = np.concatenate(blocks)
    write_wav(path, samples, rate)
    return {"archivo": str(Path(path).resolve()), "segundos": round(len(samples) / rate, 2), "frecuencia": rate,
            "motivo": reason, "voz_detectada": stopper.heard_voice}
