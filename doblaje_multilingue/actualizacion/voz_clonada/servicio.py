"""Servicio de voz clonada: Chatterbox multilingüe cargado una vez, atendiendo pedidos JSON por stdin/stdout.

Corre con el Python de su propio entorno (venvs\\voz_clonada), porque Chatterbox necesita torch 2.6 y numpy 1.26.
Arriba solo se importa lo que también existe en el entorno principal, para poder probar las reglas desde ahí.

Protocolo (una línea JSON por mensaje):
  al arrancar  -> {"listo": true, "dispositivo": "cuda"}
  {"id": 1, "accion": "hablar", "texto", "idioma", "muestra", "salida", "cfg_weight"}
               -> {"id": 1, "ok": true, "salida": "...", "segundos": 6.1, "repetidos": 0}
  {"id": 2, "accion": "parecido", "audio", "voces": [...]}
               -> {"id": 2, "ok": true, "parecidos": [0.81, 0.42]}
  si algo falla -> {"id": ..., "ok": false, "error": "..."}; el servicio sigue atendiendo.
"""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import wave

import numpy as np

# Pedazos de hasta 150 caracteres: un texto de 203 divagó (27 s de audio para 13 s de texto), y frases sueltas
# muy cortas pierden contexto y timbre (parecido 0.75 contra 0.80 con el texto junto; medido el 2026-11-22).
MAXIMO = 150
PAUSA = 0.25    # Segundos de silencio entre frases.
SEMILLA = 7     # La misma frase suena igual si se repite.
# Un pedazo que se enreda (repite o inventa sonidos) sale mucho más lento de lo normal. Medido el 2026-11-23 con 66
# audios: el único enredado iba a 5.6 caracteres por segundo; los demás, de 7.7 para arriba. Es un solo caso malo,
# así que el límite es provisional. En frases cortas el silencio pesa demasiado y la velocidad no sirve.
VELOCIDAD_MINIMA = 7.0
MINIMO_LENTO = 40
CFG_REPETIR = 0.5
SEMILLA_REPETIR = 8
SR_HUELLA = 16000  # El codificador de hablante trabaja a 16 kHz; si recibe otra, remuestrea con resampy (no instalado).


def _acotar(frase, maximo, separador=r"(?<=,)\s+"):
    """Parte una frase larga en comas (o, si no hay, en espacios) sin pasar de `maximo` caracteres."""
    if len(frase) <= maximo:
        return [frase]
    partes = re.split(separador, frase) if separador else frase.split()
    if len(partes) == 1:
        return _acotar(frase, maximo, None) if separador else [frase]  # Una sola palabra enorme se deja así.
    return _juntar([sub for parte in partes for sub in (_acotar(parte, maximo, None) if len(parte) > maximo else [parte])],
                   maximo)


def _juntar(partes, maximo):
    """Junta partes seguidas, separadas por un espacio, mientras quepan en `maximo` caracteres."""
    pedazos, actual = [], ""
    for parte in partes:
        if actual and len(actual) + 1 + len(parte) > maximo:
            pedazos.append(actual)
            actual = parte
        else:
            actual = f"{actual} {parte}" if actual else parte
    if actual:
        pedazos.append(actual)
    return pedazos


def partir_frases(texto, maximo=MAXIMO):
    """Pedazos de hasta `maximo` caracteres que cortan en fin de frase (., ? y !), juntando frases cortas.

    Una frase más larga que `maximo` se corta en comas o, si no hay, en espacios.
    """
    frases = [f for f in re.split(r"(?<=[.?!])\s+", " ".join(texto.split())) if f]
    return _juntar([pedazo for frase in frases for pedazo in _acotar(frase, maximo)], maximo)


def escribir_wav(ruta, muestras, sr):
    """WAV mono de 16 bits, sin depender de soundfile."""
    pcm = (np.clip(np.asarray(muestras, dtype=np.float64), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(ruta), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(int(sr))
        archivo.writeframes(pcm.tobytes())


def recortar_silencio(ruta, sr=None):
    """Audio mono sin el silencio del principio y del final: Chatterbox solo usa los primeros segundos.

    Con `sr`, librosa remuestrea al leer (con soxr, que sí está instalado).
    """
    import librosa
    audio, sr = librosa.load(str(ruta), sr=sr, mono=True)
    recortado, _ = librosa.effects.trim(audio, top_db=35)
    return (recortado if len(recortado) else audio), sr


def _a_numpy(wav):
    if hasattr(wav, "cpu"):
        wav = wav.squeeze(0).detach().cpu().numpy()
    return np.asarray(wav, dtype=np.float32).reshape(-1)


def _semilla(valor):
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(valor)


class Motor:
    """Lo que el servicio sabe hacer con un modelo ya cargado: hablar y medir parecidos."""

    def __init__(self, tts, recortar=recortar_silencio, carpeta_tmp=None):
        self.tts, self.recortar, self.carpeta_tmp = tts, recortar, carpeta_tmp
        self._huellas = {}
        self.repetidos = 0  # Pedazos que se generaron dos veces en el último `hablar`.

    def _generar(self, pedazo, idioma, muestra, cfg_weight, semilla):
        _semilla(semilla)
        return _a_numpy(self.tts.generate(pedazo, language_id=idioma, audio_prompt_path=muestra,
                                          cfg_weight=cfg_weight))

    def _sin_enredos(self, pedazo, idioma, muestra, cfg_weight):
        """Genera un pedazo; si sale demasiado lento, lo intenta una vez más y se queda con el más corto."""
        audio = self._generar(pedazo, idioma, muestra, cfg_weight, SEMILLA)
        if len(pedazo) < MINIMO_LENTO or len(pedazo) * self.tts.sr >= VELOCIDAD_MINIMA * len(audio):
            return audio
        self.repetidos += 1
        try:
            return min(audio, self._generar(pedazo, idioma, muestra, CFG_REPETIR, SEMILLA_REPETIR), key=len)
        except Exception:  # Sin memoria, por ejemplo: el primer audio es mejor que ninguno.
            return audio

    def hablar(self, texto, idioma, muestra, salida, cfg_weight):
        """Genera `texto` con la voz de `muestra`, frase por frase, y lo guarda en `salida`. Devuelve segundos."""
        pedazos = partir_frases(texto)
        if not pedazos:
            raise ValueError("No hay texto para decir")
        audio, sr = self.recortar(muestra)
        descriptor, temporal = tempfile.mkstemp(suffix=".wav", dir=self.carpeta_tmp)
        os.close(descriptor)
        partes, self.repetidos = [], 0
        try:
            escribir_wav(temporal, audio, sr)
            pausa = np.zeros(round(PAUSA * self.tts.sr), dtype=np.float32)
            for pedazo in pedazos:
                audio = self._sin_enredos(pedazo, idioma, temporal, cfg_weight)
                if partes:
                    partes.append(pausa)
                partes.append(audio)
        finally:
            os.remove(temporal)
        unido = np.concatenate(partes)
        Path(salida).parent.mkdir(parents=True, exist_ok=True)
        escribir_wav(salida, unido, self.tts.sr)
        return round(len(unido) / self.tts.sr, 2)

    def _huella(self, ruta):
        audio, sr = self.recortar(ruta, SR_HUELLA)
        return np.asarray(self.tts.ve.embeds_from_wavs([audio], sample_rate=sr, as_spk=True), dtype=np.float64)

    def parecidos(self, audio, voces):
        """Similitud coseno (huellas normalizadas) entre la frase y cada voz registrada."""
        frase = self._huella(audio)
        resultado = []
        for voz in voces:
            llave = (str(voz), os.path.getmtime(voz) if os.path.exists(voz) else None)
            if llave not in self._huellas:
                self._huellas[llave] = self._huella(voz)
            resultado.append(round(float(frase @ self._huellas[llave]), 4))
        return resultado


def atender(peticion, motor):
    """Responde un pedido. Un error se contesta como error y no detiene el servicio."""
    ident = peticion.get("id")
    try:
        accion = peticion.get("accion")
        if accion == "hablar":
            segundos = motor.hablar(peticion["texto"], peticion["idioma"], peticion["muestra"], peticion["salida"],
                                    float(peticion["cfg_weight"]))
            return {"id": ident, "ok": True, "salida": peticion["salida"], "segundos": segundos,
                    "repetidos": motor.repetidos}
        if accion == "parecido":
            return {"id": ident, "ok": True, "parecidos": motor.parecidos(peticion["audio"], list(peticion["voces"]))}
        raise ValueError(f"Acción desconocida: {accion}")
    except Exception as error:  # Memoria llena, audio ilegible, idioma raro...: se contesta y se sigue.
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"id": ident, "ok": False, "error": f"{type(error).__name__}: {error}"}


def main():
    respuestas = sys.stdout
    sys.stdout = sys.stderr  # Lo que Chatterbox imprima no debe mezclarse con las respuestas.
    sys.stdin.reconfigure(encoding="utf-8-sig")  # Acepta el BOM que agrega PowerShell al usar una tubería.
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    motor = Motor(ChatterboxMultilingualTTS.from_pretrained(device=dispositivo))

    def responder(mensaje):
        respuestas.write(json.dumps(mensaje, ensure_ascii=True) + "\n")
        respuestas.flush()

    responder({"listo": True, "dispositivo": dispositivo})
    for linea in sys.stdin:
        if not linea.strip():
            break
        try:
            peticion = json.loads(linea)
        except json.JSONDecodeError as error:
            responder({"id": None, "ok": False, "error": f"JSON inválido: {error}"})
            continue
        responder(atender(peticion, motor))


if __name__ == "__main__":
    main()
