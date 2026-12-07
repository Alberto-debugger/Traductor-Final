"""Traductor español ↔ inglés: Opus-MT (Marian) en el procesador, sin internet una vez descargado.

Va entre Whisper y la voz clonada. Opus-MT aprendió con oraciones sueltas, por eso el texto se traduce una por una.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import threading

MODELOS = {
    ("es", "en"): ("Helsinki-NLP/opus-mt-es-en", "c96e2c5399ebfae4fc43d9669556b9afa74bb69d"),
    ("en", "es"): ("Helsinki-NLP/opus-mt-en-es", "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"),
}
PESOS = "pytorch_model.bin"
# El repositorio trae el mismo modelo en varios formatos: solo se baja el de PyTorch.
ARCHIVOS = ["config.json", "generation_config.json", "tokenizer_config.json", "source.spm", "target.spm",
            "vocab.json", PESOS]
IDIOMAS_MT = ("es", "en")
_CANDADO = threading.Lock()  # La carga adelantada y la primera frase pueden coincidir.


class ErrorTraduccion(RuntimeError):
    """El modelo no devolvió una traducción."""


def disponible():
    """Hay traductor si están sus bibliotecas (no se importan: transformers tarda)."""
    return all(importlib.util.find_spec(nombre) is not None for nombre in ("sentencepiece", "transformers"))


def oraciones(texto):
    """Corta después de ., ? o ! seguidos de espacio."""
    return [o for o in re.split(r"(?<=[.?!])\s+", " ".join(texto.split())) if o]


def destinos(idioma, modo):
    """Idiomas en que se responde, en orden. `modo`: "mismo", "es", "en" o "ambos"."""
    if modo == "mismo":
        return [idioma]
    if modo == "ambos":
        return [idioma] + [otro for otro in IDIOMAS_MT if otro != idioma]
    if modo in IDIOMAS_MT:
        return [modo]
    raise ValueError(f"Respuesta no soportada: {modo}. Usa mismo, es, en o ambos")


def carpeta_modelo(de, a):
    """Carpeta local del modelo; solo la primera vez hace falta internet."""
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError
    nombre, revision = MODELOS[de, a]
    try:
        carpeta = Path(huggingface_hub.snapshot_download(nombre, revision=revision, allow_patterns=ARCHIVOS,
                                                         local_files_only=True))
        if (carpeta / PESOS).is_file():  # La carpeta puede existir con la descarga a medias.
            return carpeta
    except LocalEntryNotFoundError:
        pass
    return Path(huggingface_hub.snapshot_download(nombre, revision=revision, allow_patterns=ARCHIVOS))


@lru_cache(maxsize=2)
def cargar(de, a):
    """Devuelve una función que traduce una lista de oraciones. Se carga una vez por dirección."""
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    carpeta = carpeta_modelo(de, a)
    tokenizador = MarianTokenizer.from_pretrained(carpeta)
    modelo = MarianMTModel.from_pretrained(carpeta).to("cpu").eval()

    def traducir_oraciones(frases):
        with torch.no_grad():
            salida = modelo.generate(**tokenizador(frases, return_tensors="pt", padding=True), num_beams=4)
        return tokenizador.batch_decode(salida, skip_special_tokens=True)

    return traducir_oraciones


def _listo(de, a):
    with _CANDADO:
        return cargar(de, a)


def preparar():
    """Carga las dos direcciones por adelantado: la primera vez tarda (23.9 s medidos, casi todo en importar)."""
    for de, a in MODELOS:
        _listo(de, a)


def traducir(texto, de, a):
    """Traduce `texto` de un idioma a otro ("es" o "en")."""
    for idioma in (de, a):
        if idioma not in IDIOMAS_MT:
            raise ValueError(f"Idioma no soportado para traducir: {idioma}. Usa es o en")
    if de == a:
        return texto
    frases = oraciones(texto)
    traduccion = " ".join(t.strip() for t in _listo(de, a)(frases) if t.strip()) if frases else ""
    if not traduccion:
        raise ErrorTraduccion("el traductor no devolvió texto")
    return traduccion
