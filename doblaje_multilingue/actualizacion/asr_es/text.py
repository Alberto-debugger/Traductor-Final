"""Alfabeto español y normalización de texto."""
import unicodedata

ALPHABET = " abcdefghijklmnñopqrstuvwxyzáéíóúü"


def normalize_text(text):
    text = unicodedata.normalize("NFC", text).lower()
    result = []
    for character in text:
        if character in ALPHABET:
            result.append(character)
        elif character.isspace() or unicodedata.category(character).startswith("P"):
            result.append(" ")
        else:
            raise ValueError(f"Carácter no soportado {character!r}: escribe números con letras y revisa la transcripción")
    normalized = " ".join("".join(result).split())
    if not normalized:
        raise ValueError("La transcripción no puede estar vacía")
    return normalized
