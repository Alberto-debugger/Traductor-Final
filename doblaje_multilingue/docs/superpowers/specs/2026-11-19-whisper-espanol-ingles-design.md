# Transcripción en español e inglés con Whisper (diseño corto)

Fecha: 2026-11-19. Aprobado en la conversación.

## Para qué

Que el proyecto de doblaje maneje varios idiomas: en la misma ventana, la persona habla en español o en
inglés y ve el texto en el idioma en que habló. Es transcripción, no traducción.

## Metas

- La ventana (`interfaz.py`) transcribe español e inglés con Whisper large-v3-turbo, el modelo ya descargado.
- El idioma se detecta solo entre español e inglés, o se fija con un selector **Automático / Español / English**
  (arranca en Automático).
- Bajo la caja se muestran el idioma y la confianza: «Idioma: inglés · Confianza: 0.93».

## Fuera de alcance

- Traducir. Esa es la etapa 3 del doblaje.
- La carpeta `comprimir final` no se toca.
- wav2vec2 no se borra: sigue en `wav2vec.py` y en el comando `python -m asr_es transcribe`. Solo la ventana cambia.

## Lo que no debe pasar

- Que Whisper invente texto con el silencio. El detector de voz propio (`vad.py`) sigue decidiendo antes:
  sin voz, el modelo no se ejecuta.
- Que en una frase en español aparezca texto en islandés u otro idioma. Por eso la detección se limita a español e inglés.

## Medición que respalda la decisión (478 frases limpias en español)

| Sistema | WER | CER | Exactas | Idioma equivocado |
|---|---|---|---|---|
| wav2vec2 (anterior) | 8.6 % | 2.3 % | 257 | — |
| Whisper, entre 99 idiomas | 6.3 % | 2.2 % | 322 | 21 |
| Whisper, solo español o inglés | 5.9 % | 2.0 % | 322 | 15 |
| Whisper, español fijo | 5.2 % | 1.7 % | 324 | — |

Números en cifras convertidos a palabras para comparar con las referencias (7 frases). Límites: el inglés no
se midió (no hay frases en inglés con referencia en disco) y no se sabe si Whisper vio estos clips de Common
Voice al entrenarse.

## Enfoques considerados

- **A. Whisper para todo, detectando el idioma (elegido).** Un solo modelo; agregar idiomas no cuesta. Cambia lo
  que hay que explicar por dentro y el significado de la confianza.
- B. Un wav2vec2 por idioma con selector. Misma arquitectura que la presentada, pero idioma manual y un modelo
  por idioma.
- C. Whisper solo para detectar y wav2vec2 por idioma. Automático, pero tres modelos y lo más complejo.

## Cómo (decidido)

- Módulo nuevo `actualizacion/asr_es/whisper.py` con su fachada `asr_es/whisper.py`, junto a `wav2vec.py`.
  Modelo `mobiuslabsgmbh/faster-whisper-large-v3-turbo` con revisión fija, en la tarjeta (float16) o en el
  procesador (int8) si no hay CUDA.
- `faster-whisper` se instala en el entorno `asr_es`. Las DLL de CUDA se toman de PyTorch (`torch/lib`).
- Flujo: leer audio → remuestrear a 16 kHz → detector de voz → (si hay voz) elegir idioma → transcribir.
- Confianza: exponencial del promedio del logaritmo de la probabilidad de los tokens elegidos; es decir, el
  promedio (geométrico) de la probabilidad de cada pedazo de palabra. Menor a 0.15 se descarta, como antes.

## Decisiones mías (revisables)

- La caja muestra el texto tal como lo escribe Whisper (mayúsculas, signos y números), no la versión en
  minúsculas sin signos de wav2vec2: se lee mejor y le sirve más a la etapa de traducción.
- Búsqueda en haz de 5 (la de la medición) y `condition_on_previous_text=False`, para que un tramo no arrastre
  errores al siguiente en audios largos.
- El selector va en una fila bajo los botones, como tres botones de opción.
