# Transcripción en español e inglés con Whisper: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** La ventana transcribe español o inglés con Whisper, detectando el idioma entre esos dos o fijándolo con un selector.

**Architecture:** Un módulo nuevo `whisper.py` junto a `wav2vec.py`, con la misma forma de resultado (diccionario con
`texto`, `confianza`, `estado`) más `idioma`. Reutiliza `read_audio`, `resample` y `detect_speech`. `interfaz.py` cambia de
motor y agrega el selector; wav2vec2 queda intacto para la terminal.

**Tech Stack:** Python 3.12, faster-whisper 1.2.1 (CTranslate2), tkinter, unittest.

**Spec:** `docs/superpowers/specs/2026-11-19-whisper-espanol-ingles-design.md`

## Global Constraints

- Modelo `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, revisión `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, solo desde caché local.
- Idiomas: `{"es": "español", "en": "inglés"}`. Selector: «Automático», «Español», «English»; arranca en Automático.
- Texto bajo la caja: `Idioma: inglés · Confianza: 0.93`.
- `beam_size=5`, `condition_on_previous_text=False`, `task="transcribe"`.
- Confianza menor a `0.15` → texto descartado, estado `"voz rechazada por baja confianza"`.
- Sin voz (según `vad.py`) → no se carga ni se ejecuta el modelo; estado `"sin habla"`.
- No tocar `comprimir final/` ni borrar `wav2vec.py`. La carpeta no es repositorio git: no hay commits.
- Instalar con `uv pip install --python C:\Users\monte\venvs\asr_es\Scripts\python.exe "faster-whisper==1.2.1"`.

## Review Focus

- Audio en inglés hablado con la ventana en «Español»: debe transcribir en español (lo que se pidió), no fallar.
- Equipo sin CUDA: el modelo debe cargar en CPU (`int8`) y no romper la ventana.
- Cambiar el selector mientras transcribe: el audio en curso usa el idioma elegido al iniciar.
- Whisper devuelve cero segmentos con voz detectada: resultado vacío, sin división entre cero en la confianza.
- Audio de más de 30 s: se transcribe completo (Whisper lo recorre por ventanas).

---

### Task 1: Instalar faster-whisper y comprobar que usa la tarjeta

**Files:**
- Modify: `requirements_asr.txt` (agregar `faster-whisper>=1.2,<2`)

- [ ] **Step 1:** Instalar con el comando de Global Constraints.
- [ ] **Step 2:** Con las DLL de `torch/lib` agregadas vía `os.add_dll_directory`, cargar el modelo en `cuda`/`float16` y transcribir 1 s de ceros. Expected: sin error de DLL.

### Task 2: Módulo `whisper.py`

**Files:**
- Create: `actualizacion/asr_es/whisper.py`, `asr_es/whisper.py` (fachada: `from actualizacion.asr_es.whisper import *`)
- Test: `actualizacion/tests_asr/test_asr.py` (clase `WhisperTests`)

**Interfaces:**
- Produces: `IDIOMAS: dict[str, str]`; `elegir_idioma(probabilidades: dict[str, float], idioma: str = "auto") -> tuple[str, float | None]`;
  `load_whisper(device_name: str = "auto") -> WhisperModel` (con `lru_cache`);
  `transcribe_whisper(audio_path, idioma="auto", device_name="auto", min_confidence=0.15, vad_config=None) -> dict`
  con claves `texto`, `idioma`, `prob_idioma`, `confianza`, `estado`, `motor`.

- [ ] **Step 1: Pruebas que fallan** (modelo falso con `detect_language` y `transcribe`; segmentos con `text`, `avg_logprob`, `tokens`):
  - `test_language_is_chosen_only_between_spanish_and_english`: `elegir_idioma({"is": 0.6, "es": 0.3, "en": 0.1})` → `("es", 0.75)`.
  - `test_fixed_language_skips_detection`: `idioma="en"` → `transcribe` recibe `language="en"` y `detect_language` no se llama.
  - `test_detected_english_is_transcribed_with_its_confidence`: probabilidades `{"en": 0.9, "es": 0.1}`, un segmento `" Hello, how are you?"` con `avg_logprob=-0.1` y 5 tokens → `texto == "Hello, how are you?"`, `idioma == "en"`, `confianza == round(exp(-0.1), 4)`.
  - `test_silence_does_not_load_whisper`: audio de ceros → `estado == "sin habla"` sin llamar a `load_whisper`.
  - `test_low_confidence_is_rejected`: `avg_logprob=-3` → `texto == ""`, `estado == "voz rechazada por baja confianza"`.
  - `test_no_segments_gives_empty_text`: cero segmentos → `texto == ""`, `confianza == 0.0`.
- [ ] **Step 2:** Correr `python -m unittest -k Whisper tests_asr.test_asr`. Expected: FAIL (módulo no existe).
- [ ] **Step 3:** Implementar. Confianza = `exp(Σ avg_logprob·n_tokens / Σ n_tokens)` sobre los segmentos.
  `load_whisper`: `cuda`/`float16` si `ctranslate2.get_cuda_device_count()`; si no, `cpu`/`int8`.
- [ ] **Step 4:** Correr la suite completa. Expected: OK.

### Task 3: Selector de idioma y motor Whisper en la ventana

**Files:**
- Modify: `interfaz.py`
- Test: `actualizacion/tests_asr/test_asr.py` (clase `InterfaceTextTests`)

**Interfaces:**
- Consumes: `transcribe_whisper`, `load_whisper`, `IDIOMAS` de Task 2.
- Produces: `confianza(resultado) -> str` (con prefijo `Idioma: …` si hay `idioma`); `Ventana.transcribir_archivo(self, archivo, idioma="auto")`;
  `Ventana.grabar_y_transcribir(self, idioma="auto")`; `OPCIONES = {"Automático": "auto", "Español": "es", "English": "en"}`.

- [ ] **Step 1: Pruebas que fallan:**
  - `test_shows_language_and_confidence`: `confianza({"texto": "hello", "idioma": "en", "confianza": 0.93})` → `"Idioma: inglés · Confianza: 0.93"`.
  - `test_an_opened_audio_is_transcribed_and_shown`: ahora parchea `asr_es.whisper.transcribe_whisper` y comprueba que recibe `idioma="en"` cuando se llama `transcribir_archivo(ventana, ruta, "en")`.
- [ ] **Step 2:** Correr. Expected: FAIL.
- [ ] **Step 3:** Implementar: fila «Idioma:» con tres `Radiobutton(indicatoron=0)` bajo los botones; el idioma se lee en el hilo principal
  al dar clic y se pasa al trabajo; `cargar_modelo` usa `load_whisper`; el selector se deshabilita mientras graba o transcribe.
- [ ] **Step 4:** Suite completa. Expected: OK.

### Task 4: Prueba real

- [ ] Ventana con el modelo real, abriendo `prueba/1_el_rio_atraviesa_la_ciudad.wav` en Automático y en Español, y un audio en inglés
  generado o grabado. Expected: texto correcto, idioma y confianza bajo la caja; captura revisada.
