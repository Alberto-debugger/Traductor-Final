# Voz clonada: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Después de transcribir, la ventana dice el mismo texto en el mismo idioma, con la voz clonada de quien habló.

**Architecture:** Chatterbox multilingüe corre en su propio entorno (`venvs\voz_clonada`) como un proceso de
servicio que habla JSON por líneas en stdin/stdout. Un cliente en `asr_es/voz.py` lo arranca, elige la muestra
(el registro si el parecido llega a 0.75; si no, la frase) y fija `cfg_weight`. `interfaz.py` lo llama en el hilo
de trabajo después de transcribir y reproduce el resultado con sounddevice.

**Tech Stack:** Python 3.12 (entorno `asr_es`), Python 3.11 + torch 2.6.0+cu124 + chatterbox-tts 0.1.7 (entorno
`voz_clonada`), tkinter, sounddevice, unittest.

**Spec:** `docs/superpowers/specs/2026-11-22-voz-clonada-design.md`

## Global Constraints

- La carpeta del proyecto **no es un repositorio git**: no hay pasos de commit. Nada se sube a GitHub sin que Alberto lo pida.
- Si algún día se hace commit: un solo commit corto como `Alberto-debugger` (`194168875+Alberto-debugger@users.noreply.github.com`), sin `Co-Authored-By` ni menciones a Claude.
- `comprimir final/` no se toca.
- No se suben ni se commitean `grabaciones/`, `voces/`, `voz_generada/` ni `CONTEXTO_SESION.md`.
- Los archivos `.ps1` van en UTF-8 con BOM.
- El entorno principal no tiene pip: se instala con `uv pip install --python C:\Users\monte\venvs\asr_es\Scripts\python.exe ...`.
- Versiones del entorno de la voz (copiadas del `ttsenv` de la prueba): torch==2.6.0+cu124, torchaudio==2.6.0+cu124, chatterbox-tts==0.1.7, numpy==1.26.4, librosa==0.11.0, transformers==5.2.0, resemble-perth==1.0.1, setuptools<81.
- Umbral de parecido: **0.75**. `cfg_weight`: **0.0 en inglés, 0.5 en español**. `torch.manual_seed(7)` en cada pedido.
- Partición: en `.`, `?` y `!`; los pedazos de más de **250** caracteres se parten en comas; se unen con **0.25 s** de silencio. *(Al ejecutar cambió a pedazos de hasta 150 caracteres que juntan frases; ver el spec.)*
- Muestra: recorte de silencio con `librosa.effects.trim(top_db=35)`.
- Registro: silencio de corte **3 s**, máximo **45 s**, mínimo **10 s** de voz, nombre de 1 a 30 caracteres (letras, números, espacios, guiones).
- Se conserva la marca de agua Perth de Chatterbox; no se desactiva.
- Comando de pruebas, desde la raíz: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_asr tests_asr.test_voz`.

## Review Focus

1. **Chatterbox llena stderr** (barras de progreso en cada frase). Si nadie lee el pipe, el servicio se bloquea. El cliente lo vacía en un hilo (prueba en la tarea 3).
2. **El servicio muere a mitad de la sesión** (memoria llena, por ejemplo). El pedido actual da un error claro y el siguiente arranca el servicio de nuevo (prueba en la tarea 3).
3. **Texto largo sin puntuación** (Whisper con 30 s seguidos). Se parte en espacios para que ningún pedazo pase de 250 caracteres (prueba en la tarea 2).
4. **Nombres con acentos o ñ** («José Núñez») son válidos; `/`, `\`, `:`, `.` y `_` no lo son (prueba en la tarea 4).
5. **Clic en Grabar mientras suena la voz clonada.** La reproducción se detiene antes de abrir el micrófono (prueba en la tarea 5).

---

### Task 1: Entorno de la voz y medición de memoria de la tarjeta

**Files:**
- Create: `requirements_voz.txt`
- Create (desechable): `<scratchpad>\medir_memoria.py`

**Interfaces:**
- Produces: `C:\Users\monte\venvs\voz_clonada\Scripts\python.exe` con Chatterbox funcionando. Una decisión anotada al pie de este plan: `WHISPER_DISPOSITIVO = "auto"` si los dos modelos caben, o `"cpu"` si no caben (se usa en la tarea 5).

- [ ] **Step 1: Escribir `requirements_voz.txt`** con las versiones de Global Constraints, una por línea, y arriba un comentario con el comando de instalación del step 2.

- [ ] **Step 2: Crear el entorno**

Run:
```
uv venv --python 3.11 C:\Users\monte\venvs\voz_clonada
uv pip install --python C:\Users\monte\venvs\voz_clonada\Scripts\python.exe -r requirements_voz.txt --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
```
Expected: termina sin errores.

- [ ] **Step 3: Comprobar Chatterbox y la marca de agua**

Run: `C:\Users\monte\venvs\voz_clonada\Scripts\python.exe -c "import torch, perth; from chatterbox.mtl_tts import ChatterboxMultilingualTTS; print(torch.cuda.is_available(), perth.PerthImplicitWatermarker is not None)"`
Expected: `True True`

- [ ] **Step 4: Medir la memoria con los dos modelos cargados**

`medir_memoria.py`, desde el entorno de la voz:
1. Carga Chatterbox.
2. Lanza en otro proceso el Python de `asr_es`, que carga `load_whisper("cuda")`, transcribe `grabaciones/voz_20261108_170208.wav` y espera.
3. Mientras tanto, genera en inglés un texto de unas 4 frases con esa misma grabación como muestra.

En paralelo se toma el pico de `nvidia-smi --query-gpu=memory.used --format=csv -l 1`.

Expected: dos resultados posibles.
- Termina sin `CUDA out of memory` y el pico queda por debajo de 5.8 GB: se anota `WHISPER_DISPOSITIVO = "auto"`.
- Sale `CUDA out of memory`: se anota `WHISPER_DISPOSITIVO = "cpu"`.

Se anota la cifra al pie del plan.

---

### Task 2: El servicio (`actualizacion/voz_clonada/servicio.py`)

**Files:**
- Create: `actualizacion/voz_clonada/__init__.py` (vacío, con docstring)
- Create: `actualizacion/voz_clonada/servicio.py`
- Create: `actualizacion/tests_asr/test_voz.py`
- Create: `tests_asr/test_voz.py` (fachada: `from actualizacion.tests_asr.test_voz import *  # noqa: F401,F403`)

**Interfaces:**
- Produces:
  - `partir_frases(texto: str, maximo: int = 250) -> list[str]`
  - `escribir_wav(ruta, muestras: np.ndarray, sr: int) -> None`: PCM de 16 bits, con el módulo `wave`.
  - `recortar_silencio(ruta) -> tuple[np.ndarray, int]`: importa librosa dentro de la función; `librosa.load(ruta, sr=None)` y luego `trim(top_db=35)`.
  - `class Motor(tts, recortar=recortar_silencio, carpeta_tmp=None)` con:
    - `hablar(texto, idioma, muestra, salida, cfg_weight) -> float` (los segundos generados)
    - `parecidos(audio, voces: list[str]) -> list[float]`
  - `atender(peticion: dict, motor) -> dict`
  - `main()`
- Protocolo, tal como lo usa la tarea 3:
  - Al arrancar, la primera línea es `{"listo": true, "dispositivo": "cuda"|"cpu"}`.
  - Pedido: `{"id": int, "accion": "hablar", "texto", "idioma", "muestra", "salida", "cfg_weight"}`. Respuesta: `{"id", "ok": true, "salida", "segundos"}`.
  - Pedido: `{"id", "accion": "parecido", "audio", "voces": [...]}`. Respuesta: `{"id", "ok": true, "parecidos": [...]}`.
  - Si algo falla: `{"id", "ok": false, "error": str}`.
  - JSON con `ensure_ascii=True`, una línea por mensaje.

Arriba del archivo solo se importan `json`, `sys`, `os`, `re`, `tempfile`, `wave`, `pathlib` y `numpy`. torch, librosa y chatterbox se importan dentro de `main()` y de `recortar_silencio()`.

- [ ] **Step 1: Escribir las pruebas que fallan** en `actualizacion/tests_asr/test_voz.py`, clase `ServicioTests` (`from actualizacion.voz_clonada import servicio`):

```python
def test_splits_text_into_sentences(self):
    self.assertEqual(servicio.partir_frases("Hola, ¿cómo estás? Bien. ¡Vamos!"),
                     ["Hola, ¿cómo estás?", "Bien.", "¡Vamos!"])

def test_long_sentence_is_split_at_commas(self):
    texto = ", ".join([" ".join(["palabra"] * 8)] * 6) + "."      # 388 caracteres, sin punto intermedio
    pedazos = servicio.partir_frases(texto)
    self.assertGreater(len(pedazos), 1)
    self.assertTrue(all(len(p) <= 250 for p in pedazos))
    self.assertEqual(" ".join(pedazos), texto)                     # cada pedazo conserva su coma final

def test_long_text_without_punctuation_is_split_at_spaces(self):   # Review Focus 3
    texto = " ".join(["palabra"] * 80)
    pedazos = servicio.partir_frases(texto)
    self.assertTrue(all(0 < len(p) <= 250 for p in pedazos))
    self.assertEqual(" ".join(pedazos), texto)

def test_blank_text_gives_no_sentences(self):
    self.assertEqual(servicio.partir_frases("   "), [])
```

Pruebas de `Motor` y `atender`, con un `FakeTTS` en la prueba:
- `sr = 24000`.
- `generate(texto, language_id, audio_prompt_path, cfg_weight)` guarda la llamada y devuelve `np.full(2400, 0.1)`.
- `ve.embeds_from_wavs(wavs, sample_rate, as_spk=True)` devuelve un vector normalizado distinto según la longitud del wav.
- Se usa `recortar=lambda ruta: (np.full(16000, 0.2), 16000)`.

```python
def test_speaking_joins_sentences_with_a_quarter_second_of_silence(self):
    # "Uno. Dos." → 2 llamadas; el wav de salida dura 2*0.1 + 0.25 s = 0.45 s a 24 kHz
    segundos = motor.hablar("Uno. Dos.", "en", muestra, salida, 0.0)
    self.assertAlmostEqual(segundos, 0.45, places=2)
    self.assertEqual([c["cfg_weight"] for c in tts.llamadas], [0.0, 0.0])
    self.assertEqual(tts.llamadas[0]["language_id"], "en")
    # todas las llamadas usan la misma muestra recortada (un wav temporal, no la ruta original)

def test_similarity_is_cosine_between_phrase_and_each_voice(self):
    self.assertEqual(len(motor.parecidos(frase, [voz_a, voz_b])), 2)

def test_voice_embeddings_are_cached_by_path_and_date(self):
    # dos llamadas a parecidos con las mismas voces → embeds_from_wavs se llama 1 vez por voz + 1 por frase cada vez

def test_a_failed_request_answers_with_the_error_and_keeps_serving(self):
    r = servicio.atender({"id": 3, "accion": "hablar", "texto": "Hola.", "idioma": "xx",
                          "muestra": "no_existe.wav", "salida": "s.wav", "cfg_weight": 0.5}, motor_que_falla)
    self.assertEqual(r["id"], 3); self.assertFalse(r["ok"]); self.assertIn("error", r)
    self.assertEqual(servicio.atender({"id": 4, "accion": "otra"}, motor)["ok"], False)
```

- [ ] **Step 2: Correr y ver que fallan**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_voz -v`
Expected: falla con `ModuleNotFoundError: No module named 'actualizacion.voz_clonada'`.

- [ ] **Step 3: Implementar `servicio.py`**
  - `partir_frases`:
    1. Parte con `re.split(r"(?<=[.?!])\s+", texto.strip())`.
    2. Cada pedazo de más de `maximo` caracteres se vuelve a partir en `", "`; se juntan pedazos de comas mientras quepan.
    3. Lo que aún pase del máximo se parte en espacios con el mismo criterio.
  - `Motor.hablar`:
    - Recorta la muestra una vez y la escribe en un wav temporal (que se borra al terminar).
    - Por cada pedazo: `torch.manual_seed(7)` (solo si torch está importado) y luego `tts.generate(pedazo, language_id=idioma, audio_prompt_path=temporal, cfg_weight=cfg_weight)`.
    - Pasa el resultado a 1-D: si tiene `.cpu()`, con `.squeeze(0).cpu().numpy()`; si no, con `np.asarray(...).reshape(-1)`.
    - Une los pedazos con `np.zeros(round(0.25 * tts.sr))` entre ellos, escribe `salida` y devuelve `len/sr`.
  - `Motor.parecidos`:
    - `embeds_from_wavs([wav], sample_rate=sr, as_spk=True)` sobre el audio recortado.
    - Las huellas de las voces se guardan en caché con la llave `(ruta, os.path.getmtime(ruta))`.
    - El parecido es el producto punto, redondeado a 4 decimales.
  - `atender`:
    - Despacha por `accion` y envuelve todo en `try/except Exception`.
    - Una acción desconocida responde `ok: false`.
  - `main()`:
    1. `respuestas = sys.stdout`; `sys.stdout = sys.stderr`.
    2. `sys.stdin.reconfigure(encoding="utf-8")`.
    3. Carga `ChatterboxMultilingualTTS.from_pretrained(device)`, con `device = "cuda" if torch.cuda.is_available() else "cpu"`.
    4. Escribe `listo` y hace `flush`.
    5. Por cada línea de stdin: `json.loads`, luego `atender`, y escribe la respuesta con `flush`. Una línea vacía o EOF termina.

- [ ] **Step 4: Correr las pruebas**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_voz -v`
Expected: todas PASS.

- [ ] **Step 5: Probar el servicio real a mano**

Run (PowerShell, desde la raíz):
```
'{"id":1,"accion":"hablar","texto":"Hello, how are you?","idioma":"en","muestra":"grabaciones/voz_20261108_170208.wav","salida":"prueba_clonacion/servicio_en.wav","cfg_weight":0.0}' | & C:\Users\monte\venvs\voz_clonada\Scripts\python.exe actualizacion\voz_clonada\servicio.py
```
Expected: dos líneas en stdout, `{"listo": true, "dispositivo": "cuda"}` y `{"id": 1, "ok": true, ...}`. Además, `prueba_clonacion/servicio_en.wav` existe.

---

### Task 3: El cliente (`actualizacion/asr_es/voz.py`)

**Files:**
- Create: `actualizacion/asr_es/voz.py`
- Create: `asr_es/voz.py` (fachada: `from actualizacion.asr_es.voz import *  # noqa: F401,F403`)
- Modify: `actualizacion/tests_asr/test_voz.py` (clases `ReglasVozTests` y `ClienteTests`)

**Interfaces:**
- Consumes: el protocolo de la tarea 2.
- Produces:
  - `SERVICIO: Path`, que apunta a `actualizacion/voz_clonada/servicio.py`.
  - `UMBRAL = 0.75`.
  - `class ErrorVoz(RuntimeError)`.
  - `python_voz() -> Path`: toma `VOZ_PYTHON`; si no está, `C:\Users\monte\venvs\voz_clonada\Scripts\python.exe`.
  - `disponible(python=None) -> bool`.
  - `class ServicioVoz(python=None, script=SERVICIO)` con:
    - `arrancar() -> None`: si ya está vivo, no hace nada.
    - `pedir(accion: str, **campos) -> dict`: devuelve la respuesta si `ok`; si no, lanza `ErrorVoz(respuesta["error"])`.
    - `cerrar() -> None`.
  - `cfg_para(idioma: str) -> float`.
  - `elegir_muestra(frase, voces: list[Path], parecidos: list[float], umbral=UMBRAL) -> tuple[Path, str | None, str]`: el origen es `"registro"` o `"frase"`.
  - `voces_registradas(carpeta) -> list[Path]`: los `*.wav` ordenados por nombre, sin los que empiezan con `_`.
  - `decir(servicio, texto, idioma, frase, salida, carpeta_voces) -> dict`: devuelve `{"salida": str, "voz": str | None, "origen": str}`.

- [ ] **Step 1: Escribir las pruebas que fallan**

`ReglasVozTests`:
```python
def test_english_drops_the_accent_and_spanish_keeps_the_default(self):
    self.assertEqual(voz.cfg_para("en"), 0.0); self.assertEqual(voz.cfg_para("es"), 0.5)
    with self.assertRaises(ValueError): voz.cfg_para("fr")

def test_registered_voice_is_used_when_it_reaches_the_threshold(self):
    self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Ana.wav"), Path("Alberto.wav")], [0.40, 0.81]),
                     (Path("Alberto.wav"), "Alberto", "registro"))

def test_phrase_is_used_when_no_voice_reaches_the_threshold(self):
    self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Ana.wav")], [0.74]), (Path("f.wav"), None, "frase"))

def test_tie_picks_the_first_voice_by_name(self):
    self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Ana.wav"), Path("Beto.wav")], [0.8, 0.8])[1], "Ana")

def test_registered_voices_skip_unfinished_recordings(self):
    # carpeta con Beto.wav, Ana.wav, _nuevo_1.wav, notas.txt → [Ana.wav, Beto.wav]
```

Pruebas de `decir`, con un servicio falso que guarda los pedidos:
- `test_without_registrations_similarity_is_not_requested`: solo se pide `hablar`, con `muestra=frase`; el origen es `"frase"`.
- `test_with_a_matching_registration_it_speaks_with_that_voice`: pide `parecido` y luego `hablar`, con `muestra=voces/Alberto.wav` y `cfg_weight=0.0` para `"en"`; devuelve `{"voz": "Alberto", "origen": "registro", ...}`.
- `test_if_similarity_fails_the_phrase_is_used`: `parecido` lanza `ErrorVoz`, y aun así se pide `hablar` con la frase.

`ClienteTests`: escribe en una carpeta temporal un `falso_servicio.py` que imita el protocolo y lo arranca con `ServicioVoz(python=sys.executable, script=...)`. El script falso:
- escribe `listo`;
- responde `ok` a `hablar`;
- responde `ok: false` a la acción `"falla"`;
- termina con `sys.exit(3)` a la acción `"muere"`;
- antes de cada respuesta escribe 200 KB en stderr.

```python
def test_request_and_answer_through_a_real_process(self):
    self.assertTrue(servicio.pedir("hablar", texto="hola")["ok"])

def test_service_error_becomes_an_exception(self):
    with self.assertRaisesRegex(voz.ErrorVoz, "falló a propósito"): servicio.pedir("falla")

def test_a_noisy_stderr_does_not_block_the_service(self):           # Review Focus 1
    for _ in range(5): servicio.pedir("hablar", texto="hola")       # 1 MB por stderr; termina antes de 20 s

def test_a_dead_service_gives_a_clear_error_and_restarts_next_time(self):   # Review Focus 2
    with self.assertRaisesRegex(voz.ErrorVoz, "se cerró"): servicio.pedir("muere")
    self.assertTrue(servicio.pedir("hablar", texto="otra vez")["ok"])

def test_missing_python_means_not_available(self):
    self.assertFalse(voz.disponible(Path(folder) / "no_existe" / "python.exe"))
```
Cada prueba termina con `servicio.cerrar()` (en `addCleanup`).

- [ ] **Step 2: Correr y ver que fallan**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_voz -v`
Expected: las nuevas fallan con `ImportError` o `ModuleNotFoundError` al importar `asr_es.voz`.

- [ ] **Step 3: Implementar `voz.py`**
  - `ServicioVoz.arrancar()`:
    - Arranca con `subprocess.Popen([python, "-u", script], stdin=PIPE, stdout=PIPE, stderr=PIPE, text=True, encoding="utf-8", creationflags=CREATE_NO_WINDOW en Windows)`.
    - Un hilo daemon lee stderr y lo guarda en `collections.deque(maxlen=20)`.
    - Lee la primera línea; si no es `listo`, lanza `ErrorVoz`.
  - `pedir()`:
    - Usa un `threading.Lock`; arranca el servicio si no hay proceso o si `poll()` no es `None`.
    - Escribe el JSON con un `id` incremental y lee una línea.
    - Si la línea viene vacía, lanza `ErrorVoz("El servicio de voz se cerró: " + últimas líneas de stderr)` y deja el proceso en `None`, para que el siguiente pedido lo arranque de nuevo.
  - `cerrar()`: cierra stdin, espera 5 s y luego hace `kill()`.
  - `decir()`:
    1. Si hay voces registradas, pide `parecido` (si lanza `ErrorVoz`, se toma como «ninguna llega»).
    2. Elige la muestra con `elegir_muestra`.
    3. Pide `hablar` con `cfg_para(idioma)`.
    4. Todas las rutas se mandan como `str(Path(...).resolve())`.

- [ ] **Step 4: Correr todas las pruebas**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_asr tests_asr.test_voz`
Expected: OK.

---

### Task 4: Reglas del registro de voz

**Files:**
- Modify: `actualizacion/asr_es/voz.py`
- Modify: `actualizacion/tests_asr/test_voz.py` (clase `RegistroTests`)

**Interfaces:**
- Produces:
  - `PARRAFO: str`: el párrafo exacto del spec.
  - `AVISO_PERMISO = "Registra solo tu propia voz o la de alguien que te dio permiso."`
  - Constantes `REGISTRO_SILENCIO = 3.0`, `REGISTRO_MAXIMO = 45.0`, `MINIMO_VOZ = 10.0`.
  - `nombre_valido(texto: str) -> str | None`.
  - `segundos_de_voz(archivo) -> float`.
  - `guardar_registro(grabado: Path, carpeta, nombre) -> Path`: lanza `ValueError("Lee el párrafo completo: se escucharon X s de voz y hacen falta 10.")` y borra la grabación si no alcanza; si alcanza, hace `os.replace` a `carpeta/<nombre>.wav`.

- [ ] **Step 1: Escribir las pruebas que fallan**

```python
def test_names_with_accents_are_valid_and_spaces_are_tidied(self):     # Review Focus 4
    self.assertEqual(voz.nombre_valido("  José   Núñez "), "José Núñez")
    self.assertEqual(voz.nombre_valido("Ana-María 2"), "Ana-María 2")

def test_names_that_could_break_a_path_are_rejected(self):
    for malo in ["", "   ", "a/b", "a\\b", "C:", "..", "_oculto", "x" * 31]:
        self.assertIsNone(voz.nombre_valido(malo), malo)

def test_short_registration_is_rejected_and_deleted(self):
    # write_wav de 5 s de tono 200 Hz a 0.3 → ValueError con "Lee el párrafo completo"; el archivo ya no existe
def test_long_registration_is_saved_with_the_name(self):
    # 12 s de tono → carpeta/"Alberto.wav" existe y la grabación temporal ya no
```

- [ ] **Step 2: Correr y ver que fallan** (`AttributeError: ... has no attribute 'nombre_valido'`).

- [ ] **Step 3: Implementar**
  - `nombre_valido`: junta los espacios con `" ".join(texto.split())` y acepta solo si cumple `^(?:[^\W_]|[- ])+$`, mide de 1 a 30 caracteres y no es solo guiones.
  - `segundos_de_voz`:
    1. Lee con `read_audio`.
    2. Remuestrea con `resample(..., 16000)`.
    3. Detecta la voz con `detect_speech(...)[0]`.
    4. Devuelve la suma de `seg.seconds(16000)`.

- [ ] **Step 4: Correr todas las pruebas.** Expected: OK.

---

### Task 5: La ventana (`interfaz.py`)

**Files:**
- Modify: `interfaz.py`
- Modify: `actualizacion/tests_asr/test_voz.py` (clase `VentanaVozTests`)

**Interfaces:**
- Consumes: de la tarea 3, `ServicioVoz`, `disponible`, `decir`, `ErrorVoz`; de la tarea 4, `PARRAFO`, `AVISO_PERMISO`, `nombre_valido`, `guardar_registro` y las constantes del registro. También `WHISPER_DISPOSITIVO` (decidido en la tarea 1).
- Produces:
  - `VOCES = CARPETA / "voces"`, `VOZ_GENERADA = CARPETA / "voz_generada"`, `WHISPER_DISPOSITIVO`.
  - `etiqueta_voz(info: dict | None) -> str`: devuelve `"Voz: Alberto (registro)"`, `"Voz: la frase grabada"` o `""`.
  - `estado_casilla(hay_voz: bool) -> tuple[str, str]`: devuelve `("Repetir con voz clonada", "normal")` o `("Repetir con voz clonada (no instalada)", "disabled")`.
  - Métodos de `Ventana`:
    - `repetir_con_voz(resultado, frase)`: corre en el hilo de trabajo.
    - `detener_audio()`, `reproducir(ruta)`, `escuchar_otra_vez()`.
    - `registrar()` y `grabar_registro(nombre)`.
    - `cargar_voz()`.
  - `grabar_y_transcribir(idioma="auto", repetir=False)` y `transcribir_archivo(archivo, idioma="auto", repetir=False)`.
  - Mensajes nuevos en `avisos`:
    - `("generando", "Generando tu voz...")`
    - `("voz", info)`
    - `("voz_error", "No se pudo generar la voz: <error>")`
    - `("registrado", "Voz de <nombre> registrada.")`

- [ ] **Step 1: Escribir las pruebas que fallan** (`VentanaVozTests`, con el mismo estilo `SimpleNamespace` o `mock` que `InterfaceTextTests`)

```python
def test_voice_label_says_which_voice_was_used(self):
    self.assertEqual(interfaz.etiqueta_voz({"voz": "Alberto", "origen": "registro"}), "Voz: Alberto (registro)")
    self.assertEqual(interfaz.etiqueta_voz({"voz": None, "origen": "frase"}), "Voz: la frase grabada")
    self.assertEqual(interfaz.etiqueta_voz(None), "")

def test_checkbox_is_disabled_when_the_voice_is_not_installed(self):
    self.assertEqual(interfaz.estado_casilla(False), ("Repetir con voz clonada (no instalada)", "disabled"))

def test_with_the_checkbox_the_text_comes_first_then_the_voice(self):
    # ventana = SimpleNamespace(avisos=Queue(), servicio=object()); se parchean asr_es.whisper.transcribe_whisper
    # (devuelve {"texto": "hello", "idioma": "en", ...}) y asr_es.voz.decir (devuelve info)
    # transcribir_archivo(ventana, wav, "en", repetir=True) → avisos: ("resultado", r), ("generando", ...), ("voz", info)
    # decir recibe texto="hello", idioma="en", frase=wav y salida dentro de VOZ_GENERADA

def test_without_the_checkbox_no_voice_is_generated(self):
    # repetir=False → decir no se llama; avisos solo tiene ("resultado", r)

def test_no_text_means_no_voice(self):
    # resultado {"texto": "", "estado": "sin habla"} con repetir=True → decir no se llama

def test_a_voice_failure_keeps_the_text(self):
    # decir lanza ErrorVoz("sin memoria") → avisos: ("resultado", r), ("generando", ...),
    # ("voz_error", "No se pudo generar la voz: sin memoria")

def test_recording_stops_the_playback_first(self):                     # Review Focus 5
    ventana = mock.MagicMock(); ventana.boton.__getitem__.return_value = "●  Grabar"
    orden = []
    ventana.detener_audio.side_effect = lambda: orden.append("detener")
    ventana.trabajar.side_effect = lambda tarea: orden.append("grabar")
    interfaz.Ventana.clic(ventana)
    self.assertEqual(orden, ["detener", "grabar"])
```
Las pruebas existentes de `InterfaceTextTests` no se cambian y deben seguir pasando: la cola debe quedar igual cuando `repetir=False`.

- [ ] **Step 2: Correr y ver que fallan.**

- [ ] **Step 3: Implementar en `interfaz.py`**
  - **Interfaz:**
    - Botón «Registrar mi voz» junto a «Abrir audio», con el mismo estilo claro.
    - `tk.Checkbutton` con `self.repetir = tk.BooleanVar(value=hay_voz)`, debajo de la fila de idioma.
    - Botón «▶ Escuchar otra vez» a la izquierda de la etiqueta `seguridad`, en la misma fila inferior, desactivado al inicio.
    - Geometría base de 720×560.
  - **Arranque:**
    - `self.hay_voz = voz.disponible()`.
    - Si hay voz, `self.servicio = ServicioVoz()` y `self.trabajar(self.cargar_voz)` (que llama a `servicio.arrancar()`).
    - Whisper usa `WHISPER_DISPOSITIVO` en `load_whisper` y en `transcribe_whisper(device_name=...)`.
  - **`clic` y `elegir_audio`:**
    - Leen `self.repetir.get()` en el hilo principal (solo si `self.hay_voz`) y lo pasan como `repetir`.
    - `clic` llama a `self.detener_audio()` antes de `self.trabajar(...)`.
  - **`repetir_con_voz(resultado, frase)`:** si hay texto, pone `("generando", ...)` en la cola, llama a `decir(self.servicio, texto, idioma, frase, VOZ_GENERADA / f"voz_{fecha:%Y%m%d_%H%M%S}.wav", VOCES)` y pone `("voz", info)`. Si hay `Exception`, pone `("voz_error", ...)`.
  - **`revisar_avisos`:**
    - `"generando"` funciona como `"transcribiendo"`: llama a `ocupado`.
    - `"voz"`: guarda `self.ultimo = info["salida"]`, agrega `" · " + etiqueta_voz(info)` a `seguridad`, activa «Escuchar otra vez», llama a `self.reproducir(...)` y luego al reinicio normal de los botones.
    - `"voz_error"` y `"registrado"` también hacen el reinicio normal de los botones.
    - `limpiar()` desactiva «Escuchar otra vez».
  - **Reproducción:**
    - `reproducir(ruta)`: `read_audio`, y luego `sounddevice.play(muestras, rate)`, sin `wait`.
    - `detener_audio()`: `sounddevice.stop()` dentro de `try/except Exception`.
  - **`registrar()`:**
    1. `simpledialog.askstring("Registrar mi voz", "¿Cómo te llamas?")` y luego `nombre_valido`. Si no es válido, se muestra `messagebox.showwarning` con la regla.
    2. Si `VOCES/<nombre>.wav` existe, se pide confirmación con `messagebox.askyesno`.
    3. En la caja se muestra `AVISO_PERMISO + "\n\nLee en voz alta:\n\n" + PARRAFO`.
    4. Se usa el modo «■ Detener» igual que en `clic`, con el estado «Grabando tu voz... lee el párrafo. Se detiene tras 3 s de silencio.».
    5. Se llama a `self.trabajar(lambda: self.grabar_registro(nombre))`.
  - **`grabar_registro(nombre)`:**
    1. Graba con `record_until_silence(VOCES / f"_nuevo_{fecha}.wav", REGISTRO_SILENCIO, max_seconds=REGISTRO_MAXIMO, stop=self.detener.is_set)`; antes crea `VOCES` con `mkdir(exist_ok=True)`.
    2. Llama a `guardar_registro(...)` y pone `("registrado", ...)` en la cola.
  - **`cerrar()`:** llama a `detener_audio()` y, si hay servicio, a `servicio.cerrar()`.

- [ ] **Step 4: Correr todas las pruebas**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_asr tests_asr.test_voz`
Expected: OK, con las 41 pruebas anteriores más las nuevas.

---

### Task 6: `.gitignore` y verificación con los modelos reales

**Files:**
- Modify: `.gitignore`: agregar `voces/`, `voz_generada/` y `prueba_clonacion/` en la sección de datos.
- Create (desechable): `<scratchpad>\verificar_voz.py` y `<scratchpad>\probar_ventana_voz.py`

- [ ] **Step 1: Editar `.gitignore`.**

- [ ] **Step 2: Calidad con el cliente real**

`verificar_voz.py` (entorno `asr_es`):
1. Usa `ServicioVoz()` y `decir` con `grabaciones/voz_20261108_170208.wav` como frase y sin registros, con dos textos: uno en inglés («Hello, how are you? Tomorrow I am going to the movies with my friends, and after that we will have dinner downtown.») y otro en español.
2. Transcribe cada salida con `transcribe_whisper`.
3. Mide el parecido contra `grabaciones/voz_20261015_151612.wav` con `pedir("parecido", ...)`.

Expected:
- Whisper devuelve el texto completo en el idioma correcto.
- El parecido es de 0.78 o más.
- El origen es `"frase"`.

- [ ] **Step 3: Registro y elección del hablante**

Se copia `grabaciones/voz_20261015_151612.wav` a una carpeta temporal de voces como `Alberto.wav` y se repite `decir` con `voz_20261108_170208.wav`.
Expected: `{"voz": "Alberto", "origen": "registro"}`.

- [ ] **Step 4: Ventana real**

`probar_ventana_voz.py`, con el mismo esquema que `probar_abrir.py` del scratchpad:
1. Abre `interfaz.Ventana` con la casilla marcada.
2. Sustituye `filedialog` para abrir `grabaciones/voz_20261108_170208.wav`.
3. Espera el aviso `"voz"`.
4. Toma una captura y comprueba que existe un wav nuevo en `voz_generada/`.
5. Registra el pico de `nvidia-smi`.

Expected: la etiqueta dice «... · Voz: la frase grabada», el audio suena y no hay errores en el estado.

- [ ] **Step 5: Suite completa**

Run: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_asr tests_asr.test_voz`
Expected: OK.

- [ ] **Step 6: Reportar a Alberto**
  - Las cifras: parecido, tiempos y memoria.
  - El comando para probarlo: `C:\Users\monte\venvs\asr_es\Scripts\python.exe interfaz.py`.
  - Lo que no se verificó: el micrófono real y el umbral con la voz de otra persona.
  - Preguntarle si se borran `prueba_clonacion/` y el `ttsenv` del scratchpad.

---

## Resultado de la tarea 1

Medido el 2026-11-22 en la RTX 3060 (6144 MiB):

- Solo Chatterbox ocupa 3211 MB. Con Whisper cargado en la tarjeta, sube a 5470 MB; al generar, el pico es de 5978 MB. No hubo error de memoria.
- Con los dos modelos en la tarjeta, Chatterbox tardó 112 s en un texto que solo tarda 37 s. Es unas 3 veces más lento.
- Whisper en la tarjeta transcribe una frase de 15.6 s en 0.7 s; en el procesador (int8), en 13.7 s.
- El texto largo de un solo bloque dio 27 s de audio con divagaciones (4 avisos «forcing EOS»). Partido en frases, dio 17 s en 22 s, lo que confirma la partición.

Decisión: el pico pasó de 5.8 GB, así que `WHISPER_DISPOSITIVO = "cpu"` cuando la voz clonada está instalada, y `"auto"` si no lo está.
