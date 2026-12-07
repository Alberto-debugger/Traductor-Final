# Traducción español ↔ inglés con voz clonada: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que la ventana traduzca lo hablado entre español e inglés y lo diga con la voz clonada en el idioma que se elija: el mismo, español, inglés o los dos.

**Architecture:** un módulo nuevo `traductor.py` (Opus-MT en el procesador) va entre Whisper y la voz. El servicio de voz gana una protección que repite los pedazos enredados. En `interfaz.py`, la función `responder_frase` junta traducción y voz sin tocar Tk, y `ColaAudio` evita que los dos audios se encimen.

**Tech Stack:** Python 3.12, Transformers (MarianMT), sentencepiece, Chatterbox (servicio existente), tkinter, sounddevice, unittest.

**Spec:** `docs/superpowers/specs/2026-11-23-traduccion-design.md`

## Global Constraints

- La carpeta no es un repositorio git: no hay commits, ramas ni worktrees. `comprimir final` no se toca.
- Python: `C:\Users\monte\venvs\asr_es\Scripts\python.exe` (no tiene pip; se instala con `uv pip install --python`).
- El código canónico vive en `actualizacion/`; cada módulo nuevo lleva su fachada en `asr_es/` o `tests_asr/`.
- Textos de la ventana y comentarios en español, líneas de hasta 120 caracteres, como el código actual.
- `cfg_weight`: 0.0 en inglés y 0.5 en español (`voz.CFG` no cambia).
- Pruebas sin cargar modelos. Suite: `C:\Users\monte\venvs\asr_es\Scripts\python.exe -m unittest tests_asr.test_asr tests_asr.test_voz tests_asr.test_traductor`, desde la raíz. Antes de empezar, 81 OK con los dos primeros módulos.
- De las 81 pruebas, solo cambia `test_speak_request_answers_with_output_and_seconds`, porque el diseño agrega `repetidos` a la respuesta.

## Review Focus

- Whisper a veces escribe sin puntos ni mayúsculas: el texto debe traducirse entero, como una sola oración. (Tarea 1)
- La caché del modelo puede estar a medias: si falta `pytorch_model.bin`, hay que descargar y no fallar al cargar. (Tarea 1)
- La repetición de un pedazo puede fallar por memoria: debe quedar el primer audio, no un error. (Tarea 2)
- Los dos idiomas se generan casi al mismo tiempo: un archivo no debe pisar al otro. (Tarea 3)
- Alguien graba mientras el segundo audio espera: no debe sonar encima de la grabación. (Tarea 4)

---

### Task 1: Traductor

**Files:**
- Create: `actualizacion/asr_es/traductor.py`, `asr_es/traductor.py`, `actualizacion/tests_asr/test_traductor.py`, `tests_asr/test_traductor.py`
- Modify: `requirements_asr.txt`

**Interfaces:**
- Produces: `MODELOS: dict[tuple[str, str], tuple[str, str]]`; `class ErrorTraduccion(RuntimeError)`; `disponible() -> bool`; `oraciones(texto: str) -> list[str]`; `destinos(idioma: str, modo: str) -> list[str]`; `carpeta_modelo(de, a) -> Path`; `cargar(de, a) -> Callable[[list[str]], list[str]]` (con `lru_cache`); `traducir(texto: str, de: str, a: str) -> str`.

- [ ] **Step 1: Pruebas que fallan** en `actualizacion/tests_asr/test_traductor.py`

Las fachadas siguen el patrón de `asr_es/voz.py` y `tests_asr/test_voz.py`. Las pruebas importan `from actualizacion.asr_es import traductor` y sustituyen ahí `cargar`.

```python
class ReglasTests(unittest.TestCase):
    def test_targets_follow_the_selector(self):
        self.assertEqual(traductor.destinos("en", "mismo"), ["en"])
        self.assertEqual(traductor.destinos("en", "es"), ["es"])
        self.assertEqual(traductor.destinos("es", "es"), ["es"])
        self.assertEqual(traductor.destinos("en", "ambos"), ["en", "es"])
        self.assertEqual(traductor.destinos("es", "ambos"), ["es", "en"])
        with self.assertRaises(ValueError):
            traductor.destinos("es", "fr")

    def test_text_is_cut_into_sentences(self):
        self.assertEqual(traductor.oraciones("Hola.  ¿Qué tal? ¡Vamos! Son 3.5 km"),
                         ["Hola.", "¿Qué tal?", "¡Vamos!", "Son 3.5 km"])

    def test_text_without_punctuation_is_one_sentence(self):
        self.assertEqual(traductor.oraciones("hola buenos días"), ["hola buenos días"])
        self.assertEqual(traductor.oraciones("  "), [])

    def test_models_are_pinned(self):
        self.assertEqual(traductor.MODELOS, {
            ("es", "en"): ("Helsinki-NLP/opus-mt-es-en", "c96e2c5399ebfae4fc43d9669556b9afa74bb69d"),
            ("en", "es"): ("Helsinki-NLP/opus-mt-en-es", "5bc4493d463cf000c1f0b50f8d56886a392ed4ab")})

    def test_availability_depends_on_sentencepiece(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(traductor.disponible())


class TraducirTests(unittest.TestCase):
    def test_sentences_are_translated_in_order_and_joined(self):
        falso = mock.Mock(side_effect=lambda frases: [f"<{f}>" for f in frases])
        with mock.patch.object(traductor, "cargar", return_value=falso) as cargar:
            self.assertEqual(traductor.traducir("Hola. Adiós.", "es", "en"), "<Hola.> <Adiós.>")
        cargar.assert_called_once_with("es", "en")

    def test_same_language_loads_nothing(self):
        with mock.patch.object(traductor, "cargar") as cargar:
            self.assertEqual(traductor.traducir("Hola.", "es", "es"), "Hola.")
        cargar.assert_not_called()

    def test_unsupported_language_is_an_error(self):
        with self.assertRaises(ValueError):
            traductor.traducir("Bonjour", "fr", "es")

    def test_empty_translation_is_an_error(self):
        with mock.patch.object(traductor, "cargar", return_value=lambda frases: [" "]):
            with self.assertRaises(traductor.ErrorTraduccion):
                traductor.traducir("Hola.", "es", "en")


class CarpetaTests(unittest.TestCase):
    # snapshot_download(local_files_only=True) devuelve la carpeta aunque le falten archivos.
    def test_a_complete_cache_does_not_use_the_network(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "pytorch_model.bin").write_bytes(b"x")
            with mock.patch("huggingface_hub.snapshot_download", return_value=folder) as bajar:
                self.assertEqual(traductor.carpeta_modelo("es", "en"), Path(folder))
            self.assertEqual([c.kwargs.get("local_files_only") for c in bajar.call_args_list], [True])

    def test_an_incomplete_cache_is_downloaded(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch("huggingface_hub.snapshot_download", return_value=folder) as bajar:
                traductor.carpeta_modelo("es", "en")
        self.assertEqual(bajar.call_count, 2)
        self.assertNotIn("model.safetensors", bajar.call_args.kwargs["allow_patterns"])
        self.assertIn("pytorch_model.bin", bajar.call_args.kwargs["allow_patterns"])
```

- [ ] **Step 2: Ver que fallan**

Run: `... -m unittest tests_asr.test_traductor`
Expected: error, no existe `traductor`.

- [ ] **Step 3: Implementar** `actualizacion/asr_es/traductor.py` y las dos fachadas

- `ARCHIVOS` (los `allow_patterns`): `config.json`, `generation_config.json`, `tokenizer_config.json`, `source.spm`, `target.spm`, `vocab.json`, `pytorch_model.bin`.
- `oraciones` corta con `(?<=[.?!])\s+` después de unir los espacios.
- `carpeta_modelo` importa `huggingface_hub` adentro. Si la búsqueda local lanza `LocalEntryNotFoundError` o falta `pytorch_model.bin`, descarga.
- `cargar` usa `MarianMTModel` y `MarianTokenizer` desde la carpeta local, en `cpu` y `eval()`. El llamable genera con `torch.no_grad()`, `num_beams=4`, `padding=True` y sin `max_new_tokens`.
- `disponible` usa `importlib.util.find_spec` para `sentencepiece` y `transformers`.

- [ ] **Step 4: Ver que pasan**

Run: `... -m unittest tests_asr.test_traductor`
Expected: 11 OK.

- [ ] **Step 5: Instalar y probar con los modelos reales**

Agregar `sentencepiece>=0.2,<1` a `requirements_asr.txt`.

Run: `uv pip install --python C:\Users\monte\venvs\asr_es\Scripts\python.exe "sentencepiece>=0.2,<1"`
Expected: instala solo `sentencepiece`; no cambia torch, numpy ni transformers.

Run, con `HF_HUB_OFFLINE=1`: un script del scratchpad que traduce «El río atraviesa la ciudad de norte a sur.» y «Hello, how are you? My name is Alberto and I study artificial intelligence.».
Expected: «The river crosses the city from north to south.» y «Hola, ¿cómo estás? Mi nombre es Alberto y estudio inteligencia artificial.» (puede variar en detalles, porque ahora va oración por oración), sin internet.

---

### Task 2: Protección contra audios enredados

**Files:**
- Modify: `actualizacion/voz_clonada/servicio.py` (`_semilla`, `Motor.hablar`, `atender`, encabezado del protocolo)
- Test: `actualizacion/tests_asr/test_voz.py` (`FakeTTS`, `ServicioTests`)

**Interfaces:**
- Produces: `MINIMO_LENTO = 40`, `VELOCIDAD_MINIMA = 7.0`, `CFG_REPETIR = 0.5`, `SEMILLA_REPETIR = 8`; `Motor.repetidos: int` (del último `hablar`); la respuesta de `hablar` agrega `"repetidos"`. `Motor.hablar` sigue devolviendo los segundos.

- [ ] **Step 1: Pruebas que fallan**

`FakeTTS` acepta `duraciones=()`: cada llamada a `generate` toma la siguiente duración en segundos (si se acaban, 0.1 s) y, si es una excepción, la lanza. Las pruebas usan `frase = "a" * 69 + "."` (70 caracteres: el límite son 10 s).

```python
    def hablar_con(self, duraciones, texto, cfg=0.0):
        tts = FakeTTS(duraciones=duraciones)
        motor = servicio.Motor(tts, recortar=recortar_falso, carpeta_tmp=self.carpeta)
        return motor.hablar(texto, "en", str(self.muestra), str(self.carpeta / "s.wav"), cfg), motor, tts

    def test_a_slow_chunk_is_generated_again_and_the_shorter_one_stays(self):
        segundos, motor, tts = self.hablar_con([12.0, 5.0], "a" * 69 + ".")
        self.assertAlmostEqual(segundos, 5.0, places=1)
        self.assertEqual(motor.repetidos, 1)
        self.assertEqual([c["cfg_weight"] for c in tts.llamadas], [0.0, 0.5])

    def test_the_first_audio_stays_if_the_second_is_longer(self):
        segundos, motor, tts = self.hablar_con([12.0, 15.0], "a" * 69 + ".")
        self.assertAlmostEqual(segundos, 12.0, places=1)
        self.assertEqual(len(tts.llamadas), 2)  # Una sola repetición.

    def test_a_normal_chunk_is_not_repeated(self):
        _, motor, tts = self.hablar_con([9.9], "a" * 69 + ".")
        self.assertEqual((motor.repetidos, len(tts.llamadas)), (0, 1))

    def test_a_short_chunk_is_not_repeated(self):
        _, motor, _ = self.hablar_con([2.0], "Hola.")
        self.assertEqual(motor.repetidos, 0)

    def test_if_the_repetition_fails_the_first_audio_stays(self):
        segundos, motor, _ = self.hablar_con([12.0, RuntimeError("memoria llena")], "a" * 69 + ".")
        self.assertAlmostEqual(segundos, 12.0, places=1)

    def test_repeated_count_starts_over_in_each_request(self):
        _, motor, tts = self.hablar_con([12.0, 5.0], "a" * 69 + ".")
        motor.hablar("Hola.", "en", str(self.muestra), str(self.carpeta / "s.wav"), 0.0)
        self.assertEqual(motor.repetidos, 0)

    def test_the_second_attempt_uses_another_seed(self):
        with mock.patch.object(servicio, "_semilla") as semilla:
            self.hablar_con([12.0, 5.0], "a" * 69 + ".")
        self.assertEqual([c.args for c in semilla.call_args_list], [(7,), (8,)])
```

En `test_speak_request_answers_with_output_and_seconds`, la respuesta esperada agrega `"repetidos": 0`.

- [ ] **Step 2: Ver que fallan**

Run: `... -m unittest tests_asr.test_voz`
Expected: fallan las 7 nuevas y la modificada; las demás pasan.

- [ ] **Step 3: Implementar**

`_semilla(valor)` recibe la semilla. `Motor._generar(pedazo, idioma, muestra, cfg_weight, semilla) -> np.ndarray` fija la semilla y genera. Después de generar, `hablar` compara `len(pedazo) / segundos < VELOCIDAD_MINIMA` cuando `len(pedazo) >= MINIMO_LENTO`. Si la repetición lanza una excepción, conserva el primer audio. Un comentario junto a las constantes lleva las cifras: el enredado a 5.6, los buenos de 7.7 en adelante, un solo caso.

- [ ] **Step 4: Ver que pasan**

Run: `... -m unittest tests_asr.test_voz`
Expected: OK.

---

### Task 3: Traducir y decir (sin Tk)

**Files:**
- Modify: `interfaz.py` (importaciones, constantes, funciones de módulo, `grabar_y_transcribir`, `transcribir_archivo`; se elimina `Ventana.repetir_con_voz`)
- Test: `actualizacion/tests_asr/test_voz.py` (`VentanaVozTests`: se quita la línea `ventana.repetir_con_voz = ...`; clase nueva `ResponderTests`)

**Interfaces:**
- Consumes: `traductor.destinos`, `traductor.traducir`, `voz.decir`.
- Produces: `RESPUESTAS = {"Mismo": "mismo", "Español": "es", "English": "en", "Los dos": "ambos"}`; `DUDOSO = 0.80`; `componer(textos: dict[str, str]) -> str`; `idioma_dudoso(resultado) -> str`; `responder_frase(avisos, servicio, resultado, frase, modo="mismo") -> None` (`servicio=None`: sin voz); `Ventana.grabar_y_transcribir(idioma="auto", repetir=False, modo="mismo")`; `Ventana.transcribir_archivo(archivo, idioma="auto", repetir=False, modo="mismo")`.
- Avisos nuevos: `("traduciendo", "Traduciendo...")`, `("traduccion", texto_compuesto)`, `("traduccion_error", "No se pudo traducir: ...")`. El dato de `"voz"` gana la llave `idioma`.

- [ ] **Step 1: Pruebas que fallan**

```python
class ResponderTests(unittest.TestCase):
    RESULTADO = {"texto": "Hello.", "idioma": "en", "confianza": 0.9}

    def responder(self, modo, con_voz=True, traducir=None, decir=None):
        import interfaz
        avisos = queue.Queue()
        traducir = traducir or mock.Mock(return_value="Hola.")
        decir = decir or mock.Mock(side_effect=lambda s, t, i, f, salida, v: {
            "salida": str(salida), "voz": None, "origen": "frase"})
        with mock.patch("asr_es.traductor.traducir", traducir), mock.patch("asr_es.voz.decir", decir):
            interfaz.responder_frase(avisos, object() if con_voz else None, dict(self.RESULTADO), "f.wav", modo)
        vistos = []
        while not avisos.empty():
            vistos.append(avisos.get_nowait())
        return vistos, traducir, decir

    def test_same_language_does_not_translate(self):
        vistos, traducir, decir = self.responder("mismo")
        traducir.assert_not_called()
        self.assertEqual([t for t, _ in vistos], ["generando", "voz"])
        self.assertEqual(vistos[-1][1]["idioma"], "en")

    def test_other_language_shows_both_texts_and_speaks_only_the_translation(self):
        vistos, traducir, decir = self.responder("es")
        traducir.assert_called_once_with("Hello.", "en", "es")
        self.assertEqual(vistos[:2], [("traduciendo", "Traduciendo..."),
                                      ("traduccion", "Inglés: Hello.\nEspañol: Hola.")])
        self.assertEqual([c.args[1:3] for c in decir.call_args_list], [("Hola.", "es")])

    def test_both_speaks_the_original_first(self):
        vistos, _, decir = self.responder("ambos")
        self.assertEqual([c.args[1:3] for c in decir.call_args_list], [("Hello.", "en"), ("Hola.", "es")])
        self.assertEqual([d["idioma"] for t, d in vistos if t == "voz"], ["en", "es"])

    def test_both_outputs_have_different_files(self):
        vistos, _, _ = self.responder("ambos")
        salidas = [Path(d["salida"]).name for t, d in vistos if t == "voz"]
        self.assertTrue(salidas[0].endswith("_en.wav") and salidas[1].endswith("_es.wav"))

    def test_without_voice_the_translation_is_still_shown(self):
        vistos, _, decir = self.responder("es", con_voz=False)
        decir.assert_not_called()
        self.assertEqual([t for t, _ in vistos], ["traduciendo", "traduccion"])

    def test_failed_translation_with_both_still_speaks_the_original(self):
        vistos, _, decir = self.responder("ambos", traducir=mock.Mock(side_effect=RuntimeError("sin modelo")))
        self.assertIn(("traduccion_error", "No se pudo traducir: sin modelo"), vistos)
        self.assertEqual([c.args[1:3] for c in decir.call_args_list], [("Hello.", "en")])

    def test_failed_translation_with_one_language_speaks_nothing(self):
        vistos, _, decir = self.responder("es", traducir=mock.Mock(side_effect=RuntimeError("sin modelo")))
        decir.assert_not_called()

    def test_if_one_voice_fails_the_other_is_tried(self):
        decir = mock.Mock(side_effect=[voz.ErrorVoz("memoria"), {"salida": "v.wav", "voz": None, "origen": "frase"}])
        vistos, _, _ = self.responder("ambos", decir=decir)
        self.assertEqual([t for t, _ in vistos if t.startswith("voz")], ["voz_error", "voz"])

    def test_text_alone_has_no_label(self):
        import interfaz
        self.assertEqual(interfaz.componer({"en": "Hello."}), "Hello.")

    def test_doubtful_language_is_warned_only_in_automatic(self):
        import interfaz
        aviso = "Idioma dudoso: fíjalo en «Hablas en»"
        self.assertEqual(interfaz.idioma_dudoso({"texto": "x", "prob_idioma": 0.628}), aviso)
        self.assertEqual(interfaz.idioma_dudoso({"texto": "x", "prob_idioma": 0.80}), "")
        self.assertEqual(interfaz.idioma_dudoso({"texto": "x", "prob_idioma": None}), "")
        self.assertEqual(interfaz.idioma_dudoso({"texto": "", "prob_idioma": 0.5}), "")

    def test_answer_options_map_to_modes(self):
        import interfaz
        self.assertEqual(interfaz.RESPUESTAS, {"Mismo": "mismo", "Español": "es", "English": "en", "Los dos": "ambos"})

    def test_an_opened_audio_uses_the_chosen_mode(self):
        import interfaz
        ventana = SimpleNamespace(avisos=queue.Queue(), servicio="servicio")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frase.wav"
            write_wav(path, np.zeros(16000), 16000)
            with mock.patch("asr_es.whisper.transcribe_whisper", return_value=self.RESULTADO), \
                    mock.patch("interfaz.responder_frase") as responder:
                interfaz.Ventana.transcribir_archivo(ventana, str(path), "auto", True, "ambos")
        responder.assert_called_once_with(ventana.avisos, "servicio", self.RESULTADO, str(path), "ambos")
```

- [ ] **Step 2: Ver que fallan**

Run: `... -m unittest tests_asr.test_voz`
Expected: fallan las 12 nuevas.

- [ ] **Step 3: Implementar**

- `from asr_es import traductor, voz`. Se llama siempre como `traductor.traducir` y `voz.decir`, para que las pruebas los puedan sustituir.
- `responder_frase` sale sin hacer nada si no hay texto. Agrega `info["idioma"] = idioma` al mismo diccionario que devuelve `voz.decir`.
- `"generando"` conserva el texto «Generando tu voz...».
- Archivos: `VOZ_GENERADA / f"voz_{datetime.now():%Y%m%d_%H%M%S}_{idioma}.wav"`.
- Los dos métodos de `Ventana` llaman `responder_frase(self.avisos, self.servicio if repetir else None, resultado, archivo, modo)`; al grabar, `str(archivo)`.

- [ ] **Step 4: Ver que pasan**

Run: la suite completa.
Expected: OK.

---

### Task 4: Ventana

**Files:**
- Modify: `interfaz.py` (`Ventana` y encabezado del archivo)
- Test: `actualizacion/tests_asr/test_voz.py` (clase nueva `ColaTests` y pruebas en `VentanaVozTests`)

**Interfaces:**
- Consumes: todo lo de la tarea 3 y `traductor.disponible`.
- Produces: `class ColaAudio(tocar, sonando, parar)` con `agregar(ruta)`, `avanzar()`, `vaciar()`; `estado_respuesta(hay: bool) -> tuple[str, str]`; `Ventana.trabajar(tarea, libera=True)`; `Ventana.audios: dict[str, str]`; `Ventana.escuchar_idioma(idioma)`.

- [ ] **Step 1: Pruebas que fallan**

```python
class ColaTests(unittest.TestCase):
    def setUp(self):
        import interfaz
        self.tocados, self.suena = [], False
        self.parar = mock.Mock()
        self.cola = interfaz.ColaAudio(self.tocados.append, lambda: self.suena, self.parar)

    def test_the_second_audio_waits_for_the_first(self):
        self.cola.agregar("en.wav")
        self.cola.avanzar()
        self.suena = True
        self.cola.agregar("es.wav")
        self.cola.avanzar()
        self.assertEqual(self.tocados, ["en.wav"])
        self.suena = False
        self.cola.avanzar()
        self.assertEqual(self.tocados, ["en.wav", "es.wav"])

    def test_emptying_stops_and_cancels_what_waits(self):
        self.suena = True
        self.cola.agregar("es.wav")
        self.cola.vaciar()
        self.suena = False
        self.cola.avanzar()
        self.parar.assert_called_once_with()
        self.assertEqual(self.tocados, [])
```

En `VentanaVozTests`:

```python
    def test_stopping_the_audio_also_cancels_what_waits(self):
        import interfaz
        ventana = mock.MagicMock()
        interfaz.Ventana.detener_audio(ventana)
        ventana.cola.vaciar.assert_called_once_with()

    def test_each_play_button_plays_its_language(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.audios = {"es": "a_es.wav"}
        interfaz.Ventana.escuchar_idioma(ventana, "es")
        ventana.detener_audio.assert_called_once_with()
        ventana.cola.agregar.assert_called_once_with("a_es.wav")
        interfaz.Ventana.escuchar_idioma(ventana, "en")
        ventana.cola.agregar.assert_called_once()

    def test_answer_selector_is_disabled_without_the_translator(self):
        import interfaz
        self.assertEqual(interfaz.estado_respuesta(False), ("Responder en (traductor no instalado):", "disabled"))
        self.assertEqual(interfaz.estado_respuesta(True), ("Responder en:", "normal"))

    def test_buttons_come_back_only_when_the_work_ends(self):
        import interfaz
        for libera, esperado in ((True, [("terminado", None)]), (False, [])):
            ventana = SimpleNamespace(avisos=queue.Queue())
            with mock.patch("threading.Thread") as hilo:
                interfaz.Ventana.trabajar(ventana, lambda: None, libera)
                hilo.call_args.kwargs["target"]()
            self.assertEqual(self.avisos(ventana), esperado)

    def test_a_failed_task_reports_the_error_and_ends(self):
        import interfaz
        ventana = SimpleNamespace(avisos=queue.Queue())
        with mock.patch("threading.Thread") as hilo:
            interfaz.Ventana.trabajar(ventana, mock.Mock(side_effect=ValueError("sin micrófono")))
            hilo.call_args.kwargs["target"]()
        self.assertEqual(self.avisos(ventana), [("error", "Error: sin micrófono"), ("terminado", None)])
```

- [ ] **Step 2: Ver que fallan**

Run: `... -m unittest tests_asr.test_voz`
Expected: fallan las 7 nuevas.

- [ ] **Step 3: Implementar la ventana**

- Fila «Hablas en:» (antes «Idioma:») y, debajo, la fila de `estado_respuesta` con `RESPUESTAS`. `pintar_idioma` se vuelve `pintar(opciones, variable)` y sirve para las dos filas. `selector(estado)` también activa o desactiva la segunda fila, salvo si no hay traductor.
- Botones **▶ Español** y **▶ English** en lugar de «Escuchar otra vez»; `self.ultimo` se vuelve `self.audios`. Cada botón se activa al terminar el trabajo si su idioma está en `self.audios`. `limpiar` vacía `audios` y `fallos`.
- La etiqueta de abajo va en su propia fila, con `wraplength`, porque ya no cabe junto a los botones. Geometría 720×620, mínimo 520×480.
- `detener_audio` llama `self.cola.vaciar()`. `sonando` es `sd.get_stream().active`, y cuenta como `False` si no hay reproducción. `revisar_avisos` llama `self.cola.avanzar()` en cada vuelta.
- `trabajar` avisa `("terminado", None)` al final si `libera`. `cargar_voz` usa `libera=False`, porque acaba antes que Whisper y activaría Grabar antes de tiempo.
- En `revisar_avisos`, solo `"terminado"` vuelve a activar los botones. Los demás avisos cambian textos y estado:

| Aviso | Qué hace |
|---|---|
| `transcribiendo`, `traduciendo`, `generando` | `ocupado(...)` con el botón «Transcribiendo...», «Traduciendo...» o «Generando...» |
| `resultado` | Caja, estado y `self.base` = confianza + `idioma_dudoso` |
| `traduccion` | Caja con el texto compuesto y estado `LISTO` |
| `voz` | `audios[idioma]`, etiqueta = `self.base` + `etiqueta_voz` (sin duplicarla), `cola.agregar` y estado `LISTO` |
| `traduccion_error`, `voz_error`, `error` | Se guarda en `self.fallos` y se muestra en el estado |
| `terminado` | Activa los botones; si hay `fallos`, el estado los muestra juntos, separados por « · » |

  Así, con «Los dos», el error de un idioma no lo tapa el «Listo» del otro.

- [ ] **Step 4: Ver que pasan**

Run: la suite completa.
Expected: OK, sin advertencias.

---

### Task 5: Verificación con los modelos reales

**Files:** ninguno del programa; scripts en el scratchpad.

- [ ] **Step 1: El caso enredado.** Generar con el servicio la frase en inglés de la medición, con `voz_20261108_170208.wav` y `cfg_weight` 0.0.
Expected: `repetidos` = 1, duración menor a 12 s y la transcripción de Whisper completa.

- [ ] **Step 2: La ventana, sin internet** (`HF_HUB_OFFLINE=1`), con `filedialog` sustituido y `voz_20261015_151612.wav` («El río atraviesa la ciudad de norte a sur.»). Probar los cuatro modos.
Expected: los textos de la caja son correctos; con «Los dos» hay `_es.wav` y `_en.wav` y no se enciman; los botones ▶ se activan según los audios. Tomar una captura de la ventana para revisar que todo quepa.

- [ ] **Step 3: Inglés → español** con un audio en inglés generado con la voz clonada.
Expected: la transcripción en inglés, la traducción en español y el audio en español completos. Se reporta que la muestra es generada.

- [ ] **Step 4: Memoria y tiempo.** Registrar el pico de `nvidia-smi` durante los pasos 2 y 3 y los segundos por modo.
Expected: pico de 3969 MB o menos.

- [ ] **Step 5: Suite completa y reporte.** Borrar los audios de prueba que queden en `voz_generada/` **solo** si los creó esta verificación. Reportar cifras, el comando para abrir la ventana y lo que no se verificó: micrófono, inglés real y acento.

---

## Resultado (2026-11-23)

- Suite: 122 pruebas OK (81 anteriores y 41 nuevas).
- Cambio al plan: la primera traducción tardó 23.9 s, casi todo en importar las bibliotecas. Se agregó
  `traductor.preparar()`, que la ventana corre en segundo plano después de cargar Whisper, con un candado para no
  cargar dos veces el mismo modelo.
- Caso enredado: se repitió una vez; pasó de 20.9 s a 7.2 s, transcripción completa, parecido 0.791. Tardó 36 s.
- Ventana real sin internet: 6 casos, 8 audios, todos transcritos completos por Whisper. Pico de la tarjeta: 3933 MB.
- Español, frase de 4 s: traducir 0.4 s; voz de 4 a 5 s por idioma. Whisper en el procesador, unos 13 s.
- Sin verificar: micrófono, inglés real (la muestra en inglés fue generada) y acento.
