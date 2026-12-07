"""Pruebas de la voz clonada. No cargan modelos: usan un Chatterbox falso y un servicio falso."""
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

import numpy as np

from actualizacion.voz_clonada import servicio
from asr_es import voz
from asr_es.audio import write_wav


def leer_wav(ruta):
    with wave.open(str(ruta), "rb") as archivo:
        return archivo.getnframes() / archivo.getframerate()


class FakeEncoder:
    def __init__(self):
        self.llamadas = 0

    def embeds_from_wavs(self, wavs, sample_rate, as_spk=False):
        self.llamadas += 1
        self.frecuencias = getattr(self, "frecuencias", []) + [sample_rate]
        vector = np.array([1.0, len(wavs[0]) / 16000.0])
        return vector / np.linalg.norm(vector)


class FakeTTS:
    sr = 24000

    def __init__(self, falla=False, duraciones=()):
        self.llamadas, self.ve, self.falla, self.duraciones = [], FakeEncoder(), falla, list(duraciones)

    def generate(self, text, language_id, audio_prompt_path=None, cfg_weight=0.5):
        if self.falla:
            raise ValueError("idioma no soportado")
        self.llamadas.append({"text": text, "language_id": language_id, "audio_prompt_path": audio_prompt_path,
                              "cfg_weight": cfg_weight, "muestra_existe": Path(audio_prompt_path).exists()})
        duracion = self.duraciones.pop(0) if self.duraciones else 0.1
        if isinstance(duracion, Exception):
            raise duracion
        return np.full(round(duracion * self.sr), 0.1)


def recortar_falso(ruta, sr=None):
    sr = sr or 44100
    return np.full(sr if "corta" not in str(ruta) else sr // 2, 0.2), sr


class ServicioTests(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.carpeta = Path(carpeta.name)
        self.tts = FakeTTS()
        self.motor = servicio.Motor(self.tts, recortar=recortar_falso, carpeta_tmp=self.carpeta)
        self.muestra = self.carpeta / "muestra.wav"
        self.muestra.write_bytes(b"x")

    def test_short_sentences_are_kept_together(self):
        # Frases sueltas muy cortas pierden contexto: «Hello, how are you?» sola salió «How? How are you?».
        self.assertEqual(servicio.partir_frases("Hola, ¿cómo estás? Bien. ¡Vamos!"),
                         ["Hola, ¿cómo estás? Bien. ¡Vamos!"])

    def test_sentences_are_packed_up_to_the_maximum(self):
        frase = "a" * 58 + "."
        self.assertEqual(servicio.partir_frases(" ".join([frase] * 3)), [f"{frase} {frase}", frase])
        self.assertEqual(servicio.MAXIMO, 150)

    def test_long_sentence_is_split_at_commas(self):
        texto = ", ".join([" ".join(["palabra"] * 8)] * 6) + "."  # 388 caracteres
        pedazos = servicio.partir_frases(texto)
        self.assertGreater(len(pedazos), 1)
        self.assertTrue(all(len(p) <= 150 for p in pedazos))
        self.assertEqual(" ".join(pedazos), texto)

    def test_long_text_without_punctuation_is_split_at_spaces(self):
        texto = " ".join(["palabra"] * 80)
        pedazos = servicio.partir_frases(texto)
        self.assertTrue(all(0 < len(p) <= 150 for p in pedazos))
        self.assertEqual(" ".join(pedazos), texto)

    def test_blank_text_gives_no_sentences(self):
        self.assertEqual(servicio.partir_frases("   "), [])

    def test_speaking_joins_sentences_with_a_quarter_second_of_silence(self):
        salida = self.carpeta / "salida.wav"
        uno, dos = "uno " * 25 + "uno.", "dos " * 25 + "dos."   # 103 caracteres cada una: no caben juntas
        segundos = self.motor.hablar(f"{uno} {dos}", "en", str(self.muestra), str(salida), 0.0)
        self.assertAlmostEqual(segundos, 0.45, places=2)
        self.assertAlmostEqual(leer_wav(salida), 0.45, places=2)
        self.assertEqual([c["text"] for c in self.tts.llamadas], [uno, dos])
        self.assertEqual([c["cfg_weight"] for c in self.tts.llamadas], [0.0, 0.0])
        self.assertEqual({c["language_id"] for c in self.tts.llamadas}, {"en"})
        muestras = {c["audio_prompt_path"] for c in self.tts.llamadas}
        self.assertEqual(len(muestras), 1)
        self.assertNotEqual(muestras.pop(), str(self.muestra))  # Se usa la muestra recortada, no la original.
        self.assertTrue(all(c["muestra_existe"] for c in self.tts.llamadas))

    def test_text_without_words_is_an_error(self):
        with self.assertRaises(ValueError):
            self.motor.hablar("  ", "es", str(self.muestra), str(self.carpeta / "s.wav"), 0.5)

    def test_similarity_is_cosine_between_phrase_and_each_voice(self):
        parecidos = self.motor.parecidos(str(self.muestra), [str(self.muestra), str(self.carpeta / "corta.wav")])
        self.assertEqual(len(parecidos), 2)
        self.assertAlmostEqual(parecidos[0], 1.0, places=3)
        self.assertLess(parecidos[1], 1.0)

    def test_similarity_receives_audio_already_at_16_khz(self):
        # El codificador de Chatterbox remuestrea con resampy (no instalado) si no le llega audio a 16 kHz.
        self.motor.parecidos(str(self.muestra), [str(self.carpeta / "corta.wav")])
        self.assertEqual(set(self.tts.ve.frecuencias), {16000})

    def test_voice_embeddings_are_cached_by_path_and_date(self):
        voz = self.carpeta / "Ana.wav"
        voz.write_bytes(b"x")
        self.motor.parecidos(str(self.muestra), [str(voz)])
        self.motor.parecidos(str(self.muestra), [str(voz)])
        self.assertEqual(self.tts.ve.llamadas, 3)  # La voz una vez; la frase, en cada pedido.

    def test_a_failed_request_answers_with_the_error_and_keeps_serving(self):
        malo = servicio.Motor(FakeTTS(falla=True), recortar=recortar_falso, carpeta_tmp=self.carpeta)
        respuesta = servicio.atender({"id": 3, "accion": "hablar", "texto": "Hola.", "idioma": "xx",
                                      "muestra": str(self.muestra), "salida": str(self.carpeta / "s.wav"),
                                      "cfg_weight": 0.5}, malo)
        self.assertEqual(respuesta["id"], 3)
        self.assertFalse(respuesta["ok"])
        self.assertIn("idioma no soportado", respuesta["error"])
        self.assertFalse(servicio.atender({"id": 4, "accion": "otra"}, self.motor)["ok"])

    def test_speak_request_answers_with_output_and_seconds(self):
        salida = self.carpeta / "s.wav"
        respuesta = servicio.atender({"id": 5, "accion": "hablar", "texto": "Hola.", "idioma": "es",
                                      "muestra": str(self.muestra), "salida": str(salida), "cfg_weight": 0.5},
                                     self.motor)
        self.assertEqual(respuesta, {"id": 5, "ok": True, "salida": str(salida), "segundos": 0.1, "repetidos": 0})

    def hablar_con(self, duraciones, texto, cfg=0.0):
        tts = FakeTTS(duraciones=duraciones)
        motor = servicio.Motor(tts, recortar=recortar_falso, carpeta_tmp=self.carpeta)
        return motor.hablar(texto, "en", str(self.muestra), str(self.carpeta / "s.wav"), cfg), motor, tts

    # 70 caracteres: a menos de 7 por segundo son más de 10 s.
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


class ReglasVozTests(unittest.TestCase):
    def test_english_drops_the_accent_and_spanish_keeps_the_default(self):
        self.assertEqual(voz.cfg_para("en"), 0.0)
        self.assertEqual(voz.cfg_para("es"), 0.5)
        with self.assertRaises(ValueError):
            voz.cfg_para("fr")

    def test_registered_voice_is_used_when_it_reaches_the_threshold(self):
        self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Ana.wav"), Path("Alberto.wav")], [0.40, 0.81]),
                         (Path("Alberto.wav"), "Alberto", "registro"))

    def test_phrase_is_used_when_no_voice_reaches_the_threshold(self):
        self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Ana.wav")], [0.74]), (Path("f.wav"), None, "frase"))

    def test_phrase_is_used_without_registrations(self):
        self.assertEqual(voz.elegir_muestra(Path("f.wav"), [], []), (Path("f.wav"), None, "frase"))

    def test_tie_picks_the_first_voice_by_name(self):
        self.assertEqual(voz.elegir_muestra(Path("f.wav"), [Path("Beto.wav"), Path("Ana.wav")], [0.8, 0.8])[1], "Ana")

    def test_registered_voices_skip_unfinished_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            for nombre in ["Beto.wav", "Ana.wav", "_nuevo_1.wav", "notas.txt"]:
                (Path(folder) / nombre).write_bytes(b"x")
            self.assertEqual([p.name for p in voz.voces_registradas(folder)], ["Ana.wav", "Beto.wav"])
            self.assertEqual(voz.voces_registradas(Path(folder) / "no_existe"), [])


class FakeServicio:
    def __init__(self, parecidos=(), falla_parecido=False):
        self.pedidos, self.parecidos, self.falla_parecido = [], list(parecidos), falla_parecido

    def pedir(self, accion, **campos):
        self.pedidos.append((accion, campos))
        if accion == "parecido":
            if self.falla_parecido:
                raise voz.ErrorVoz("audio muy corto")
            return {"ok": True, "parecidos": self.parecidos}
        return {"ok": True, "salida": campos["salida"], "segundos": 1.0}


class DecirTests(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.carpeta = Path(carpeta.name)
        self.voces = self.carpeta / "voces"
        self.frase = self.carpeta / "frase.wav"
        self.salida = self.carpeta / "voz_generada" / "voz_1.wav"

    def test_without_registrations_similarity_is_not_requested(self):
        servicio_falso = FakeServicio()
        info = voz.decir(servicio_falso, "Hola.", "es", self.frase, self.salida, self.voces)
        self.assertEqual([a for a, _ in servicio_falso.pedidos], ["hablar"])
        campos = servicio_falso.pedidos[0][1]
        self.assertEqual(campos["muestra"], str(self.frase.resolve()))
        self.assertEqual(campos["cfg_weight"], 0.5)
        self.assertEqual(info, {"salida": str(self.salida.resolve()), "voz": None, "origen": "frase"})

    def test_with_a_matching_registration_it_speaks_with_that_voice(self):
        self.voces.mkdir()
        for nombre in ["Alberto.wav", "Ana.wav"]:
            (self.voces / nombre).write_bytes(b"x")
        servicio_falso = FakeServicio(parecidos=[0.83, 0.41])
        info = voz.decir(servicio_falso, "Hello.", "en", self.frase, self.salida, self.voces)
        self.assertEqual([a for a, _ in servicio_falso.pedidos], ["parecido", "hablar"])
        self.assertEqual(servicio_falso.pedidos[0][1]["voces"],
                         [str((self.voces / "Alberto.wav").resolve()), str((self.voces / "Ana.wav").resolve())])
        hablar = servicio_falso.pedidos[1][1]
        self.assertEqual(hablar["muestra"], str((self.voces / "Alberto.wav").resolve()))
        self.assertEqual(hablar["cfg_weight"], 0.0)
        self.assertEqual(hablar["texto"], "Hello.")
        self.assertEqual(hablar["idioma"], "en")
        self.assertEqual(info["voz"], "Alberto")
        self.assertEqual(info["origen"], "registro")

    def test_if_similarity_fails_the_phrase_is_used(self):
        self.voces.mkdir()
        (self.voces / "Alberto.wav").write_bytes(b"x")
        servicio_falso = FakeServicio(falla_parecido=True)
        info = voz.decir(servicio_falso, "Hola.", "es", self.frase, self.salida, self.voces)
        self.assertEqual(servicio_falso.pedidos[-1][1]["muestra"], str(self.frase.resolve()))
        self.assertEqual(info["origen"], "frase")


FALSO_SERVICIO = textwrap.dedent(r"""
    import json, sys
    sys.stderr.write("cargando " + "x" * 200000 + "\n"); sys.stderr.flush()
    print(json.dumps({"listo": True, "dispositivo": "cpu"}), flush=True)
    for linea in sys.stdin:
        pedido = json.loads(linea)
        sys.stderr.write("Sampling " + "x" * 200000 + "\n"); sys.stderr.flush()
        if pedido["accion"] == "muere":
            sys.stderr.write("memoria llena\n"); sys.stderr.flush()
            sys.exit(3)
        if pedido["accion"] == "falla":
            print(json.dumps({"id": pedido["id"], "ok": False, "error": "falló a propósito"}), flush=True)
        else:
            print(json.dumps({"id": pedido["id"], "ok": True, "eco": pedido}), flush=True)
""")


class ClienteTests(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.carpeta = Path(carpeta.name)
        script = self.carpeta / "falso_servicio.py"
        script.write_text(FALSO_SERVICIO, encoding="utf-8")
        self.servicio = voz.ServicioVoz(python=sys.executable, script=script)
        self.addCleanup(self.servicio.cerrar)

    def test_request_and_answer_through_a_real_process(self):
        respuesta = self.servicio.pedir("hablar", texto="¿qué tal, señor?")
        self.assertTrue(respuesta["ok"])
        self.assertEqual(respuesta["eco"]["texto"], "¿qué tal, señor?")

    def test_service_error_becomes_an_exception(self):
        with self.assertRaisesRegex(voz.ErrorVoz, "falló a propósito"):
            self.servicio.pedir("falla")

    def test_a_noisy_stderr_does_not_block_the_service(self):
        inicio = time.time()
        for _ in range(5):
            self.servicio.pedir("hablar", texto="hola")
        self.assertLess(time.time() - inicio, 20)

    def test_a_dead_service_gives_a_clear_error_and_restarts_next_time(self):
        with self.assertRaisesRegex(voz.ErrorVoz, "se cerró") as error:
            self.servicio.pedir("muere")
        self.assertIn("memoria llena", str(error.exception))
        self.assertTrue(self.servicio.pedir("hablar", texto="otra vez")["ok"])

    def test_missing_python_means_not_available(self):
        self.assertFalse(voz.disponible(self.carpeta / "no_existe" / "python.exe"))
        self.assertTrue(voz.disponible(sys.executable))

    def test_voice_python_can_come_from_an_environment_variable(self):
        with mock.patch.dict(os.environ, VOZ_PYTHON=str(self.carpeta / "py.exe")):
            self.assertEqual(voz.python_voz(), self.carpeta / "py.exe")


def tono(segundos, rate=16000):
    tiempo = np.arange(round(segundos * rate)) / rate
    return 0.3 * np.sin(2 * np.pi * 200 * tiempo)


class RegistroTests(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.carpeta = Path(carpeta.name)

    def test_names_with_accents_are_valid_and_spaces_are_tidied(self):
        self.assertEqual(voz.nombre_valido("  José   Núñez "), "José Núñez")
        self.assertEqual(voz.nombre_valido("Ana-María 2"), "Ana-María 2")

    def test_names_that_could_break_a_path_are_rejected(self):
        for malo in ["", "   ", "a/b", "a\\b", "C:", "..", "_oculto", "---", "x" * 31]:
            self.assertIsNone(voz.nombre_valido(malo), malo)

    def test_the_paragraph_and_the_permission_notice_are_the_agreed_ones(self):
        self.assertTrue(voz.PARRAFO.startswith("Hoy estoy grabando mi voz para el proyecto de doblaje de la escuela."))
        self.assertTrue(voz.PARRAFO.endswith("Quiero que esta voz suene clara, tranquila y natural."))
        self.assertEqual(voz.AVISO_PERMISO, "Registra solo tu propia voz o la de alguien que te dio permiso.")
        self.assertEqual((voz.REGISTRO_SILENCIO, voz.REGISTRO_MAXIMO, voz.MINIMO_VOZ), (3.0, 45.0, 10.0))

    def test_voice_seconds_are_measured(self):
        grabado = self.carpeta / "tono.wav"
        write_wav(grabado, np.concatenate([np.zeros(16000), tono(4), np.zeros(16000)]), 16000)
        self.assertAlmostEqual(voz.segundos_de_voz(grabado), 4.0, delta=0.5)

    def test_short_registration_is_rejected_and_deleted(self):
        grabado = self.carpeta / "_nuevo_1.wav"
        write_wav(grabado, tono(5), 16000)
        with self.assertRaisesRegex(ValueError, "Lee el párrafo completo"):
            voz.guardar_registro(grabado, self.carpeta, "Alberto")
        self.assertFalse(grabado.exists())
        self.assertFalse((self.carpeta / "Alberto.wav").exists())

    def test_long_registration_is_saved_with_the_name(self):
        grabado = self.carpeta / "_nuevo_1.wav"
        write_wav(grabado, tono(12), 16000)
        (self.carpeta / "Alberto.wav").write_bytes(b"viejo")
        guardado = voz.guardar_registro(grabado, self.carpeta, "Alberto")
        self.assertEqual(guardado, self.carpeta / "Alberto.wav")
        self.assertGreater(guardado.stat().st_size, 100)
        self.assertFalse(grabado.exists())


class VentanaVozTests(unittest.TestCase):
    def ventana(self):
        return SimpleNamespace(avisos=queue.Queue(), servicio=object())

    def avisos(self, ventana):
        vistos = []
        while not ventana.avisos.empty():
            vistos.append(ventana.avisos.get_nowait())
        return vistos

    def transcribir(self, ventana, resultado, repetir, decir):
        import interfaz
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frase.wav"
            write_wav(path, np.zeros(16000), 16000)
            with mock.patch("asr_es.whisper.transcribe_whisper", return_value=resultado),                     mock.patch("asr_es.voz.decir", decir):
                interfaz.Ventana.transcribir_archivo(ventana, str(path), "en", repetir=repetir)
        return path

    def test_voice_label_says_which_voice_was_used(self):
        import interfaz
        self.assertEqual(interfaz.etiqueta_voz({"voz": "Alberto", "origen": "registro"}), "Voz: Alberto (registro)")
        self.assertEqual(interfaz.etiqueta_voz({"voz": None, "origen": "frase"}), "Voz: la frase grabada")
        self.assertEqual(interfaz.etiqueta_voz(None), "")

    def test_checkbox_is_disabled_when_the_voice_is_not_installed(self):
        import interfaz
        self.assertEqual(interfaz.estado_casilla(False), ("Repetir con voz clonada (no instalada)", "disabled"))
        self.assertEqual(interfaz.estado_casilla(True), ("Repetir con voz clonada", "normal"))

    def test_with_the_checkbox_the_text_comes_first_then_the_voice(self):
        import interfaz
        ventana = self.ventana()
        resultado = {"texto": "hello", "idioma": "en", "confianza": 0.9}
        info = {"salida": "v.wav", "voz": None, "origen": "frase"}
        decir = mock.Mock(return_value=info)
        path = self.transcribir(ventana, resultado, True, decir)
        self.assertEqual(self.avisos(ventana), [("resultado", resultado), ("generando", "Generando tu voz..."),
                                                ("voz", info)])
        servicio_usado, texto, idioma, frase, salida, voces = decir.call_args.args
        self.assertIs(servicio_usado, ventana.servicio)
        self.assertEqual((texto, idioma, frase), ("hello", "en", str(path)))
        self.assertEqual(Path(salida).parent, interfaz.VOZ_GENERADA)
        self.assertEqual(voces, interfaz.VOCES)

    def test_without_the_checkbox_no_voice_is_generated(self):
        ventana = self.ventana()
        resultado = {"texto": "hello", "idioma": "en", "confianza": 0.9}
        decir = mock.Mock()
        self.transcribir(ventana, resultado, False, decir)
        decir.assert_not_called()
        self.assertEqual(self.avisos(ventana), [("resultado", resultado)])

    def test_no_text_means_no_voice(self):
        ventana = self.ventana()
        decir = mock.Mock()
        self.transcribir(ventana, {"texto": "", "estado": "sin habla"}, True, decir)
        decir.assert_not_called()

    def test_a_voice_failure_keeps_the_text(self):
        ventana = self.ventana()
        resultado = {"texto": "hola", "idioma": "es", "confianza": 0.9}
        self.transcribir(ventana, resultado, True, mock.Mock(side_effect=voz.ErrorVoz("sin memoria")))
        self.assertEqual(self.avisos(ventana), [("resultado", resultado), ("generando", "Generando tu voz..."),
                                                ("voz_error", "No se pudo generar la voz: sin memoria")])

    def test_recording_stops_the_playback_first(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.boton.__getitem__.return_value = "●  Grabar"
        orden = []
        ventana.detener_audio.side_effect = lambda: orden.append("detener")
        ventana.trabajar.side_effect = lambda tarea: orden.append("grabar")
        interfaz.Ventana.clic(ventana)
        self.assertEqual(orden, ["detener", "grabar"])

    def test_recording_clears_an_old_cancel(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.boton.__getitem__.return_value = "●  Grabar"
        interfaz.Ventana.clic(ventana)
        ventana.cancelado.clear.assert_called_once_with()

    def test_cancel_stops_the_microphone_and_marks_the_take(self):
        import interfaz
        import threading
        ventana = SimpleNamespace(detener=threading.Event(), cancelado=threading.Event())
        interfaz.Ventana.cancelar_grabacion(ventana)
        self.assertTrue(ventana.detener.is_set())
        self.assertTrue(ventana.cancelado.is_set())

    def grabar(self, cancelado):
        """Corre grabar_y_transcribir con un micrófono falso que deja un WAV de 1 s."""
        import interfaz
        import threading
        ventana = SimpleNamespace(avisos=queue.Queue(), detener=threading.Event(), cancelado=threading.Event(),
                                  servicio=None)
        if cancelado:
            ventana.cancelado.set()

        def microfono(ruta, *args, **kwargs):
            write_wav(ruta, np.zeros(16000), 16000)

        transcribir = mock.Mock(return_value={"texto": "hola", "idioma": "es", "confianza": 0.9})
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("interfaz.GRABACIONES", Path(folder)), \
                mock.patch("asr_es.audio.record_until_silence", microfono), \
                mock.patch("asr_es.whisper.transcribe_whisper", transcribir):
            interfaz.Ventana.grabar_y_transcribir(ventana)
            quedan = list(Path(folder).iterdir())
        return self.avisos(ventana), transcribir, quedan

    def test_a_cancelled_take_is_deleted_and_not_transcribed(self):
        import interfaz
        avisos, transcribir, quedan = self.grabar(cancelado=True)
        transcribir.assert_not_called()
        self.assertEqual(quedan, [])
        self.assertEqual(avisos, [("cancelado", interfaz.CANCELADO)])

    def test_without_cancel_the_take_is_transcribed(self):
        avisos, transcribir, quedan = self.grabar(cancelado=False)
        transcribir.assert_called_once()
        self.assertEqual(len(quedan), 1)
        self.assertEqual(avisos[0], ("transcribiendo", "Transcribiendo..."))

    def test_a_cancelled_registration_saves_nothing(self):
        import interfaz
        import threading
        ventana = SimpleNamespace(avisos=queue.Queue(), detener=threading.Event(), cancelado=threading.Event())
        ventana.cancelado.set()

        def microfono(ruta, *args, **kwargs):
            write_wav(ruta, np.zeros(16000), 16000)

        with tempfile.TemporaryDirectory() as folder, mock.patch("interfaz.VOCES", Path(folder)), \
                mock.patch("asr_es.audio.record_until_silence", microfono), \
                mock.patch("asr_es.voz.guardar_registro") as guardar:
            interfaz.Ventana.grabar_registro(ventana, "Alberto")
            quedan = list(Path(folder).iterdir())
        guardar.assert_not_called()
        self.assertEqual(quedan, [])
        self.assertEqual(self.avisos(ventana), [("cancelado", interfaz.CANCELADO)])

    def test_the_cancel_button_shows_only_while_recording(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.fallos = []
        interfaz.Ventana.modo_grabando(ventana, "Escuchando...")
        ventana.boton_cancelar.pack.assert_called_once()
        interfaz.Ventana.ocupado(ventana, "Transcribiendo...")
        interfaz.Ventana.liberar(ventana)
        self.assertEqual(ventana.boton_cancelar.pack_forget.call_count, 2)

    def test_the_cancel_notice_clears_the_box(self):
        import interfaz
        ventana = mock.MagicMock()
        interfaz.Ventana.atender_aviso(ventana, "cancelado", interfaz.CANCELADO)
        ventana.mostrar.assert_called_once_with("")
        ventana.estado.configure.assert_called_with(text=interfaz.CANCELADO)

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

    def test_an_error_stays_visible_when_the_other_language_works(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.fallos, ventana.audios, ventana.base = [], {}, ""
        for aviso in (("traduccion_error", "No se pudo traducir: x"),
                      ("voz", {"salida": "v_en.wav", "idioma": "en", "voz": None, "origen": "frase"})):
            interfaz.Ventana.atender_aviso(ventana, *aviso)
        ventana.estado.configure.assert_called_with(text=interfaz.LISTO)
        interfaz.Ventana.liberar(ventana)
        ventana.estado.configure.assert_called_with(text="No se pudo traducir: x")
        self.assertEqual(ventana.audios, {"en": "v_en.wav"})

    def test_two_voices_do_not_repeat_the_label(self):
        import interfaz
        ventana = mock.MagicMock()
        ventana.audios = {}
        interfaz.Ventana.atender_aviso(ventana, "resultado", {"texto": "hola", "idioma": "en", "confianza": 0.9,
                                                              "prob_idioma": 0.63})
        for idioma in ("en", "es"):
            interfaz.Ventana.atender_aviso(ventana, "voz", {"salida": f"v_{idioma}.wav", "idioma": idioma,
                                                            "voz": None, "origen": "frase"})
        ventana.seguridad.configure.assert_called_with(
            text="Idioma: inglés · Confianza: 0.90 · Idioma dudoso: fíjalo en «Hablas en» · Voz: la frase grabada")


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


if __name__ == "__main__":
    unittest.main()
