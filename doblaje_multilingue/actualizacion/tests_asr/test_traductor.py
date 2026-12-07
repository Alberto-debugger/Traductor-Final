"""Pruebas del traductor. No cargan modelos: sustituyen `cargar`."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from actualizacion.asr_es import traductor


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

    def test_both_directions_can_be_loaded_ahead(self):
        with mock.patch.object(traductor, "cargar") as cargar:
            traductor.preparar()
        self.assertEqual([c.args for c in cargar.call_args_list], [("es", "en"), ("en", "es")])

    def test_two_threads_do_not_load_the_same_model_twice(self):
        # La carga adelantada y la primera frase pueden coincidir; lru_cache por sí solo cargaría dos veces.
        import threading, time
        dentro, pico = [], []

        def lento(de, a):
            dentro.append(1)
            pico.append(len(dentro))
            time.sleep(0.05)
            dentro.pop()
            return lambda frases: ["ok"]

        with mock.patch.object(traductor, "cargar", side_effect=lento):
            hilos = [threading.Thread(target=traductor.traducir, args=("Hola.", "es", "en")) for _ in range(3)]
            [h.start() for h in hilos]
            [h.join() for h in hilos]
        self.assertEqual(max(pico), 1)


class CarpetaTests(unittest.TestCase):
    # snapshot_download(local_files_only=True) devuelve la carpeta aunque le falten archivos.
    def test_a_complete_cache_does_not_use_the_network(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "pytorch_model.bin").write_bytes(b"x")
            with mock.patch("huggingface_hub.snapshot_download", return_value=folder) as bajar:
                self.assertEqual(traductor.carpeta_modelo("es", "en"), Path(folder))
            self.assertEqual([c.kwargs.get("local_files_only") for c in bajar.call_args_list], [True])
            # Sin el filtro, pide también el README y demás, que no se bajan, y toma la caché por incompleta.
            self.assertEqual(bajar.call_args.kwargs["allow_patterns"], traductor.ARCHIVOS)

    def test_an_incomplete_cache_is_downloaded(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch("huggingface_hub.snapshot_download", return_value=folder) as bajar:
                traductor.carpeta_modelo("es", "en")
        self.assertEqual(bajar.call_count, 2)
        self.assertNotIn("model.safetensors", bajar.call_args.kwargs["allow_patterns"])
        self.assertIn("pytorch_model.bin", bajar.call_args.kwargs["allow_patterns"])


if __name__ == "__main__":
    unittest.main()
