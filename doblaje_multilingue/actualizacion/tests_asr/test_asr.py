from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from asr_es.audio import read_audio, write_wav
from asr_es.features import FeatureConfig, _resample_direct, extract_features, radix2_rfft, resample
from asr_es.metrics import error_rates
from asr_es.text import normalize_text
from asr_es.vad import VADConfig, detect_speech
from asr_es import wav2vec
from asr_es.vowels import (VOWELS, VowelClassifier, VowelRecording, cross_validate_by_speaker, evaluate,
                           load_folder, low_bands, vowel_windows)


class AcousticTests(unittest.TestCase):
    def test_fft_matches_independent_numpy_reference(self):
        x = np.random.default_rng(7).normal(size=(7, 400))
        np.testing.assert_allclose(radix2_rfft(x, 512), np.fft.rfft(x, n=512), atol=1e-11)

    def test_resampling_suppresses_aliasing(self):
        t = np.arange(48000) / 48000
        low = resample(np.sin(2 * np.pi * 1000 * t), 48000, 16000)[200:-200]
        high = resample(np.sin(2 * np.pi * 10000 * t), 48000, 16000)[200:-200]
        self.assertGreater(np.sqrt(np.mean(low**2)), 0.65)
        self.assertLess(np.sqrt(np.mean(high**2)), 0.015)

    def test_fast_resampling_matches_direct_reference(self):
        # Pesos precalculados por fase frente al cálculo directo de cada salida, bordes incluidos.
        rng = np.random.default_rng(3)
        for rate in (48000, 44100, 32000, 22050, 8000):
            for length in (1, 50, 300, 20000):
                x = rng.normal(size=length)
                outputs = np.arange(len(resample(x, rate, 16000)))
                np.testing.assert_allclose(resample(x, rate, 16000), _resample_direct(x, rate, 16000, outputs), atol=1e-9)

    def test_features_preserve_temporal_changes(self):
        t = np.arange(16000) / 16000
        x = np.r_[np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 2000 * t)]
        f = extract_features(x, 16000)
        self.assertEqual(f.shape, (199, 40))
        self.assertTrue(np.isfinite(f).all())
        self.assertGreater(np.linalg.norm(f[10:80].mean(0) - f[110:180].mean(0)), 1)

    def test_short_and_silent_audio_is_finite(self):
        for x in (np.zeros(1), np.zeros(16000), np.ones(400)):
            self.assertTrue(np.isfinite(extract_features(x, 16000)).all())
        with self.assertRaises(ValueError):
            extract_features(np.array([]), 16000)

    def test_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            samples = np.linspace(-0.9, 0.9, 1000)
            write_wav(path, samples)
            restored, rate = read_audio(path)
            self.assertEqual(rate, 16000)
            np.testing.assert_allclose(restored, samples, atol=5e-5)
            with self.assertRaises(FileExistsError):
                write_wav(path, samples)

    def test_vad_rejects_silence_and_segments_long_speech(self):
        rate = 16000
        silence, diagnostics = detect_speech(np.zeros(rate), rate)
        self.assertEqual(silence, [])
        self.assertEqual(diagnostics["speech_ratio"], 0)
        t = np.arange(2 * rate) / rate
        audio = 0.5 * np.sin(2 * np.pi * 220 * t)
        config = VADConfig(max_segment_seconds=0.8, overlap_seconds=0.2)
        segments, _ = detect_speech(audio, rate, config)
        self.assertGreaterEqual(len(segments), 3)
        self.assertTrue(all((s.end_sample - s.start_sample) / rate <= 0.8 for s in segments))

    def test_vad_ignores_microphone_startup_when_estimating_noise(self):
        # 0.5 s de casi ceros (micrófono arrancando), ruido de cuarto a ~-55 dB y una vocal de 0.3 s.
        rate, rng = 16000, np.random.default_rng(5)
        startup = rng.choice([-1, 0, 1], round(0.5 * rate)) / 32768
        room = lambda seconds: rng.normal(0, 0.0018, round(seconds * rate))
        t = np.arange(round(0.3 * rate)) / rate
        vowel = 0.2 * np.sin(2 * np.pi * 200 * t) + room(0.3)
        audio = np.concatenate([startup, room(0.7), vowel, room(0.5)])
        segments, diagnostics = detect_speech(audio, rate)
        self.assertGreater(diagnostics["noise_floor_db"], -60)
        self.assertEqual(len(segments), 1)
        start, end = segments[0].seconds(rate)
        self.assertGreater(start, 1.0)  # La vocal empieza en 1.2 s; antes solo hay ruido del cuarto.
        self.assertLess(end, 1.75)


class TextTests(unittest.TestCase):
    def test_spanish_accents_and_explicit_number_policy(self):
        self.assertEqual(normalize_text("¡El NIÑO pidió café!"), "el niño pidió café")
        with self.assertRaises(ValueError):
            normalize_text("tengo 23 años")

    def test_error_rates_use_corpus_denominators(self):
        rates = error_rates(["mi casa", "hola"], ["mi taza", ""])
        self.assertAlmostEqual(rates["wer"], 2 / 3)
        self.assertEqual(error_rates(["hola"], ["hola"])["cer"], 0)


# Formantes aproximados F1, F2, F3 (Hz) de las vocales del español.
FORMANTS = {"a": (730, 1250, 2600), "e": (480, 1900, 2600), "i": (290, 2300, 3000),
            "o": (480, 880, 2500), "u": (320, 750, 2400)}


def synthetic_vowel(vowel, f0, scale, seed, rate=16000):
    """Vocal sintética fuente-filtro: armónicos de f0 con picos en los formantes y silencio alrededor."""
    rng = np.random.default_rng(seed)
    t = np.arange(rate) / rate
    harmonics = np.arange(1, int(4500 // f0) + 1) * f0
    envelope = sum(1 / (1 + ((harmonics - f * scale) / (60 + 0.06 * f * scale)) ** 2) for f in FORMANTS[vowel])
    phases = rng.uniform(0, 2 * np.pi, len(harmonics))
    voiced = (envelope[:, None] * np.sin(2 * np.pi * harmonics[:, None] * t + phases[:, None])).sum(axis=0)
    silence = np.zeros(round(0.3 * rate))
    x = np.concatenate([silence, 0.3 * voiced / np.abs(voiced).max(), silence])
    return x + rng.normal(0, 1e-3, len(x)), rate


class VowelTests(unittest.TestCase):
    SPEAKERS = ((110, 0.96), (130, 1.0), (180, 1.04), (210, 1.08), (240, 1.1), (120, 0.98))

    @classmethod
    def setUpClass(cls):
        cls.recordings = [
            VowelRecording(vowel_windows(*synthetic_vowel(v, f0, scale, seed=10 * s + k)), k, f"h{s}", f"{v}{s}")
            for s, (f0, scale) in enumerate(cls.SPEAKERS) for k, v in enumerate(VOWELS)]

    def test_windows_summarize_only_bands_below_4khz(self):
        bands = int(low_bands().sum())
        self.assertLess(bands, FeatureConfig().n_mels)
        self.assertEqual(self.recordings[0].windows.shape[1], 2 * bands)
        short = vowel_windows(*synthetic_vowel("a", 150, 1.0, seed=1, rate=8000))
        self.assertEqual(short.shape[1], 2 * bands)

    def test_classifier_recognizes_unseen_speakers(self):
        result = cross_validate_by_speaker(self.recordings)
        self.assertEqual(result["hablantes"], len(self.SPEAKERS))
        self.assertGreaterEqual(result["precision"], 0.9)

    def test_saved_model_gives_identical_probabilities(self):
        model = VowelClassifier.fit(self.recordings)
        windows = vowel_windows(*synthetic_vowel("o", 160, 1.02, seed=99))
        self.assertEqual(model.predict(windows)[0], "o")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocales.npz"
            model.save(path)
            np.testing.assert_allclose(VowelClassifier.load(path).probabilities(windows), model.probabilities(windows))

    def test_folder_loader_skips_augmented_copies(self):
        with tempfile.TemporaryDirectory() as folder:
            for k, v in enumerate(VOWELS):
                x, rate = synthetic_vowel(v, 140, 1.0, seed=k)
                for name in ("1.wav", "1_pitch.wav", "1_speed.wav"):
                    write_wav(Path(folder) / v / name, x, rate)
            recordings = load_folder(folder)
        self.assertEqual(sorted(r.name for r in recordings), [f"{v}/1.wav" for v in VOWELS])
        self.assertEqual(evaluate(VowelClassifier.fit(self.recordings), recordings)["grabaciones"], 5)

class Wav2VecTests(unittest.TestCase):
    def write_audio(self, folder, samples):
        path = Path(folder) / "audio.wav"
        write_wav(path, samples, 16000)
        return path

    def test_clean_text_maps_model_output_to_our_alphabet(self):
        self.assertEqual(wav2vec.clean_text("HOLA CÓMO ESTÁS"), "hola cómo estás")
        self.assertEqual(wav2vec.clean_text("schröder 3 bien-venido"), "schroder bien venido")
        self.assertEqual(wav2vec.clean_text("123"), "")

    def test_silence_does_not_load_the_model(self):
        with tempfile.TemporaryDirectory() as folder,                 mock.patch.dict(wav2vec.transcribe_wav2vec.__globals__, {"load_recognizer": mock.Mock(side_effect=AssertionError)}):
            result = wav2vec.transcribe_wav2vec(self.write_audio(folder, np.zeros(16000)))
        self.assertEqual(result["estado"], "sin habla")

    def real_module(self):
        import importlib
        return importlib.import_module(wav2vec.load_recognizer.__module__)

    def test_model_folder_can_be_a_plain_local_folder(self):
        # La carpeta portátil guarda el modelo en modelo\ para no pasar el límite de 260 caracteres.
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", ASR_MODELO=folder), \
                mock.patch("huggingface_hub.snapshot_download", return_value=folder) as download:
            self.assertEqual(self.real_module()._model_folder(), folder)
        self.assertEqual(download.call_args.kwargs["local_dir"], folder)

    def test_model_already_in_the_local_folder_needs_no_internet(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", ASR_MODELO=folder), \
                mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError("sin internet")):
            for name in wav2vec.FILES:
                (Path(folder) / name).write_text("{}")
            self.assertEqual(self.real_module()._model_folder(), folder)

    def voice_with_pause(self, pause_seconds):
        rng = np.random.default_rng(3)
        t = np.arange(16000) / 16000
        voice = 0.3 * np.sin(2 * np.pi * 200 * t)
        audio = np.concatenate([np.zeros(8000), voice, np.zeros(pause_seconds * 16000), voice, np.zeros(8000)])
        return audio + rng.normal(0, 0.0018, len(audio))  # Ruido de cuarto, como en una grabación real.

    def test_short_audio_reaches_the_model_whole(self):
        audio = self.voice_with_pause(1)
        lengths = []

        def recognize(samples):
            lengths.append(len(samples))
            return "hola", 0.9

        with tempfile.TemporaryDirectory() as folder,                 mock.patch.dict(wav2vec.transcribe_wav2vec.__globals__, {"load_recognizer": lambda device: recognize}):
            result = wav2vec.transcribe_wav2vec(self.write_audio(folder, audio))
        self.assertEqual(lengths, [len(audio)])
        self.assertEqual(result["texto"], "hola")

    def test_long_audio_rejects_low_confidence_and_keeps_good_segments(self):
        audio = self.voice_with_pause(32)
        answers = iter([("hola", 0.9), ("ruido", 0.05)])
        with tempfile.TemporaryDirectory() as folder,                 mock.patch.dict(wav2vec.transcribe_wav2vec.__globals__, {"load_recognizer": lambda device: lambda samples: next(answers)}):
            result = wav2vec.transcribe_wav2vec(self.write_audio(folder, audio))
        self.assertEqual(result["texto"], "hola")
        self.assertEqual([item["rechazado"] for item in result["segmentos"]], [False, True])
        self.assertEqual(result["confianza"], 0.9)


class FakeWhisper:
    """Sustituye al modelo Whisper: devuelve segmentos fijos y recuerda cómo lo llamaron."""
    def __init__(self, probabilidades, segmentos):
        self.probabilidades, self.segmentos = probabilidades, segmentos
        self.detecciones, self.llamadas = 0, []

    def detect_language(self, audio):
        self.detecciones += 1
        mejor = max(self.probabilidades, key=self.probabilidades.get)
        return mejor, self.probabilidades[mejor], list(self.probabilidades.items())

    def transcribe(self, audio, **opciones):
        from types import SimpleNamespace
        self.llamadas.append(opciones)
        return iter(self.segmentos), SimpleNamespace(language=opciones.get("language"))


def whisper_segment(texto, avg_logprob, tokens=5):
    from types import SimpleNamespace
    return SimpleNamespace(text=texto, avg_logprob=avg_logprob, tokens=list(range(tokens)))


class WhisperTests(unittest.TestCase):
    def voice(self, folder):
        t = np.arange(32000) / 16000
        path = Path(folder) / "voz.wav"
        write_wav(path, np.concatenate([np.zeros(8000), 0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(8000)]), 16000)
        return path

    def run_whisper(self, model, **opciones):
        from asr_es import whisper
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(
                whisper.transcribe_whisper.__globals__, {"load_whisper": lambda *a, **k: model}):
            return whisper.transcribe_whisper(self.voice(folder), **opciones)

    def test_language_is_chosen_only_between_spanish_and_english(self):
        from asr_es import whisper
        self.assertEqual(whisper.elegir_idioma({"is": 0.6, "es": 0.3, "en": 0.1}), ("es", 0.75))

    def test_fixed_language_skips_detection(self):
        model = FakeWhisper({"es": 0.9, "en": 0.1}, [whisper_segment(" Hello", -0.1)])
        result = self.run_whisper(model, idioma="en")
        self.assertEqual(model.detecciones, 0)
        self.assertEqual(model.llamadas[0]["language"], "en")
        self.assertEqual(result["idioma"], "en")

    def test_detected_english_is_transcribed_with_its_confidence(self):
        import math
        model = FakeWhisper({"en": 0.9, "es": 0.1, "is": 0.0}, [whisper_segment(" Hello, how are you?", -0.1)])
        result = self.run_whisper(model)
        self.assertEqual(result["texto"], "Hello, how are you?")
        self.assertEqual(result["idioma"], "en")
        self.assertEqual(result["confianza"], round(math.exp(-0.1), 4))
        self.assertEqual(model.llamadas[0]["language"], "en")
        self.assertEqual(model.llamadas[0]["beam_size"], 5)
        self.assertFalse(model.llamadas[0]["condition_on_previous_text"])

    def test_silence_does_not_load_whisper(self):
        from asr_es import whisper
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(
                whisper.transcribe_whisper.__globals__, {"load_whisper": mock.Mock(side_effect=AssertionError)}):
            path = Path(folder) / "silencio.wav"
            write_wav(path, np.zeros(16000), 16000)
            result = whisper.transcribe_whisper(path)
        self.assertEqual(result["estado"], "sin habla")
        self.assertEqual(result["texto"], "")

    def test_low_confidence_is_rejected(self):
        result = self.run_whisper(FakeWhisper({"es": 1.0}, [whisper_segment(" algo", -3.0)]), idioma="es")
        self.assertEqual(result["texto"], "")
        self.assertEqual(result["estado"], "voz rechazada por baja confianza")

    def test_no_segments_gives_empty_text(self):
        result = self.run_whisper(FakeWhisper({"es": 1.0}, []), idioma="es")
        self.assertEqual(result["texto"], "")
        self.assertEqual(result["confianza"], 0.0)


class SilenceStopTests(unittest.TestCase):
    """Corte automático de la grabación, probado con audio sintético en vez del micrófono."""
    RATE = 16000

    def noise(self, seconds, seed=0):
        # Ruido de cuarto a unos -60 dB.
        return np.random.default_rng(seed).normal(0, 0.001, round(seconds * self.RATE))

    def voice(self, seconds):
        t = np.arange(round(seconds * self.RATE)) / self.RATE
        return 0.1 * np.sin(2 * np.pi * 200 * t) + self.noise(seconds, seed=1)

    def stop_point(self, signal, **options):
        """Entrega el audio en bloques de 1000 muestras, como llegarían del micrófono."""
        import asr_es.audio as audio
        stopper = audio.SilenceStopper(self.RATE, **options)
        for start in range(0, len(signal), 1000):
            reason = stopper.push(signal[start:start + 1000])
            if reason:
                return reason, stopper.seconds
        return None, stopper.seconds

    def test_stops_after_silence_that_follows_voice(self):
        signal = np.concatenate([self.noise(1), self.voice(2), self.noise(5)])
        reason, seconds = self.stop_point(signal, silence_seconds=1.5)
        self.assertEqual(reason, "silencio")
        self.assertAlmostEqual(seconds, 3 + 1.5, delta=0.1)

    def test_short_pause_inside_the_sentence_does_not_stop(self):
        signal = np.concatenate([self.noise(1), self.voice(1), self.noise(1), self.voice(1), self.noise(5)])
        reason, seconds = self.stop_point(signal, silence_seconds=1.5)
        self.assertEqual(reason, "silencio")
        self.assertAlmostEqual(seconds, 4 + 1.5, delta=0.1)

    def test_gives_up_when_nobody_speaks(self):
        reason, seconds = self.stop_point(self.noise(15), wait_seconds=10)
        self.assertEqual(reason, "sin voz")
        self.assertAlmostEqual(seconds, 10, delta=0.1)

    def test_a_short_click_is_not_voice(self):
        signal = np.concatenate([self.noise(1), self.voice(0.05), self.noise(12)])
        reason, seconds = self.stop_point(signal, wait_seconds=10)
        self.assertEqual(reason, "sin voz")
        self.assertAlmostEqual(seconds, 10, delta=0.1)

    def test_never_records_more_than_the_maximum(self):
        signal = np.concatenate([self.noise(0.5), self.voice(35)])
        reason, seconds = self.stop_point(signal, max_seconds=30)
        self.assertEqual(reason, "máximo")
        self.assertAlmostEqual(seconds, 30, delta=0.1)

    def test_rejects_invalid_times(self):
        import asr_es.audio as audio
        for options in ({"silence_seconds": 0}, {"max_seconds": 31}, {"wait_seconds": -1}):
            with self.assertRaises(ValueError):
                audio.SilenceStopper(self.RATE, **options)


class FakeMicrophone:
    """Sustituye a sounddevice: entrega ruido de cuarto en bloques, sin tocar el micrófono."""
    def __init__(self):
        self.reads = 0

    def query_devices(self, kind):
        return {"default_samplerate": 16000}

    def InputStream(self, **options):
        microphone = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *error):
                return False

            def read(self, frames):
                microphone.reads += 1
                return np.random.default_rng(microphone.reads).normal(0, 0.001, (frames, 1)).astype("float32"), False
        return Stream()


class ManualStopTests(unittest.TestCase):
    def test_a_click_stops_the_recording_before_the_silence(self):
        import asr_es.audio as audio
        microphone = FakeMicrophone()
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("sys.modules", sounddevice=microphone):
            path = Path(folder) / "voz.wav"
            result = audio.record_until_silence(path, stop=lambda: microphone.reads >= 10)
            self.assertEqual(result["motivo"], "detenido")
            self.assertAlmostEqual(result["segundos"], 0.5, delta=0.01)
            self.assertTrue(path.exists())


class InterfaceTextTests(unittest.TestCase):
    def test_shows_the_recognized_text(self):
        import interfaz
        texto, estado = interfaz.describir({"texto": "hola cómo estás", "estado": "hipótesis del modelo"})
        self.assertEqual(texto, "hola cómo estás")
        self.assertEqual(estado, "Listo. Da clic en Grabar para otra frase.")

    def test_explains_when_no_voice_was_heard(self):
        import interfaz
        texto, estado = interfaz.describir({"texto": "", "estado": "sin habla"})
        self.assertEqual(texto, "")
        self.assertIn("No se escuchó voz", estado)

    def test_shows_the_confidence_of_the_recognized_text(self):
        import interfaz
        self.assertEqual(interfaz.confianza({"texto": "hola cómo estás", "confianza": 0.8163}), "Confianza: 0.82")

    def test_shows_no_confidence_without_text(self):
        import interfaz
        self.assertEqual(interfaz.confianza({"texto": "", "confianza": 0.0, "estado": "sin habla"}), "")

    def test_shows_language_and_confidence(self):
        import interfaz
        self.assertEqual(interfaz.confianza({"texto": "hello", "idioma": "en", "confianza": 0.93}),
                         "Idioma: inglés · Confianza: 0.93")

    def test_an_opened_audio_is_transcribed_in_the_chosen_language(self):
        import queue
        from types import SimpleNamespace
        import interfaz
        ventana = SimpleNamespace(avisos=queue.Queue())
        resultado = {"texto": "hello", "idioma": "en", "confianza": 0.9}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ejemplo.wav"
            write_wav(path, np.zeros(16000), 16000)
            with mock.patch("asr_es.whisper.transcribe_whisper", return_value=resultado) as transcribe:
                interfaz.Ventana.transcribir_archivo(ventana, str(path), "en")
        self.assertEqual(transcribe.call_args.args[0], str(path))
        self.assertEqual(transcribe.call_args.kwargs["idioma"], "en")
        self.assertEqual(ventana.avisos.get_nowait(), ("resultado", resultado))

    def test_language_options_map_to_codes(self):
        import interfaz
        self.assertEqual(interfaz.OPCIONES, {"Automático": "auto", "Español": "es", "English": "en"})

    def test_an_unreadable_audio_explains_which_formats_work(self):
        import queue
        from types import SimpleNamespace
        import interfaz
        ventana = SimpleNamespace(avisos=queue.Queue())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nota de voz.m4a"
            path.write_bytes(b"\x00\x00\x00\x20ftypM4A " + bytes(200))
            with self.assertRaises(ValueError) as error:
                interfaz.Ventana.transcribir_archivo(ventana, str(path))
        self.assertIn("nota de voz.m4a", str(error.exception))
        self.assertIn("WAV, MP3, FLAC u OGG", str(error.exception))


if __name__ == "__main__":
    unittest.main()
