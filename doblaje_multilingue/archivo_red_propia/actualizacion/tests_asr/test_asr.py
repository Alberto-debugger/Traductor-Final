import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from asr_es.audio import read_audio, write_wav
from asr_es.augment import AugmentConfig, augment_audio, mask_features
from asr_es.data import (Entry, SpeechDataset, audit_partitions, cache_features, cache_path,
                         prepare_common_voice, read_manifest)
from asr_es.decoding import (DecoderPool, NGramLanguageModel, forced_align_words, mexican_phonetic_key,
                             prefix_beam_search)
from asr_es.engine import load_model, train, transcribe, tune_decoder
from asr_es.features import FeatureConfig, _resample_direct, extract_features, radix2_rfft, resample
from asr_es.metrics import error_rates
from asr_es.model import CRNN, ModelConfig
from asr_es.text import encode, greedy_decode, minimum_ctc_steps, normalize_text
from asr_es.vad import VADConfig, detect_speech
from asr_es import wav2vec
from asr_es.vowels import (VOWELS, VowelClassifier, VowelRecording, cross_validate_by_speaker, evaluate,
                           load_folder, low_bands, vowel_windows)

torch.set_num_threads(2)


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

    def test_augmentations_are_reproducible_and_preserve_shape_contract(self):
        x = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)
        config = AugmentConfig(probability=1, speed_probability=0, noise_probability=1)
        first = augment_audio(x, 16000, np.random.default_rng(9), config)
        second = augment_audio(x, 16000, np.random.default_rng(9), config)
        np.testing.assert_array_equal(first, second)
        features = np.ones((50, 40), dtype=np.float32)
        masked = mask_features(features, np.random.default_rng(5), config)
        self.assertEqual(masked.shape, features.shape)
        self.assertTrue(np.any(masked == 0))


class TextAndDataTests(unittest.TestCase):
    def test_ctc_repetitions_keep_blank_separation(self):
        a, b = encode("ab")
        self.assertEqual(greedy_decode([a, a, 0, a, b, b, 0]), "aab")
        self.assertEqual(minimum_ctc_steps(encode("llama")), 6)

    def test_spanish_accents_and_explicit_number_policy(self):
        self.assertEqual(normalize_text("¡El NIÑO pidió café!"), "el niño pidió café")
        with self.assertRaises(ValueError):
            normalize_text("tengo 23 años")

    def test_error_rates_use_corpus_denominators(self):
        rates = error_rates(["mi casa", "hola"], ["mi taza", ""])
        self.assertAlmostEqual(rates["wer"], 2 / 3)
        self.assertEqual(error_rates(["hola"], ["hola"])["cer"], 0)

    def test_blocks_speaker_and_file_leakage(self):
        a = Entry(Path("a.wav"), "hola", "persona1")
        b = Entry(Path("b.wav"), "adiós", "persona1")
        with self.assertRaisesRegex(ValueError, "hablantes"):
            audit_partitions({"train": [a], "dev": [b]})
        with self.assertRaisesRegex(ValueError, "archivos"):
            audit_partitions({"train": [a], "dev": [a]})

    def test_common_voice_import_reports_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            for split in ("train", "dev", "test"):
                (root / "clips" / f"{split}.wav").touch()
                with (root / f"{split}.tsv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, delimiter="\t")
                    writer.writerow(["path", "sentence", "client_id"])
                    writer.writerow([f"{split}.wav", "tengo 2", split])
                    writer.writerow([f"{split}.wav", "hola", split])
            report = prepare_common_voice(root, root / "manifests")
            self.assertEqual(len(report["rechazos"]), 3)
            self.assertEqual(len(read_manifest(root / "manifests" / "train.csv")), 1)

    def test_common_voice_import_accepts_separate_tsv_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clips = root / "audio" / "clips"
            metadata = root / "metadata"
            clips.mkdir(parents=True)
            metadata.mkdir()
            split_files = {}
            for split in ("train", "dev", "test"):
                (clips / f"{split}.wav").touch()
                tsv = metadata / f"{split}.tsv"
                split_files[split] = tsv
                with tsv.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, delimiter="\t")
                    writer.writerow(["path", "sentence", "client_id", "accents"])
                    writer.writerow([f"{split}.wav", "¡Hola!", split, "México"])
            report = prepare_common_voice(None, root / "manifests", split_files=split_files, clips=clips)
            self.assertEqual(report["train"]["grabaciones"], 1)
            imported = read_manifest(root / "manifests" / "train.csv")[0]
            self.assertEqual((imported.text, imported.accent), ("hola", "México"))

    def test_common_voice_import_requires_audio_for_separate_tsv_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_files = {}
            for split in ("train", "dev", "test"):
                tsv = root / f"{split}.tsv"
                tsv.write_text("path\tsentence\tclient_id\na.wav\thola\tpersona\n", encoding="utf-8")
                split_files[split] = tsv
            with self.assertRaisesRegex(ValueError, "No existe la carpeta de audio"):
                prepare_common_voice(None, root / "manifests", split_files=split_files, clips=root / "clips")

    def test_shared_cache_reports_unusable_recordings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(8000) / 16000
            write_wav(root / "voz.wav", 0.5 * np.sin(2 * np.pi * 300 * t))
            write_wav(root / "silencio.wav", np.zeros(8000))
            with (root / "train.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["audio", "text", "speaker"])
                writer.writerow(["voz.wav", "hola", "uno"])
                writer.writerow(["silencio.wav", "casa", "dos"])
            for workers, cache in ((1, root / "cache_1"), (2, root / "cache_2")):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = cache_features([root / "train.csv"], cache, workers=workers)
                summary = report["manifiestos"][str((root / "train.csv").resolve())]
                self.assertEqual((summary["grabaciones"], summary["excluidas"]), (2, 1))
                usable = read_manifest(summary["utilizables"])
                self.assertEqual([entry.text for entry in usable], ["hola"])
                self.assertTrue(cache_path(usable[0], FeatureConfig(), cache).exists())
                self.assertEqual(SpeechDataset(usable, FeatureConfig(), cache)[0][2], "hola")
                for path in (summary["utilizables"], summary["excluidos"]):
                    Path(path).unlink()

    def test_prefix_beam_search_ngram_and_word_timestamps(self):
        a, space, b = encode("a b")
        classes = len(" abcdefghijklmnñopqrstuvwxyzáéíóúü") + 1
        path = [0, a, 0, space, 0, b, 0]
        probabilities = np.full((len(path), classes), -12.0)
        for frame, token in enumerate(path):
            probabilities[frame, token] = -0.01
        result = prefix_beam_search(probabilities, beam_width=4)
        self.assertEqual(result[0]["texto"], "a b")
        words = forced_align_words(probabilities, "a b")
        self.assertEqual([item["texto"] for item in words], ["a", "b"])
        model = NGramLanguageModel.train(["a b", "a b", "a casa"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lm.json"
            model.save(path)
            restored = NGramLanguageModel.load(path)
            self.assertGreater(restored.score("a b", final=True), restored.score("b a", final=True))

    def test_kneser_ney_is_a_distribution_and_loads_from_add_k_counts(self):
        texts = ["el río cruza la ciudad", "la ciudad es grande", "el río es largo", "de norte a sur"]
        kneser = NGramLanguageModel.train(texts, smoothing="kneser-ney")
        add_k = NGramLanguageModel.train(texts)
        vocabulary = sorted(kneser.vocabulary)
        for model in (kneser, add_k):
            for context in (["el"], ["ciudad"], ["inexistente"]):  # vistos y no visto
                total = sum(math.exp(model._word_score(context, word)) for word in vocabulary)
                self.assertAlmostEqual(total, 1.0, places=9)
        # Kneser-Ney prefiere la continuación vista y castiga menos que add-k a una palabra rara.
        self.assertGreater(kneser._word_score(["la"], "ciudad"), kneser._word_score(["la"], "río"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lm.json"
            add_k.save(path)
            converted = NGramLanguageModel.load(path, smoothing="kneser-ney")
            self.assertAlmostEqual(converted.score("el río es grande", final=True),
                                   kneser.score("el río es grande", final=True), places=12)
        # El bigrama general coincide con la fórmula cerrada de Kneser-Ney interpolado.
        followers = sum(1 for (previous, _) in kneser.counts if previous == "la")
        predecessors = sum(1 for (_, word) in kneser.counts if word == "ciudad")
        expected = ((kneser.counts[("la", "ciudad")] - 0.75) / kneser.context_counts[("la",)]
                    + 0.75 * followers / kneser.context_counts[("la",)] * predecessors / (len(kneser.counts) + 1))
        self.assertAlmostEqual(math.exp(kneser._word_score(["la"], "ciudad")), expected, places=12)
        with self.assertRaises(ValueError):
            NGramLanguageModel.train(texts, order=1, smoothing="kneser-ney")

    def test_kneser_ney_trigram_is_a_distribution(self):
        texts = ["el río cruza la ciudad", "la ciudad es grande", "el río es largo", "el río cruza el valle"]
        model = NGramLanguageModel.train(texts, order=3, smoothing="kneser-ney")
        vocabulary = sorted(model.vocabulary)
        for context in (["el", "río"], ["la", "ciudad"], ["nada", "río"], ["nada", "nada"]):
            total = sum(math.exp(model._word_score(context, word)) for word in vocabulary)
            self.assertAlmostEqual(total, 1.0, places=9)
        # El trigrama distingue lo que el bigrama mezcla: tras "río cruza" sigue "la" o "el".
        self.assertGreater(model._word_score(["río", "cruza"], "la"), model._word_score(["río", "cruza"], "ciudad"))

    def test_mexican_phonetic_key_and_homophone_correction(self):
        same = [("vaca", "baca"), ("hola", "ola"), ("casa", "kasa"), ("cena", "sena"), ("gente", "jente"),
                ("llave", "yabe"), ("corrieron", "corieron"), ("río", "rio"), ("hoy", "oi"), ("queso", "keso")]
        for left, right in same:
            self.assertEqual(mexican_phonetic_key(left), mexican_phonetic_key(right), (left, right))
        for left, right in (("guerra", "jerra"), ("chico", "ico"), ("pero", "peso")):
            self.assertNotEqual(mexican_phonetic_key(left), mexican_phonetic_key(right), (left, right))
        model = NGramLanguageModel.train(["debido a la lluvia", "la casa de la vaca", "hola a todos"],
                                         smoothing="kneser-ney")
        self.assertEqual(model.correct_homophones("devido a la yuvia"), "debido a la lluvia")
        self.assertEqual(model.correct_homophones("ola a todos xyz"), "hola a todos xyz")  # xyz no tiene homófono
        self.assertEqual(model.correct_homophones("la vaca"), "la vaca")  # palabras reales no se tocan

    def test_word_bonus_and_parallel_decoding(self):
        a, space, b = encode("a b")
        classes = len(" abcdefghijklmnñopqrstuvwxyzáéíóúü") + 1
        probabilities = np.full((3, classes), -12.0)
        probabilities[0, a], probabilities[2, b] = -0.01, -0.01
        probabilities[1, 0], probabilities[1, space] = -0.6, -0.8  # el espacio es algo menos probable
        self.assertEqual(prefix_beam_search(probabilities, beam_width=4)[0]["texto"], "ab")
        self.assertEqual(prefix_beam_search(probabilities, beam_width=4, word_bonus=1.0)[0]["texto"], "a b")
        # Con un haz de 1, el espacio se decide en un solo paso: el premio debe llegar junto con la palabra
        # terminada. Si se premiara la palabra a medias, "a" (sin espacio) empataría y ganaría "ab".
        self.assertEqual(prefix_beam_search(probabilities, beam_width=1, word_bonus=1.0)[0]["texto"], "a b")
        # Penalización de prefijos: "k..." no inicia ninguna palabra del vocabulario.
        c, k, a2, s = (encode(letter)[0] for letter in "ckas")
        casa = np.full((4, classes), -12.0)
        casa[0, c], casa[0, k] = -0.8, -0.6
        casa[1, a2], casa[2, s], casa[3, a2] = -0.01, -0.01, -0.01
        vocabulary_model = NGramLanguageModel.train(["la casa"], smoothing="kneser-ney")
        options = dict(beam_width=1, language_model=vocabulary_model, lm_weight=0.01)
        self.assertEqual(prefix_beam_search(casa, **options)[0]["texto"], "kasa")
        self.assertEqual(prefix_beam_search(casa, **options, prefix_penalty=1.0)[0]["texto"], "casa")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lm.json"
            NGramLanguageModel.train(["a b", "a casa"]).save(path)
            arrays = [probabilities, probabilities[::-1].copy(), probabilities]
            with DecoderPool(str(path), "kneser-ney", workers=1) as pool:
                sequential = pool.decode(arrays, 4, 0.2, 1.0)
            with DecoderPool(str(path), "kneser-ney", workers=2) as pool:
                self.assertEqual(pool.decode(arrays, 4, 0.2, 1.0), sequential)


class NetworkTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "No hay GPU CUDA")
    def test_cuda_training_step_with_default_architecture(self):
        model = CRNN().cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        previous = model.conv1.weight.detach().clone()
        probabilities, lengths = model(torch.randn(2, 61, 40, device="cuda"), torch.tensor([61, 49]))
        targets = torch.tensor(encode("hola") + encode("casa"), device="cuda")
        loss = torch.nn.CTCLoss()(probabilities, targets, lengths, torch.tensor([4, 4]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        self.assertFalse(torch.equal(previous, model.conv1.weight))

    def test_padding_does_not_change_valid_predictions(self):
        torch.manual_seed(1)
        model = CRNN(ModelConfig(hidden_size=8, conv_channels=4, dropout=0)).eval()
        short = torch.randn(1, 17, 40)
        single, _ = model(short, torch.tensor([17]))
        batch = torch.randn(2, 38, 40)
        batch[0, :17] = short[0]
        mixed, lengths = model(batch, torch.tensor([17, 38]))
        self.assertEqual(lengths.tolist(), [9, 19])
        torch.testing.assert_close(single[:, 0], mixed[:9, 0], atol=2e-6, rtol=1e-5)

    def test_ctc_reaches_both_convolution_and_recurrent_weights(self):
        model = CRNN(ModelConfig(hidden_size=8, conv_channels=4))
        predictions, lengths = model(torch.randn(2, 31, 40), torch.tensor([31, 25]))
        loss = torch.nn.CTCLoss()(predictions, torch.tensor(encode("hola") + encode("sol")), lengths, torch.tensor([4, 3]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in (model.conv1.weight, model.recurrent.weight_ih_l0):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)

    def test_training_checkpoint_reload_and_transcription(self):
        # Señales sintéticas: verifica infraestructura, NO precisión del español.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(6400) / 16000
            for split in ("train", "dev"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["audio", "text", "speaker"])
                    for i, letter in enumerate(("a", "e")):
                        filename = f"{split}{i}.wav"
                        write_wav(root / filename, 0.5 * np.sin(2 * np.pi * (300 + 200 * i) * t))
                        writer.writerow([filename, letter, f"synthetic-{split}-{i}"])
            with contextlib.redirect_stdout(io.StringIO()):
                result = train(root / "train.csv", root / "dev.csv", root / "run", epochs=1,
                               batch_size=2, hidden_size=8, device_name="cpu")
            checkpoint = result["checkpoint"]
            model, config, _ = load_model(checkpoint, "cpu")
            self.assertEqual(config.sample_rate, 16000)
            self.assertEqual(model.config.hidden_size, 8)
            result = transcribe(checkpoint, root / "dev0.wav", "cpu")
            self.assertIn("texto", result)
            self.assertIn(result["estado"], ("hipótesis del modelo", "voz rechazada por baja confianza"))
            self.assertTrue(result["segmentos"])
            self.assertIn("confianza", result)
            # Ajuste del decodificador: greedy + beam + 2 suavizados x 1 peso x 2 premios.
            NGramLanguageModel.train(["a", "e", "a e"]).save(root / "lm.json")
            with contextlib.redirect_stdout(io.StringIO()):
                tuned = tune_decoder(checkpoint, root / "dev.csv", root / "lm.json", root / "ajuste.json",
                                     clips=2, lm_weights=(0.1,), word_bonuses=(0.0, 1.0),
                                     beam_width=4, workers=1, device_name="cpu")
            report = json.loads((root / "ajuste.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["resultados"]), 6)
            self.assertIn(tuned["mejor"], report["resultados"])
            with self.assertRaises(ValueError):
                tune_decoder(checkpoint, root / "dev.csv", root / "lm.json", root / "ajuste.json", clips=2)

    def test_cosine_learning_rate_decays_and_survives_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(6400) / 16000
            for split in ("train", "dev"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["audio", "text", "speaker"])
                    for i, letter in enumerate(("a", "e")):
                        write_wav(root / f"{split}{i}.wav", 0.5 * np.sin(2 * np.pi * (300 + 200 * i) * t))
                        writer.writerow([f"{split}{i}.wav", letter, f"synthetic-{split}-{i}"])
            options = dict(batch_size=2, hidden_size=8, device_name="cpu", learning_rate=0.01, lr_schedule="cosine")

            def rates(run):
                return [json.loads(line)["learning_rate"] for line in (run / "history.jsonl").read_text().splitlines()]

            with contextlib.redirect_stdout(io.StringIO()):
                train(root / "train.csv", root / "dev.csv", root / "seguida", epochs=3, **options)
                # Corte simulado: la evaluación de la época 3 falla, después de guardar last.pt de la época 2.
                original, calls = train.__globals__["evaluate"], []

                def failing_evaluate(*args, **kwargs):
                    calls.append(1)
                    if len(calls) == 3:
                        raise RuntimeError("corte simulado")
                    return original(*args, **kwargs)

                with mock.patch.dict(train.__globals__, {"evaluate": failing_evaluate}):
                    with self.assertRaises(RuntimeError):
                        train(root / "train.csv", root / "dev.csv", root / "cortada", epochs=3, **options)
                for changed in ({"lr_schedule": "constant"}, {"epochs": 4}):  # la curva no puede cambiar
                    with self.assertRaises(ValueError):
                        train(root / "train.csv", root / "dev.csv", root / "cortada", resume=True,
                              **{"epochs": 3, **options, **changed})
                train(root / "train.csv", root / "dev.csv", root / "cortada", epochs=3, resume=True, **options)
            self.assertIn("scheduler", torch.load(root / "cortada" / "last.pt", weights_only=True))
            continuous = rates(root / "seguida")
            self.assertEqual(continuous[0], 0.01)
            self.assertTrue(continuous[0] > continuous[1] > continuous[2] >= 0.01 * 0.05)
            self.assertEqual(rates(root / "cortada"), continuous)

    def test_resume_continues_interrupted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(6400) / 16000
            for split in ("train", "dev"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["audio", "text", "speaker"])
                    for i, letter in enumerate(("a", "e")):
                        write_wav(root / f"{split}{i}.wav", 0.5 * np.sin(2 * np.pi * (300 + 200 * i) * t))
                        writer.writerow([f"{split}{i}.wav", letter, f"synthetic-{split}-{i}"])
            options = dict(batch_size=2, hidden_size=8, device_name="cpu")
            run = root / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                train(root / "train.csv", root / "dev.csv", run, epochs=1, **options)
                with self.assertRaises(ValueError):  # carpeta ocupada sin --resume
                    train(root / "train.csv", root / "dev.csv", run, epochs=2, **options)
                with self.assertRaises(ValueError):  # parámetros distintos a los originales
                    train(root / "train.csv", root / "dev.csv", run, epochs=2, resume=True,
                          batch_size=1, hidden_size=8, device_name="cpu")
                train(root / "train.csv", root / "dev.csv", run, epochs=2, resume=True, **options)
                best_epoch = torch.load(run / "best.pt", weights_only=True)["epoch"]
                warm = root / "warm"
                train(root / "train.csv", root / "dev.csv", warm, epochs=1,
                      init_checkpoint=run / "best.pt", **options)
                warm_config = json.loads((warm / "config.json").read_text(encoding="utf-8"))
                self.assertTrue(warm_config["pretrained_weights"])
                self.assertEqual(warm_config["initial_checkpoint"]["path"], str((run / "best.pt").resolve()))
                self.assertEqual(torch.load(warm / "best.pt", weights_only=True)["epoch"], 1)
                (run / "last.pt").unlink()  # corridas viejas: solo best.pt, sin optimizador
                train(root / "train.csv", root / "dev.csv", run, epochs=3, resume=True, **options)
            epochs = [json.loads(line)["epoch"] for line in (run / "history.jsonl").read_text().splitlines()]
            self.assertEqual(epochs, [1, 2] + list(range(best_epoch + 1, 4)))
            resumes = json.loads((run / "config.json").read_text(encoding="utf-8"))["reanudaciones"]
            self.assertEqual([r["optimizador"] for r in resumes], ["restaurado", "nuevo"])
            self.assertEqual(torch.load(run / "last.pt", weights_only=True)["epoch"], 3)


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


if __name__ == "__main__":
    unittest.main()
