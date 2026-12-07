"""Ejecutar desde la raíz: python -m asr_es --help."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from .audio import read_audio, record, record_until_silence
from .features import FeatureConfig, extract_features


def main():
    parser = argparse.ArgumentParser(description="Reconocedor de español con wav2vec2 y clasificador de vocales")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("diagnose", help="Mostrar equipo, PyTorch y GPU")
    capture = commands.add_parser("record", help="Grabar audio; requiere acción explícita del usuario")
    capture.add_argument("output")
    capture.add_argument("--seconds", type=float,
                         help="Duración fija (5 s si no se indica); con --until-silence es el máximo (30 s si no se indica)")
    capture.add_argument("--until-silence", type=float, metavar="SEGUNDOS",
                         help="Cortar solo cuando, después de hablar, pasen estos segundos sin voz")
    analyze = commands.add_parser("analyze", help="Calcular características propias; NO transcribe")
    analyze.add_argument("audio")
    analyze.add_argument("--output", help="Guardar características en un archivo .npz nuevo")
    recognition = commands.add_parser("transcribe", help="Transcribir una grabación con wav2vec2")
    recognition.add_argument("audio")
    recognition.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    recognition.add_argument("--min-confidence", type=float, default=0.15)
    recognition.add_argument("--max-segment-seconds", type=float, default=25.0)
    recognition.add_argument("--overlap-seconds", type=float, default=0.4)
    vowel_training = commands.add_parser("vowels-train", help="Etapa 1: entrenar el clasificador de vocales con el dataset italiano")
    vowel_training.add_argument("--italian", required=True, help="Carpeta italian_parkinson del dataset")
    vowel_training.add_argument("--group", default="22 Elderly Healthy Control")
    vowel_training.add_argument("--output", required=True, help="Archivo .npz del modelo")
    vowel_testing = commands.add_parser("vowels-evaluate", help="Medir el clasificador de vocales con otras grabaciones")
    vowel_testing.add_argument("--model", required=True)
    vowel_source = vowel_testing.add_mutually_exclusive_group(required=True)
    vowel_source.add_argument("--folder", help="Carpeta con subcarpetas a/ e/ i/ o/ u/ (ignora copias _pitch/_speed)")
    vowel_source.add_argument("--italian", help="Carpeta italian_parkinson; el grupo se elige con --group")
    vowel_testing.add_argument("--group", default="28 People with Parkinson's disease")
    vowel_prediction = commands.add_parser("vowels-predict", help="Reconocer la vocal de un audio o del micrófono")
    vowel_prediction.add_argument("audio", nargs="?", help="Audio a reconocer; con --record, dónde guardar la grabación")
    vowel_prediction.add_argument("--model", required=True)
    vowel_prediction.add_argument("--record", type=float, metavar="SEGUNDOS", help="Grabar del micrófono antes de reconocer")
    args = parser.parse_args()
    if args.command == "diagnose":
        import torch
        result = {"python": sys.version.split()[0], "numpy": np.__version__, "torch": str(torch.__version__),
                  "cuda": torch.cuda.is_available()}
        if result["cuda"]:
            properties = torch.cuda.get_device_properties(0)
            result.update(gpu=properties.name, gpu_memory_gib=round(properties.total_memory / 1024**3, 1))
    elif args.command == "record":
        if args.until_silence is not None:
            result = record_until_silence(args.output, args.until_silence, max_seconds=args.seconds or 30)
        else:
            result = record(args.output, args.seconds or 5)
    elif args.command == "analyze":
        if args.output and (Path(args.output).exists() or Path(args.output).suffix != ".npz"):
            raise ValueError("Usa una ruta .npz nueva")
        audio, rate = read_audio(args.audio)
        if len(audio) / rate > 30:
            raise ValueError("Analiza segmentos de hasta 30 segundos")
        config = FeatureConfig()
        features = extract_features(audio, rate, config)
        result = {"archivo": str(Path(args.audio).resolve()), "frecuencia_original": rate,
                  "segundos": len(audio) / rate, "ventanas": len(features), "bandas_mel": features.shape[1],
                  "valores_finitos": bool(np.isfinite(features).all()),
                  "rms": float(np.sqrt(np.mean(audio**2))), "config": asdict(config),
                  "estado": "Procesamiento acústico; no se ha realizado transcripción"}
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output, features=features, metadata=json.dumps(result, ensure_ascii=False))
    elif args.command == "transcribe":
        from .vad import VADConfig
        from .wav2vec import transcribe_wav2vec
        vad = VADConfig(max_segment_seconds=args.max_segment_seconds, overlap_seconds=args.overlap_seconds)
        result = transcribe_wav2vec(args.audio, args.device, args.min_confidence, vad)
    elif args.command == "vowels-train":
        from .vowels import VowelClassifier, cross_validate_by_speaker, load_italian
        recordings = load_italian(args.italian, args.group)
        validation = cross_validate_by_speaker(recordings)
        VowelClassifier.fit(recordings).save(args.output)
        result = {"modelo": str(Path(args.output).resolve()), "grabaciones": len(recordings),
                  "validacion_hablante_nuevo": validation}
    elif args.command == "vowels-evaluate":
        from .vowels import VowelClassifier, evaluate, load_folder, load_italian
        recordings = load_folder(args.folder) if args.folder else load_italian(args.italian, args.group)
        result = evaluate(VowelClassifier.load(args.model), recordings)
    else:
        from .vowels import VOWELS, VowelClassifier, vowel_windows
        if args.record:
            from datetime import datetime
            args.audio = args.audio or f"grabaciones/vocal_{datetime.now():%Y%m%d_%H%M%S}.wav"
            record(args.audio, args.record)
        elif not args.audio:
            raise ValueError("Indica un audio o usa --record SEGUNDOS")
        samples, rate = read_audio(args.audio)
        vowel, probabilities = VowelClassifier.load(args.model).predict(vowel_windows(samples, rate))
        result = {"archivo": str(Path(args.audio).resolve()), "vocal": vowel,
                  "probabilidades": {v: round(float(p), 3) for v, p in zip(VOWELS, probabilities)}}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
