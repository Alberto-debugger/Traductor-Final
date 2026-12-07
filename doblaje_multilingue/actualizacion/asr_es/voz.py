"""Voz clonada: el texto transcrito, o su traducción, se dice con la voz de quien habló.

Chatterbox corre en su propio entorno (venvs\\voz_clonada) como un proceso aparte
(actualizacion/voz_clonada/servicio.py); este módulo lo arranca, le manda pedidos y elige la muestra de voz:
el registro de quien habla si se le parece lo suficiente, o si no, la misma frase.
"""
from collections import deque
import json
import os
import re
from pathlib import Path
import subprocess
import threading

SERVICIO = Path(__file__).resolve().parents[1] / "voz_clonada" / "servicio.py"
PYTHON_VOZ = Path(r"C:\Users\monte\venvs\voz_clonada\Scripts\python.exe")
# Dos grabaciones reales de la misma persona dieron 0.83; la voz integrada del modelo (otra persona), 0.59.
UMBRAL = 0.75
# cfg_weight de Chatterbox: en 0 no arrastra el acento de la muestra (la versión 3, elegida de oído).
CFG = {"en": 0.0, "es": 0.5}


PARRAFO = ("Hoy estoy grabando mi voz para el proyecto de doblaje de la escuela. Ayer caminé por el parque, "
           "compré pan y café, y vi a un niño jugar con su perro junto a la fuente. ¿Sabías que el viento del "
           "norte llega frío en diciembre? Quiero que esta voz suene clara, tranquila y natural.")
AVISO_PERMISO = "Registra solo tu propia voz o la de alguien que te dio permiso."
REGISTRO_SILENCIO = 3.0   # Más que en una frase normal, para no cortar entre oraciones del párrafo.
REGISTRO_MAXIMO = 45.0
MINIMO_VOZ = 10.0


def nombre_valido(texto):
    """El nombre limpio (letras, números, espacios y guiones; 1 a 30 caracteres) o None si no sirve."""
    nombre = " ".join(str(texto).split())
    if not 1 <= len(nombre) <= 30 or not re.fullmatch(r"(?:[^\W_]|[- ])+", nombre) or not re.search(r"[^\W_]", nombre):
        return None
    return nombre


def segundos_de_voz(archivo):
    """Segundos con voz según el detector propio (vad.py)."""
    from .audio import read_audio
    from .features import resample
    from .vad import detect_speech
    audio, rate = read_audio(archivo)
    segmentos, _ = detect_speech(resample(audio, rate, 16000), 16000)
    return sum(s.end_sample - s.start_sample for s in segmentos) / 16000


def guardar_registro(grabado, carpeta, nombre):
    """Guarda la lectura como `<carpeta>/<nombre>.wav` si tiene al menos 10 s de voz; si no, la borra."""
    grabado = Path(grabado)
    segundos = segundos_de_voz(grabado)
    if segundos < MINIMO_VOZ:
        grabado.unlink(missing_ok=True)
        raise ValueError(f"Lee el párrafo completo: se escucharon {segundos:.0f} s de voz y hacen falta "
                         f"{MINIMO_VOZ:.0f}.")
    destino = Path(carpeta) / f"{nombre}.wav"
    os.replace(grabado, destino)
    return destino


class ErrorVoz(RuntimeError):
    """El servicio de voz no pudo hacer lo que se le pidió."""


def python_voz():
    return Path(os.environ.get("VOZ_PYTHON", PYTHON_VOZ))


def disponible(python=None):
    """Hay voz clonada si existe el Python de su entorno (y el script del servicio)."""
    return Path(python or python_voz()).is_file() and SERVICIO.is_file()


def cfg_para(idioma):
    if idioma not in CFG:
        raise ValueError(f"Idioma no soportado para la voz: {idioma}. Usa es o en")
    return CFG[idioma]


def voces_registradas(carpeta):
    """Los registros (`<nombre>.wav`), por nombre. Los que empiezan con _ son grabaciones sin terminar."""
    return sorted((p for p in Path(carpeta).glob("*.wav") if not p.name.startswith("_")), key=lambda p: p.stem.lower())


def elegir_muestra(frase, voces, parecidos, umbral=UMBRAL):
    """Devuelve (muestra, nombre o None, "registro" o "frase"). En un empate gana la primera por nombre."""
    if voces and len(parecidos) == len(voces):
        orden = sorted(range(len(voces)), key=lambda i: Path(voces[i]).stem.lower())
        mejor = orden[0]
        for i in orden[1:]:
            if parecidos[i] > parecidos[mejor]:
                mejor = i
        if parecidos[mejor] >= umbral:
            return Path(voces[mejor]), Path(voces[mejor]).stem, "registro"
    return Path(frase), None, "frase"


def _ruta(ruta):
    return str(Path(ruta).resolve())


def decir(servicio, texto, idioma, frase, salida, carpeta_voces):
    """Genera `texto` con la voz de quien dijo `frase` y lo guarda en `salida`."""
    cfg = cfg_para(idioma)
    voces = voces_registradas(carpeta_voces)
    parecidos = []
    if voces:
        try:
            parecidos = servicio.pedir("parecido", audio=_ruta(frase), voces=[_ruta(v) for v in voces])["parecidos"]
        except ErrorVoz:  # Frase demasiado corta para comparar, por ejemplo: se clona con la frase misma.
            parecidos = []
    muestra, nombre, origen = elegir_muestra(frase, voces, parecidos)
    servicio.pedir("hablar", texto=texto, idioma=idioma, muestra=_ruta(muestra), salida=_ruta(salida), cfg_weight=cfg)
    return {"salida": _ruta(salida), "voz": nombre, "origen": origen}


class ServicioVoz:
    """El proceso de Chatterbox. Arranca la primera vez que se usa y, si se cae, vuelve a arrancar en el siguiente pedido."""

    def __init__(self, python=None, script=SERVICIO):
        self.python, self.script = Path(python or python_voz()), Path(script)
        self._proceso, self._lector, self._id = None, None, 0
        self._errores = deque(maxlen=20)
        self._candado = threading.Lock()

    def arrancar(self):
        with self._candado:
            self._arrancar()

    def _vivo(self):
        return self._proceso is not None and self._proceso.poll() is None

    def _arrancar(self):
        if self._vivo():
            return
        self._errores.clear()
        entorno = dict(os.environ, PYTHONIOENCODING="utf-8")
        proceso = subprocess.Popen(
            [str(self.python), "-u", str(self.script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=entorno,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # Chatterbox llena stderr con barras de progreso: si nadie lo lee, el proceso se bloquea.
        self._lector = threading.Thread(target=self._leer_errores, args=(proceso.stderr,), daemon=True)
        self._lector.start()
        self._proceso = proceso
        linea = proceso.stdout.readline()
        if not linea:
            raise self._murio("El servicio de voz no arrancó")
        if not json.loads(linea).get("listo"):
            raise ErrorVoz(f"El servicio de voz respondió algo inesperado al arrancar: {linea.strip()[:200]}")

    def _leer_errores(self, flujo):
        for linea in flujo:
            linea = linea.strip()
            if linea:
                self._errores.append(linea[-300:])

    def _murio(self, mensaje):
        proceso, self._proceso = self._proceso, None
        if proceso is not None:
            try:
                proceso.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proceso.kill()
        if self._lector is not None:
            self._lector.join(timeout=2)
        if proceso is not None:
            _cerrar_flujos(proceso)
        ultimas = " | ".join(list(self._errores)[-3:])
        return ErrorVoz(f"{mensaje}: {ultimas}" if ultimas else mensaje)

    def pedir(self, accion, **campos):
        """Manda un pedido y espera su respuesta. Un error del servicio se lanza como ErrorVoz."""
        with self._candado:
            self._arrancar()
            self._id += 1
            try:
                self._proceso.stdin.write(json.dumps({"id": self._id, "accion": accion, **campos}, ensure_ascii=True) + "\n")
                self._proceso.stdin.flush()
                linea = self._proceso.stdout.readline()
            except OSError:
                linea = ""
            if not linea:
                raise self._murio("El servicio de voz se cerró")
            respuesta = json.loads(linea)
            if not respuesta.get("ok"):
                raise ErrorVoz(respuesta.get("error", "error desconocido"))
            return respuesta

    def cerrar(self):
        proceso, self._proceso = self._proceso, None
        if proceso is None:
            return
        try:
            proceso.stdin.close()
            proceso.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proceso.kill()
            proceso.wait()
        finally:
            _cerrar_flujos(proceso)


def _cerrar_flujos(proceso):
    for flujo in (proceso.stdin, proceso.stdout, proceso.stderr):
        try:
            flujo.close()
        except (OSError, ValueError):
            pass
