"""Interfaz sencilla: grabar o abrir un audio en español o inglés, verlo traducido y oírlo con la voz clonada.

Ejecutar desde la raíz del proyecto: python interfaz.py
Transcribe con Whisper. El idioma se detecta solo entre español e inglés, o se fija con el selector.
La grabación se corta sola tras 1.5 s de silencio, o antes si das clic en Detener.
Con «Responder en» se elige el idioma de la respuesta: el mismo, español, inglés o los dos (Opus-MT traduce).
Con la casilla «Repetir con voz clonada», el texto se dice con la voz de quien habló (Chatterbox, en su
propio entorno: requirements_voz.txt). La voz sale del registro de esa persona o, si no tiene, de la frase.
"""
from datetime import datetime
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk

from asr_es import traductor, voz
from asr_es.whisper import IDIOMAS

CARPETA = Path(__file__).resolve().parent
GRABACIONES = CARPETA / "grabaciones"
VOCES = CARPETA / "voces"
VOZ_GENERADA = CARPETA / "voz_generada"
SILENCIO = 1.5
LISTO = "Listo. Da clic en Grabar para otra frase."
CANCELADO = "Grabación cancelada. Da clic en Grabar para otra frase."
OPCIONES = {"Automático": "auto", "Español": "es", "English": "en"}
RESPUESTAS = {"Mismo": "mismo", "Español": "es", "English": "en", "Los dos": "ambos"}
# Medido el 2026-11-23: la única grabación en español que se tomó como inglés tenía 0.63; las otras 23, 0.91 o más.
DUDOSO = 0.80
# Con Chatterbox en la tarjeta (6 GB), Whisper ahí también la llena y la voz tarda 3 veces más:
# medido el 2026-11-22, pico de 5978 de 6144 MB. Por eso, si hay voz clonada, Whisper va en el procesador.
WHISPER_DISPOSITIVO = "cpu" if voz.disponible() else "auto"


def describir(resultado):
    """Pasa el resultado de la transcripción a (texto para la caja, mensaje de estado)."""
    if resultado.get("texto"):
        return resultado["texto"], LISTO
    if resultado.get("estado") == "sin habla":
        return "", "No se escuchó voz. Habla más cerca del micrófono y vuelve a intentarlo."
    return "", "No se entendió la frase. Habla claro y a ritmo normal, y vuelve a intentarlo."


def confianza(resultado):
    """Idioma reconocido y qué tan segura estuvo la red (0 a 1) de lo que escribió."""
    if not resultado.get("texto"):
        return ""
    texto = f"Confianza: {resultado.get('confianza', 0):.2f}"
    idioma = resultado.get("idioma")
    return f"Idioma: {IDIOMAS[idioma]} · {texto}" if idioma in IDIOMAS else texto


def idioma_dudoso(resultado):
    """Aviso si el idioma se detectó con poca seguridad: la traducción saldría al revés. Fijo, no hay probabilidad."""
    seguridad = resultado.get("prob_idioma")
    if not resultado.get("texto") or seguridad is None or seguridad >= DUDOSO:
        return ""
    return "Idioma dudoso: fíjalo en «Hablas en»"


def componer(textos):
    """El texto de la caja: solo el original, o el original y su traducción con el nombre de cada idioma."""
    if len(textos) == 1:
        return next(iter(textos.values()))
    return "\n".join(f"{IDIOMAS[idioma].capitalize()}: {texto}" for idioma, texto in textos.items())


def responder_frase(avisos, servicio, resultado, frase, modo="mismo"):
    """Traduce lo que haga falta y lo dice con la voz clonada. Sin `servicio`, solo traduce.

    Corre en el hilo de trabajo y solo manda avisos. El texto original ya está en la caja: si algo falla, se queda.
    """
    if not resultado.get("texto"):
        return
    original = resultado["idioma"]
    textos, pedidos = {original: resultado["texto"]}, traductor.destinos(original, modo)
    for otro in (idioma for idioma in pedidos if idioma != original):
        avisos.put(("traduciendo", "Traduciendo..."))
        try:
            textos[otro] = traductor.traducir(resultado["texto"], original, otro)
        except Exception as error:
            avisos.put(("traduccion_error", f"No se pudo traducir: {error}"))
        else:
            avisos.put(("traduccion", componer(textos)))
    if servicio is None:
        return
    for idioma in (idioma for idioma in pedidos if idioma in textos):
        avisos.put(("generando", "Generando tu voz..."))
        try:
            salida = VOZ_GENERADA / f"voz_{datetime.now():%Y%m%d_%H%M%S}_{idioma}.wav"
            info = voz.decir(servicio, textos[idioma], idioma, frase, salida, VOCES)
        except Exception as error:
            avisos.put(("voz_error", f"No se pudo generar la voz: {error}"))
            continue
        info["idioma"] = idioma
        avisos.put(("voz", info))


def etiqueta_voz(info):
    """Qué voz se usó para repetir el texto."""
    if not info:
        return ""
    return f"Voz: {info['voz']} (registro)" if info.get("origen") == "registro" else "Voz: la frase grabada"


def estado_respuesta(hay_traductor):
    return ("Responder en:", "normal") if hay_traductor else ("Responder en (traductor no instalado):", "disabled")


def estado_casilla(hay_voz):
    return ("Repetir con voz clonada", "normal") if hay_voz else ("Repetir con voz clonada (no instalada)", "disabled")


def _sonando():
    try:
        import sounddevice as sd
        return bool(sd.get_stream().active)
    except Exception:  # Todavía no se ha reproducido nada.
        return False


def _parar():
    try:
        import sounddevice as sd
        sd.stop()
    except Exception:
        pass


class ColaAudio:
    """Reproduce un audio a la vez: con «Los dos», el segundo espera a que termine el primero."""

    def __init__(self, tocar, sonando=_sonando, parar=_parar):
        self.tocar, self.sonando, self.parar, self.pendientes = tocar, sonando, parar, []

    def agregar(self, ruta):
        self.pendientes.append(ruta)

    def avanzar(self):
        if self.pendientes and not self.sonando():
            self.tocar(self.pendientes.pop(0))

    def vaciar(self):
        self.pendientes.clear()
        self.parar()


class Ventana:
    def __init__(self, raiz):
        self.raiz, self.avisos, self.detener = raiz, queue.Queue(), threading.Event()
        self.cancelado = threading.Event()  # Con Cancelar, lo grabado se borra en vez de transcribirse.
        self.hay_voz, self.hay_traductor = voz.disponible(), traductor.disponible()
        self.audios, self.fallos, self.base = {}, [], ""  # Último audio por idioma; errores y etiqueta de la frase.
        self.cola = ColaAudio(self.reproducir)
        self.servicio = voz.ServicioVoz() if self.hay_voz else None
        raiz.title("Transcriptor de voz")
        escala = raiz.winfo_fpixels("1i") / 96  # 1.5 con la escala de Windows al 150 %.
        raiz.geometry(f"{round(720 * escala)}x{round(620 * escala)}")
        raiz.minsize(round(600 * escala), round(480 * escala))
        raiz.configure(bg="white")
        tk.Label(raiz, text="Transcriptor de voz", bg="white", fg="#1f2937",
                 font=("Segoe UI", 18, "bold")).pack(pady=(24, 4))
        self.estado = tk.Label(raiz, text="Cargando el modelo, espera un momento...", bg="white", fg="#6b7280",
                               font=("Segoe UI", 11))
        self.estado.pack()
        botones = tk.Frame(raiz, bg="white")
        botones.pack(pady=(18, 10))
        self.boton = tk.Button(botones, text="Cargando...", state="disabled", command=self.clic,
                               font=("Segoe UI", 14, "bold"), width=14, relief="flat", cursor="hand2",
                               bg="#2563eb", fg="white", activebackground="#1d4ed8", activeforeground="white",
                               disabledforeground="#e5e7eb")
        self.boton.pack(side="left", ipady=8, padx=(0, 12))
        # Solo se ve mientras se graba: corta el micrófono y tira la grabación sin transcribirla.
        self.boton_cancelar = tk.Button(botones, text="✕  Cancelar", command=self.cancelar_grabacion,
                                        font=("Segoe UI", 14, "bold"), width=12, relief="flat", cursor="hand2",
                                        bg="#fef2f2", fg="#dc2626", activebackground="#fee2e2",
                                        activeforeground="#b91c1c")
        claro = dict(font=("Segoe UI", 14, "bold"), relief="flat", cursor="hand2", bg="#eff6ff", fg="#2563eb",
                     activebackground="#dbeafe", activeforeground="#1d4ed8", disabledforeground="#93c5fd")
        self.abrir = tk.Button(botones, text="Abrir audio", state="disabled", command=self.elegir_audio, width=12, **claro)
        self.abrir.pack(side="left", ipady=8, padx=(0, 12))
        self.registro = tk.Button(botones, text="Registrar mi voz", state="disabled", command=self.registrar,
                                  width=15, **claro)
        self.registro.pack(side="left", ipady=8)
        self.idioma, self.modo = tk.StringVar(value="auto"), tk.StringVar(value="mismo")
        self.opciones = self.fila_opciones("Hablas en:", OPCIONES, self.idioma)
        texto_respuesta, estado = estado_respuesta(self.hay_traductor)
        self.respuestas = self.fila_opciones(texto_respuesta, RESPUESTAS, self.modo, estado)
        texto_casilla, estado = estado_casilla(self.hay_voz)
        self.repetir = tk.BooleanVar(value=self.hay_voz)
        self.casilla = tk.Checkbutton(raiz, text=texto_casilla, variable=self.repetir, state=estado, bg="white",
                                      fg="#374151", activebackground="white", font=("Segoe UI", 11), cursor="hand2",
                                      highlightthickness=0)
        self.casilla.pack(pady=(0, 12))
        self.caja = tk.Text(raiz, wrap="word", height=6, font=("Segoe UI", 16), relief="solid", borderwidth=1,
                            padx=14, pady=12, fg="#111827", highlightthickness=0)
        abajo = tk.Frame(raiz, bg="white")
        abajo.pack(side="bottom", fill="x", padx=28, pady=(6, 16))
        self.seguridad = tk.Label(abajo, text="", bg="white", fg="#6b7280", font=("Segoe UI", 11), anchor="w",
                                  justify="left")
        self.seguridad.pack(side="bottom", fill="x", pady=(6, 0))
        self.seguridad.bind("<Configure>", lambda e: self.seguridad.configure(wraplength=e.width))
        self.escuchar = {}
        for idioma, nombre in (("es", "Español"), ("en", "English")):
            boton = tk.Button(abajo, text=f"▶  {nombre}", state="disabled", font=("Segoe UI", 11, "bold"),
                              command=lambda i=idioma: self.escuchar_idioma(i), relief="flat", cursor="hand2",
                              bg="#eff6ff", fg="#2563eb", activebackground="#dbeafe", activeforeground="#1d4ed8",
                              disabledforeground="#93c5fd", padx=10)
            boton.pack(side="left", padx=(0, 8))
            self.escuchar[idioma] = boton
        self.caja.pack(fill="both", expand=True, padx=28)
        self.caja.configure(state="disabled")
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.trabajar(self.cargar_modelo)
        if self.hay_voz:
            # libera=False: acaba antes que Whisper y activaría Grabar antes de tiempo.
            self.trabajar(self.cargar_voz, libera=False)  # Chatterbox tarda en cargar: se adelanta mientras carga Whisper.
        raiz.after(100, self.revisar_avisos)

    def fila_opciones(self, titulo, opciones, variable, estado="normal"):
        fila = tk.Frame(self.raiz, bg="white")
        fila.pack(pady=(0, 6))
        tk.Label(fila, text=titulo, bg="white", fg="#6b7280", font=("Segoe UI", 11)).pack(side="left", padx=(0, 8))
        botones = []
        for nombre, codigo in opciones.items():
            boton = tk.Radiobutton(fila, text=nombre, value=codigo, variable=variable, state=estado,
                                   command=lambda: self.pintar(botones, variable), indicatoron=0,
                                   font=("Segoe UI", 11), width=10, pady=4, relief="flat", bd=0, cursor="hand2",
                                   highlightthickness=0)
            boton.pack(side="left", padx=2)
            botones.append(boton)
        self.pintar(botones, variable)
        return botones

    def trabajar(self, tarea, libera=True):
        """El modelo y el micrófono van en otro hilo para que la ventana no se congele.

        Con `libera`, al terminar (bien o mal) se vuelven a activar los botones.
        """
        def correr():
            try:
                tarea()
            except Exception as error:  # Sin micrófono, sin modelo, etc.: se muestra en la ventana.
                self.avisos.put(("error", f"Error: {error}"))
            finally:
                if libera:
                    self.avisos.put(("terminado", None))
        threading.Thread(target=correr, daemon=True).start()

    def cargar_modelo(self):
        from asr_es.whisper import load_whisper
        load_whisper(WHISPER_DISPOSITIVO)
        self.avisos.put(("listo", "Da clic en Grabar y di una frase en español o en inglés."))
        if self.hay_traductor:
            self.trabajar(self.cargar_traductor, libera=False)

    def cargar_traductor(self):
        try:
            traductor.preparar()
        except Exception:  # Si de verdad no carga, se avisa al traducir.
            pass

    def cargar_voz(self):
        try:
            self.servicio.arrancar()
        except Exception as error:  # La transcripción sigue funcionando sin la voz.
            self.avisos.put(("sin_voz", f"La voz clonada no arrancó: {error}"))

    def grabar_y_transcribir(self, idioma="auto", repetir=False, modo="mismo"):
        from asr_es.audio import record_until_silence
        from asr_es.whisper import transcribe_whisper
        archivo = GRABACIONES / f"voz_{datetime.now():%Y%m%d_%H%M%S}.wav"
        record_until_silence(archivo, SILENCIO, stop=self.detener.is_set)
        if self.cancelado.is_set():
            archivo.unlink(missing_ok=True)
            self.avisos.put(("cancelado", CANCELADO))
            return
        self.avisos.put(("transcribiendo", "Transcribiendo..."))
        resultado = transcribe_whisper(archivo, idioma=idioma, device_name=WHISPER_DISPOSITIVO)
        self.avisos.put(("resultado", resultado))
        responder_frase(self.avisos, self.servicio if repetir else None, resultado, str(archivo), modo)

    def transcribir_archivo(self, archivo, idioma="auto", repetir=False, modo="mismo"):
        """Transcribe un audio ya grabado (por ejemplo, los de muestra para la exposición)."""
        from asr_es.audio import read_audio
        from asr_es.whisper import transcribe_whisper
        try:
            read_audio(archivo)  # Revisar el formato primero, para dar un mensaje claro si no se puede leer.
        except (ValueError, RuntimeError) as error:
            raise ValueError(f"No se pudo leer {Path(archivo).name}. Usa un audio WAV, MP3, FLAC u OGG.") from error
        resultado = transcribe_whisper(archivo, idioma=idioma, device_name=WHISPER_DISPOSITIVO)
        self.avisos.put(("resultado", resultado))
        responder_frase(self.avisos, self.servicio if repetir else None, resultado, archivo, modo)

    def quiere_voz(self):
        """Se lee en el hilo principal: Tk solo se toca desde ahí."""
        return bool(self.hay_voz and self.repetir.get())

    def detener_audio(self):
        """Calla lo que suena y cancela lo que espera."""
        self.cola.vaciar()

    def reproducir(self, ruta):
        try:
            import sounddevice as sd
            from asr_es.audio import read_audio
            muestras, rate = read_audio(ruta)
            sd.play(muestras, rate)  # Sin esperar: la ventana sigue respondiendo mientras suena.
        except Exception as error:
            self.estado.configure(text=f"No se pudo reproducir la voz: {error}")

    def escuchar_idioma(self, idioma):
        if idioma in self.audios:
            self.detener_audio()
            self.cola.agregar(self.audios[idioma])

    def registrar(self):
        from tkinter import messagebox, simpledialog
        nombre = simpledialog.askstring("Registrar mi voz", "¿Cómo te llamas?", parent=self.raiz)
        if nombre is None:
            return
        limpio = voz.nombre_valido(nombre)
        if not limpio:
            messagebox.showwarning("Registrar mi voz", "Usa de 1 a 30 letras, números, espacios o guiones.",
                                   parent=self.raiz)
            return
        if (VOCES / f"{limpio}.wav").exists() and not messagebox.askyesno(
                "Registrar mi voz", f"Ya hay una voz registrada como {limpio}. ¿La reemplazo?", parent=self.raiz):
            return
        self.detener_audio()
        self.detener.clear()
        self.cancelado.clear()
        self.limpiar()
        self.mostrar(f"{voz.AVISO_PERMISO}\n\nLee en voz alta:\n\n{voz.PARRAFO}")
        self.modo_grabando(f"Grabando tu voz... lee el párrafo. Se detiene tras {voz.REGISTRO_SILENCIO:g} s de silencio.")
        self.trabajar(lambda: self.grabar_registro(limpio))

    def grabar_registro(self, nombre):
        from asr_es.audio import record_until_silence
        VOCES.mkdir(exist_ok=True)
        grabado = VOCES / f"_nuevo_{datetime.now():%Y%m%d_%H%M%S}.wav"
        try:
            record_until_silence(grabado, voz.REGISTRO_SILENCIO, max_seconds=voz.REGISTRO_MAXIMO,
                                 stop=self.detener.is_set)
        except Exception:
            grabado.unlink(missing_ok=True)
            raise
        if self.cancelado.is_set():  # El registro anterior, si había, se queda igual.
            grabado.unlink(missing_ok=True)
            self.avisos.put(("cancelado", CANCELADO))
            return
        voz.guardar_registro(grabado, VOCES, nombre)
        self.avisos.put(("registrado", f"Voz de {nombre} registrada. Ya se usará cuando hable."))

    def pintar(self, opciones, variable):
        """La opción elegida va en azul; Tk no cambia el color del texto de un Radiobutton por sí solo."""
        for opcion in opciones:
            elegida = opcion["value"] == variable.get()
            opcion.configure(bg="#2563eb" if elegida else "#f3f4f6", fg="white" if elegida else "#374151",
                             selectcolor="#2563eb", activebackground="#1d4ed8" if elegida else "#e5e7eb",
                             activeforeground="white" if elegida else "#374151")

    def selector(self, estado):
        for opcion in self.opciones:
            opcion.configure(state=estado)
        for opcion in self.respuestas:
            opcion.configure(state=estado if self.hay_traductor else "disabled")
        self.casilla.configure(state=estado if self.hay_voz else "disabled")

    def elegir_audio(self):
        from tkinter import filedialog
        archivo = filedialog.askopenfilename(
            parent=self.raiz, title="Elige un audio para transcribir",
            initialdir=GRABACIONES if GRABACIONES.is_dir() else CARPETA,
            filetypes=[("Audio (WAV, MP3, FLAC, OGG)", "*.wav *.mp3 *.flac *.ogg"), ("Todos los archivos", "*.*")])
        if not archivo:
            return
        self.detener_audio()
        self.limpiar()
        self.ocupado(f"Transcribiendo {Path(archivo).name}...")
        # Se leen aquí: Tk solo se toca desde el hilo principal.
        idioma, repetir, modo = self.idioma.get(), self.quiere_voz(), self.modo.get()
        self.trabajar(lambda: self.transcribir_archivo(archivo, idioma, repetir, modo))

    def limpiar(self):
        """Vacía la caja, la confianza y los audios para no confundir la frase anterior con la nueva."""
        self.mostrar("")
        self.seguridad.configure(text="")
        self.audios, self.fallos, self.base = {}, [], ""
        self.activar_escuchar(False)

    def activar_escuchar(self, libre=True):
        for idioma, boton in self.escuchar.items():
            boton.configure(state="normal" if libre and idioma in self.audios else "disabled")

    def mostrar(self, texto):
        self.caja.configure(state="normal")
        self.caja.delete("1.0", "end")
        self.caja.insert("1.0", texto)
        self.caja.configure(state="disabled")

    def ocupado(self, mensaje, boton="Transcribiendo..."):
        self.boton_cancelar.pack_forget()
        self.boton.configure(text=boton, state="disabled", bg="#9ca3af")
        self.abrir.configure(state="disabled")
        self.registro.configure(state="disabled")
        self.activar_escuchar(False)
        self.selector("disabled")
        self.estado.configure(text=mensaje)

    def modo_grabando(self, mensaje):
        self.abrir.configure(state="disabled")
        self.registro.configure(state="disabled")
        self.selector("disabled")
        self.boton.configure(text="■  Detener", bg="#dc2626", activebackground="#b91c1c")
        self.boton_cancelar.pack(side="left", ipady=8, padx=(0, 12), after=self.boton)
        self.estado.configure(text=mensaje)

    def cancelar_grabacion(self):
        """Corta el micrófono como Detener, pero la grabación se borra: no se transcribe ni se genera voz."""
        self.cancelado.set()
        self.detener.set()

    def clic(self):
        if self.boton["text"] == "■  Detener":
            self.detener.set()
            return
        self.detener_audio()  # Si la voz clonada sigue sonando, el micrófono la grabaría.
        self.detener.clear()
        self.cancelado.clear()
        self.limpiar()
        self.modo_grabando(f"Escuchando... habla ahora. Se detiene sola tras {SILENCIO:g} s de silencio.")
        idioma, repetir, modo = self.idioma.get(), self.quiere_voz(), self.modo.get()
        self.trabajar(lambda: self.grabar_y_transcribir(idioma, repetir, modo))

    def revisar_avisos(self):
        while not self.avisos.empty():
            self.atender_aviso(*self.avisos.get())
        self.cola.avanzar()
        self.raiz.after(100, self.revisar_avisos)

    def atender_aviso(self, tipo, dato):
        if tipo in ("transcribiendo", "traduciendo", "generando"):
            nombres = {"traduciendo": "Traduciendo...", "generando": "Generando..."}
            self.ocupado(dato, nombres.get(tipo, "Transcribiendo..."))
        elif tipo == "terminado":
            self.liberar()
        elif tipo == "sin_voz":
            self.hay_voz = False
            self.repetir.set(False)
            self.casilla.configure(text=estado_casilla(False)[0], state="disabled")
            self.estado.configure(text=dato)
        elif tipo == "resultado":
            self.base = " · ".join(t for t in (confianza(dato), idioma_dudoso(dato)) if t)
            self.seguridad.configure(text=self.base)
            texto, mensaje = describir(dato)
            self.mostrar(texto)
            self.estado.configure(text=mensaje)
        elif tipo == "traduccion":
            self.mostrar(dato)
            self.estado.configure(text=LISTO)
        elif tipo == "voz":
            self.audios[dato["idioma"]] = dato["salida"]
            self.seguridad.configure(text=" · ".join(t for t in (self.base, etiqueta_voz(dato)) if t))
            self.cola.agregar(dato["salida"])
            self.estado.configure(text=LISTO)
        elif tipo in ("error", "traduccion_error", "voz_error"):
            self.fallos.append(dato)
            self.estado.configure(text=dato)
        else:  # listo, registrado, cancelado
            if tipo in ("registrado", "cancelado"):
                self.mostrar("")
            self.estado.configure(text=dato)

    def liberar(self):
        """El trabajo terminó: vuelven los botones. Los errores se quedan a la vista aunque otro idioma saliera bien."""
        self.boton_cancelar.pack_forget()
        self.boton.configure(text="●  Grabar", state="normal", bg="#2563eb", activebackground="#1d4ed8")
        self.abrir.configure(state="normal")
        self.registro.configure(state="normal")
        self.activar_escuchar()
        self.selector("normal")
        if self.fallos:
            self.estado.configure(text=" · ".join(self.fallos))

    def cerrar(self):
        self.detener.set()
        self.detener_audio()
        if self.servicio is not None:
            self.servicio.cerrar()
        self.raiz.destroy()


def main():
    os.chdir(CARPETA)
    if sys.stdout is None:  # Abierta con doble clic (pythonw): no hay consola donde escribir.
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    try:  # Letra nítida en pantallas con escala de Windows al 125 % o 150 %.
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    raiz = tk.Tk()
    Ventana(raiz)
    raiz.mainloop()


if __name__ == "__main__":
    main()
