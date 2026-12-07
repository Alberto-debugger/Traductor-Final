# Interfaz gráfica: recorrido del micrófono a la transcripción

Fecha: 2026-11-08. Estado: diseño aprobado por partes en la conversación; falta la revisión de este documento.

Referencia visual aprobada: `2026-11-08-interfaz-grafica-mockup.html` (versión 4 del mockup, en esta misma carpeta). Sus datos son de ejemplo.

## 1. Objetivo

Sustituir el uso por terminal (`probar_voz.ps1`, `python -m asr_es transcribe`) con una ventana que muestre, con los datos reales de una grabación, cada etapa del camino que sigue la voz hasta convertirse en texto.

**Uso principal:** exponer en clase, con la laptop conectada al proyector. Alberto avanza etapa por etapa mientras explica.

**Criterio de éxito:** abrir la app con doble clic, grabar una frase, escucharla y recorrer las 8 etapas con los datos de esa grabación hasta llegar al texto, sin tocar la terminal y sin internet.

## 2. Alcance

**Entra:**
- Grabar del micrófono (hasta 30 s) o abrir un WAV guardado.
- Recorrido manual por las 8 etapas, con datos reales y el tiempo real de cálculo de cada una.
- Escuchar la grabación en la etapa 1.
- Mapa de atención eligiendo capa y cabeza.

**No entra:**
- Clasificador de vocales.
- Traducción.
- Audios de más de 30 s.
- Espectrograma, porque wav2vec2 no lo usa.
- Avance automático.
- Tema oscuro.
- Modelo de lenguaje KenLM.

**No cambia:** `python -m asr_es` con todos sus comandos y las 18 pruebas actuales.

## 3. Pantalla

Fondo blanco, un solo color de acento azul (`#2563eb`) y rojo solo para umbrales y la posición actual.

**Barra lateral izquierda (240 px):**
- El título "Voz a texto", sin subtítulo.
- Botón **● Grabar**, que pasa a **■ Detener** mientras graba.
- Botón **Abrir grabación**.
- Lista **ETAPAS** con las 8 etapas. Las anteriores a la actual llevan ✓, la actual va resaltada en azul y las posteriores, en gris. Un clic lleva directo a esa etapa.
- Al pie, el estado del modelo: "Cargando modelo…", "Modelo listo · GPU" o "Modelo listo · CPU".

**Centro:**
- "Etapa N de 8" con barra de progreso.
- Título, una línea de explicación y una tarjeta con una sola gráfica y sus números debajo.
- Botones **← Atrás**, **⏸ Pausa** y **Siguiente →**. En la etapa 1 se agrega **🔊 Escuchar**, que mientras suena cambia a **⏹ Detener audio**. Al cambiar de etapa, el audio se detiene.
- A la derecha, el tiempo real de cálculo de esa etapa.
- El centro tiene su propia barra de desplazamiento, que aparece si el contenido no cabe.

**Teclado:** flecha derecha o espacio para avanzar, flecha izquierda para regresar. Así funciona también con un presentador de diapositivas.

**Pausa** detiene las animaciones de las etapas 1, 7 y 8. No hay avance automático.

**Antes de la primera grabación,** el centro muestra una invitación a grabar o abrir una grabación, y las etapas aparecen desactivadas.

**Escala de Windows:** todos los `canvas` guardan su alto lógico aparte y lo multiplican por `devicePixelRatio`. Esto evita el error del mockup, donde a 150 % la gráfica se dibujaba con 420 px de alto en un espacio de 280 y se cortaba.

## 4. Las 8 etapas

| # | Etapa | Gráfica | Números que se muestran | Origen de los datos |
|---|---|---|---|---|
| 1 | Micrófono | Onda completa; al escuchar, la parte ya oída en azul y una línea roja de posición | duración, muestras, frecuencia original | WAV leído con `read_audio` |
| 2 | Remuestreo | Acercamiento de 2 ms: puntos originales en gris y remuestreados en azul | frecuencias, puntos antes y después | `features.resample` |
| 3 | Detector de voz | Energía en dB cada 10 ms, umbral punteado y tramos con voz sombreados | piso de ruido, umbral, % de cuadros con voz | `vad.detect_speech` |
| 4 | Normalización | Onda antes y después | media y desviación antes y después | Valores que el procesador entrega al modelo |
| 5 | Convolucionales | Barras de longitud por capa y mapa de calor de la salida | longitud tras cada una de las 7 capas, vectores × 512 | Salida real del extractor convolucional |
| 6 | Transformer | 24 capas; para cada capa, cuánto cambia cada vector; mapa de atención con selector de capa (1–24) y cabeza (1–16) | capas, cabezas, dimensión 1024 | Salidas reales de cada capa |
| 7 | CTC | Matriz símbolo × tiempo, recorrida columna por columna, con el colapso debajo | 41 símbolos, vectores, cadena cruda → texto | Probabilidades reales (softmax de los logits) |
| 8 | Texto | El texto aparece letra por letra, con barra de confianza | confianza y estado | Mismo resultado que `transcribe` |

**Detalles por etapa:**
- **Etapa 2:** el acercamiento se centra en el cuadro de 10 ms con más energía, para que se vea voz y no silencio.
- **Etapa 5:** el mapa de calor promedia los 512 canales en grupos de 8 (64 filas), y la pantalla lo dice. Las longitudes se calculan con los núcleos (10, 3, 3, 3, 3, 2, 2) y saltos (5, 2, 2, 2, 2, 2, 2) del modelo, y se comprueban contra la forma real de la salida.
- **Etapa 6, cambio por capa:** se mide como 1 − coseno entre `hidden_states[l+1]` y `hidden_states[l]`, para cada vector. Es una matriz de 24 × vectores. En este modelo, `hidden_states[24]` ya trae aplicada la `layer_norm` final del codificador, así que el cambio de la capa 24 incluye esa normalización, y la pantalla lo indica.
- **Etapa 6, atención:** si hay más de 300 vectores, la matriz se reduce por promedio de bloques a 300 × 300, y la pantalla lo indica.
- **Etapa 7:** solo se muestran como filas los símbolos que ganan en al menos un vector, más ε (`<pad>`) y `|` (espacio). La pantalla indica cuántos de los 41 se omitieron.
- **Sin voz:** si el detector no encuentra voz, las etapas 4 a 8 quedan desactivadas y la etapa 3 lo explica: "No se encontró voz; el modelo no se ejecutó". Es el mismo comportamiento que `transcribe`.

## 5. Arquitectura

**Ventana:** pywebview, que abre una ventana de Windows con el motor de Edge (WebView2, incluido en Windows 11). JavaScript llama métodos de Python con `window.pywebview.api.<método>()`. No hay servidor ni puertos.

**Archivos nuevos:**

| Archivo | Responsabilidad |
|---|---|
| `actualizacion/asr_es/recorrido.py` | `recorrer(ruta, dispositivo)`: corre el flujo sobre un WAV y devuelve un diccionario listo para JSON con los datos y tiempos de cada etapa. `reducir_onda(x, puntos)` hace la reducción mínimo/máximo. `colapsar_ctc(ids, vacio)` aplica la regla de CTC. No sabe nada de la ventana. |
| `actualizacion/asr_es/interfaz.py` | Clase `Api` expuesta a JavaScript, grabación con `sounddevice.InputStream`, carga del modelo en un hilo y función `abrir()` que crea la ventana. |
| `actualizacion/asr_es/web/index.html`, `app.js`, `estilos.css` | La página. Solo dibuja lo que recibe; no calcula nada del flujo. Sin librerías externas. |
| `asr_es/recorrido.py`, `asr_es/interfaz.py` | Fachadas, igual que los demás módulos. |
| `actualizacion/tests_asr/test_interfaz.py` y su fachada en `tests_asr/` | Pruebas nuevas (sección 7). |
| `crear_acceso_directo.ps1` | Crea `Voz a texto.lnk` en el escritorio, apuntando a `pythonw.exe -m asr_es interfaz` con la raíz del proyecto como carpeta de trabajo. Se guarda en UTF-8 con BOM. Es personal: no se sube. |

**Cambios en archivos existentes:**
- **`wav2vec.py`:** se separa la carga en `load_model(device)` (con caché), que devuelve procesador, modelo y dispositivo. `load_recognizer` y la nueva `inspect_wav2vec(samples, device)` usan la misma función interna de pasada. Así, el texto y la confianza de ambas salen del mismo cálculo por construcción. `inspect_wav2vec` usa `output_hidden_states=True` y un *hook* en el extractor convolucional, en una sola pasada. `attention_map(hidden, layer, head)` calcula softmax(QKᵀ/√d) con la `layer_norm`, `q_proj` y `k_proj` de esa capa sobre su entrada.
- **`__main__.py`:** comando nuevo `interfaz`.
- **`requirements_asr.txt`:** se agrega `pywebview`, con la versión que se instale fijada por rango.

**API de Python hacia la página:**

| Método | Devuelve |
|---|---|
| `estado()` | `{modelo: "cargando"\|"listo"\|"error", dispositivo, mensaje}` |
| `iniciar_grabacion()` | `{ok}`; se detiene sola a los 30 s |
| `onda_en_vivo()` | último segundo reducido a 400 puntos y segundos transcurridos; la página lo pide cada 50 ms |
| `detener_grabacion()` | guarda `grabaciones\voz_AAAAMMDD_HHMMSS.wav` y devuelve el recorrido |
| `abrir_grabacion()` | selector de archivos de Windows (WAV); devuelve el recorrido o `{cancelado}` |
| `atencion(capa, cabeza)` | matriz de atención de la última grabación analizada |

**El recorrido incluye** el WAV original en base64 para reproducirlo con `<audio>`. Con 30 s a 48 kHz y 16 bits son unos 2.9 MB.

**Memoria:** de la última grabación se guardan en Python las salidas de las 25 capas, en la precisión del modelo, para calcular la atención al pedirla. Para 30 s son unos 77 MB en fp16. Los mapas de atención nunca se guardan todos: serían cerca de 1.7 GB.

**Hilos:** la carga del modelo y el análisis corren fuera del hilo de la ventana. Mientras se calcula, la página desactiva Grabar, Abrir y las etapas.

## 6. Errores

| Caso | Comportamiento |
|---|---|
| No hay micrófono o `sounddevice` falla | Aviso en la ventana; Abrir grabación sigue disponible |
| Modelo sin descargar y sin internet | Aviso: la primera vez necesita internet para bajar 1.2 GB |
| No hay CUDA | Se usa CPU y la barra lateral dice "CPU" |
| Sin voz | Ver sección 4 |
| Confianza < 0.15 | El texto se muestra marcado "rechazado por baja confianza", igual que `transcribe` |
| Archivo > 30 s, vacío, dañado o no WAV | Aviso con la causa; la app sigue abierta |
| Excepción inesperada en Python | Se muestra el mensaje en la ventana y se escribe en `runs_asr\interfaz.log` |

## 7. Pruebas

**Automáticas** (unittest, como las actuales, sin descargar nada salvo la última):
1. **Modelo miniatura:** con `Wav2Vec2ForCTC(Wav2Vec2Config(...))`, de 2 capas, pesos al azar y la misma arquitectura (`do_stable_layer_norm=True`), se verifica que:
   - los logits de `inspect_wav2vec` son iguales a los de una pasada normal;
   - `attention_map` coincide con las atenciones de la librería en modo `eager`;
   - el número de vectores coincide con el calculado por capa.
2. **Longitudes con los tamaños reales:** 38 400 muestras dan 119 vectores.
3. **Colapso CTC:** `hh_o_ll_aa` da `hola`; ε entre letras iguales separa (`l_l` da `ll`); coincide con el decodificador del procesador.
4. **Reducción de la onda:** conserva el máximo y el mínimo globales, y respeta el número de puntos pedido.
5. **Mismo resultado que `transcribe`:** con un reconocedor simulado, como en las pruebas actuales, `recorrer` y `transcribe_wav2vec` coinciden en texto, confianza y estado, en tres casos: normal, sin voz y rechazo por baja confianza.
6. **Límites:** un archivo de 31 s se rechaza con un mensaje claro.
7. **Con el modelo real,** solo si `ASR_PRUEBA_MODELO=1`: el texto de `recorrer` es igual al de `transcribe_wav2vec` en un clip de `dev_limpio.csv`.

Las 18 pruebas actuales deben seguir pasando.

**Revisión manual** (lo visual no tiene prueba automática):
- [ ] Abre con doble clic, sin consola, y muestra "Cargando modelo…" hasta "Modelo listo · GPU".
- [ ] Grabar muestra la onda en vivo; Detener guarda el WAV y arranca el recorrido.
- [ ] Escuchar suena completo, y la línea roja va sincronizada con el audio.
- [ ] Las 8 etapas se ven completas a 150 % de escala y a 1024×768.
- [ ] Flechas, espacio y presentador de diapositivas avanzan y regresan.
- [ ] Una grabación en silencio se detiene en la etapa 3 con el aviso.
- [ ] El selector de capa y cabeza cambia el mapa de atención.
- [ ] Sin internet, la app abre y transcribe.

## 8. Riesgos y alternativas

- **pywebview necesita `pythonnet` en Windows,** y hay que confirmar que instala y abre en Python 3.12 con `uv`. Es lo primero que se prueba en el plan. Si falla, la alternativa es abrir la misma página en Edge en modo aplicación (`msedge --app=...`) con un servidor local mínimo, y el resto del diseño no cambia.
- **El tiempo real de cada etapa** se mide con `time.perf_counter`, sincronizando CUDA antes de leerlo, para no medir solo el lanzamiento de la operación.

## 9. GitHub

No se sube nada salvo que Alberto lo pida. Si lo pide, se siguen las reglas de `CONTEXTO_SESION.md`. Quedan fuera este documento, el mockup, `.superpowers/`, `crear_acceso_directo.ps1`, el acceso directo y las grabaciones.
