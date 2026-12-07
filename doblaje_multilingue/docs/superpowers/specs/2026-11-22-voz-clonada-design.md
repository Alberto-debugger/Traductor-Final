# Voz clonada: la ventana repite el texto con la voz de quien habló (diseño)

Fecha: 2026-11-22. El flujo se aprobó en la conversación; falta aprobar este documento.

## Para qué

Es el siguiente paso hacia el doblaje. Después de transcribir, una voz clonada dice **el mismo texto, en el
mismo idioma** en que se habló. Si un mexicano habla en inglés, se le debe escuchar a él hablando un inglés
fluido.

**Cómo se ve que salió bien:** quien escuche el audio reconoce el timbre de la persona, y la voz suena fluida,
no a robot.

## Metas

- Casilla **☑ Repetir con voz clonada**. Si está marcada, el audio suena solo al terminar la transcripción.
  Funciona igual con **Grabar** y con **Abrir audio**.
- Botón **▶ Escuchar otra vez**, que repite el último audio generado.
- Botón **Registrar mi voz**: guarda una lectura de unos 20 s con un nombre. Pueden registrarse varias personas.
- Muestra de voz (opción C): **el registro de quien habla, si existe; si no, la frase recién dicha**.
- Bajo la caja, junto a la confianza, se indica qué voz se usó: «Voz: Alberto (registro)» o «Voz: la frase grabada».

## Fuera de alcance

- Traducir. La voz dice exactamente el texto transcrito.
- Sincronizar labios o ajustar la duración al audio original.
- La carpeta `comprimir final` no se toca.
- Ajustar la emoción o la velocidad con controles.

## Lo que no debe pasar

- Que suene a robot o con frases cortadas. Los textos largos se dicen frase por frase (ver *Textos largos*).
- Que la ventana se congele mientras se genera la voz. Todo corre en un hilo aparte, como hoy la transcripción.
- Que el micrófono grabe la propia voz clonada. Al dar clic en Grabar, la reproducción se detiene primero.
- Clonar voces sin permiso. La pantalla de registro pide registrar solo la voz propia o la de alguien que dio
  permiso. Se conserva la marca de agua inaudible que Chatterbox agrega a todo lo que genera.
- Que un error en la voz clonada impida ver el texto. El texto se muestra primero; si la voz falla, se avisa en
  la línea de estado y la ventana sigue funcionando.

## Qué respalda la decisión (prueba del 2026-11-21)

Se generó la misma frase con tu voz (muestra `grabaciones/voz_20261108_170208.wav`, 13.7 s en español) de
cuatro formas, y elegiste de oído la **3**. Para medir el parecido se usó el codificador de hablante de
Chatterbox (similitud coseno contra otra grabación tuya, `voz_20261015_151612.wav`):

| Audio | Parecido |
|---|---|
| Otra grabación real tuya | 0.831 |
| 1. Español clonado | 0.797–0.803 |
| **3. Inglés, ajuste de acento en 0 (elegida)** | **0.800**, tono medio 109 Hz (tu voz: 112 Hz) |
| 4. Inglés, voz nativa convertida a tu timbre | 0.776 |
| Voz integrada del modelo (otra persona) | 0.594 |

Whisper transcribió completas todas las frases generadas, salvo la 4, donde «Hello» salió como «How well».
En la tarjeta RTX 3060, generar toma unos 1.4 s por cada segundo de audio: unos 6 s de voz en 8 s.

**Límite de la medición:** solo hay una comparación entre dos grabaciones reales de la misma persona, y ninguna
entre dos personas reales, y las dos muestras duraban más de 10 s. Con frases de 2 o 3 s, el parecido es menos
estable. El umbral de 0.75 (ver *¿Quién está hablando?*) es provisional hasta medir con la voz
de un compañero.

## Enfoques considerados

- **A. Chatterbox en su propio entorno, como servicio aparte (elegido).** Chatterbox necesita torch 2.6 y
  numpy 1.26; el entorno del proyecto tiene torch 2.11 y numpy 2.5. Si van separados, no se rompe lo que ya
  funciona. El modelo se carga una sola vez y la ventana le manda pedidos.
- B. Instalar Chatterbox en el entorno del proyecto. Obligaría a bajar torch y numpy, con riesgo de romper
  Whisper y las pruebas. Se descartó.
- Servicio en la nube (ElevenLabs y similares). Suena muy bien, pero pide internet, cuenta y pago, y la voz sale
  de la computadora. Se descartó.

## Cómo funciona

```
interfaz.py ──(texto, idioma, frase grabada)──► asr_es/voz.py (cliente)
                                                   │  JSON por stdin/stdout
                                                   ▼
                    venvs\voz_clonada\python  actualizacion/voz_clonada/servicio.py
                                                   │  Chatterbox multilingüe en la GPU
                                                   ▼
                                     voz_generada/voz_AAAAMMDD_HHMMSS.wav ──► bocinas
```

### Entorno de la voz

- Carpeta `C:\Users\monte\venvs\voz_clonada`, con Python 3.11 y las versiones que funcionaron en la prueba:
  torch 2.6.0+cu124, torchaudio 2.6.0+cu124, chatterbox-tts 0.1.7, numpy 1.26.4 y setuptools<81. Sin
  setuptools<81 falta `pkg_resources` y la marca de agua no carga.
- Todo queda fijado en un archivo nuevo, `requirements_voz.txt`.
- La ruta del Python de este entorno se toma de la variable `VOZ_PYTHON`; si no existe, se usa la ruta de arriba.

### El servicio (`actualizacion/voz_clonada/servicio.py`)

- Corre con el Python del entorno de la voz. Arriba del archivo solo importa la biblioteca estándar; Chatterbox
  se importa al cargar el modelo. Así, las pruebas del entorno principal pueden importar y probar sus reglas.
- Al arrancar, carga `ChatterboxMultilingualTTS` en `cuda` (o `cpu` si no hay tarjeta) y escribe
  `{"listo": true, "dispositivo": "cuda"}`.
- Lee un pedido JSON por línea y responde una línea JSON con el mismo `id`. Lo que Chatterbox y sus barras de
  progreso imprimen se manda a stderr, para que stdout lleve solo respuestas.

| Pedido | Campos | Respuesta |
|---|---|---|
| `hablar` | `texto`, `idioma` (`es`/`en`), `muestra` (wav), `salida` (wav), `cfg_weight` | `{"ok": true, "salida": ..., "segundos": 6.1}` |
| `parecido` | `audio` (la frase), `voces` (lista de wav) | `{"ok": true, "parecidos": [0.81, 0.42]}` |
| cualquiera que falle | — | `{"ok": false, "error": "mensaje"}`; el servicio sigue vivo |

- **Muestra:** antes de usarla, se le quita el silencio del principio y del final (`librosa.effects.trim`,
  `top_db=35`, como en la prueba). Chatterbox solo usa los primeros segundos de la muestra, y no deben ser silencio.
- **Textos largos:** el texto se corta en fin de frase (`.`, `?` y `!`), pero las frases seguidas se juntan en
  pedazos de hasta **150 caracteres**. Una frase más larga se parte en comas o, si no hay, en espacios. Cada pedazo
  se genera por separado con la misma muestra, y los pedazos se unen con 0.25 s de silencio entre ellos.
  *(Cambio medido al implementar, 2026-11-22.)* La primera regla era una frase por pedazo, con un máximo de 250
  caracteres. Con ella, «Hello, how are you?» salió sola como «How? How are you?» y el parecido bajó de 0.80 a 0.75.
  Por otro lado, un texto de 203 caracteres de un solo bloque divagó: dio 27 s de audio para unos 13 s de texto.
- **Parecido:** se usa el codificador de hablante de Chatterbox (`tts.ve`), con similitud coseno entre la frase
  y cada voz. La huella de cada registro se guarda en memoria según ruta y fecha de modificación, para no
  recalcularla en cada frase.
- Se fija `torch.manual_seed(7)` en cada pedido, para que una misma frase suene igual si se repite.

### El cliente (`actualizacion/asr_es/voz.py`, con su fachada `asr_es/voz.py`)

- `ServicioVoz`: arranca el servicio la primera vez que se usa, espera la línea `listo` y manda pedidos uno a
  la vez, con un candado para que dos hilos no se mezclen. Si el proceso muere, lanza un error con las últimas
  líneas de stderr. `cerrar()` termina el proceso.
- `disponible()`: dice si existe el Python del entorno de la voz. Si no existe, la casilla aparece desactivada y
  dice «Voz clonada no instalada».
- Reglas puras, sin modelo, para poder probarlas:
  - `elegir_muestra(frase, voces, parecidos, umbral=0.75)` → `(muestra, nombre, origen)`. Toma la voz registrada
    de mayor parecido si llega al umbral; si dos empatan, la primera por nombre. Si ninguna llega, o no hay
    registros, usa la frase. Sin registros ni siquiera se pide el parecido.
  - `cfg_para(idioma_texto)` → `0.0` para inglés y `0.5` para español (ver abajo).
- `decir(texto, idioma, frase, salida)` junta todo: lista `voces/*.wav`, pide el parecido, elige la muestra,
  pide `hablar` y devuelve `{"salida", "voz", "origen"}`.

### El ajuste de acento (`cfg_weight`)

- **Inglés: siempre 0.** Es el ajuste de la versión 3, la que elegiste. Con el registro en español, evita
  arrastrar el acento. Si no hay registro y la muestra es la misma frase en inglés, también evita copiar el
  acento con que se habló, que es lo que pediste: «como si supiera hablar inglés fluido». En la prueba, este
  ajuste conservó el timbre (0.800, contra 0.797–0.803).
- **Español: 0.5**, el valor normal de Chatterbox, como en la versión 1.

Esto precisa la regla que acordamos en la conversación («0 cuando la muestra y el texto están en distinto
idioma»). Esa regla daba 0.5 a una frase en inglés clonada consigo misma, y copiaba el acento.

### ¿Quién está hablando?

Se compara la frase con cada voz de `voces/`. Si la de mayor parecido llega a **0.75** (dos grabaciones tuyas
dieron 0.83; la voz de otra «persona», 0.59), se usa ese registro, que es más largo y limpio. Si no, se clona con
la frase misma.

### Registrar mi voz

1. Pide un nombre (letras, números, espacios y guiones; de 1 a 30 caracteres). Si ya existe, pregunta si se
   reemplaza.
2. Muestra en la caja este párrafo para leer en voz alta, junto con el aviso de permiso:

   > Hoy estoy grabando mi voz para el proyecto de doblaje de la escuela. Ayer caminé
   > por el parque, compré pan y café, y vi a un niño jugar con su perro junto a la fuente. ¿Sabías que el
   > viento del norte llega frío en diciembre? Quiero que esta voz suene clara, tranquila y natural.

3. Graba con el mismo botón (Grabar se vuelve Detener). Se corta tras **3 s** de silencio, para no cortar entre
   frases, o con un clic, con 45 s como máximo.
4. Revisa con `detect_speech` que haya al menos **10 s de voz**. Si no, avisa «Lee el párrafo completo» y no
   guarda nada.
5. Guarda `voces/<nombre>.wav` y avisa «Voz de <nombre> registrada».

### Cambios en la ventana (`interfaz.py`)

```
[● Grabar] [Abrir audio] [Registrar mi voz]
Idioma: [Automático] [Español] [English]
☑ Repetir con voz clonada
┌ caja de texto ┐
[▶ Escuchar otra vez]     Idioma: inglés · Confianza: 0.75 · Voz: Alberto (registro)
```

- Al abrirse, si el entorno de la voz existe, el servicio empieza a cargar en otro hilo, junto con Whisper, para
  que esté listo en la primera frase.
- Cuando hay texto y la casilla está marcada, la ventana muestra el texto, cambia el estado a «Generando tu
  voz...», genera, reproduce con `sounddevice` sin bloquear y vuelve a «Listo».
- Grabar, Abrir audio y Registrar se desactivan mientras se genera, igual que mientras se transcribe.
- «Escuchar otra vez» está desactivado hasta que exista un audio generado. Si la frase siguiente no da texto,
  el botón vuelve a quedar desactivado, para no repetir una frase vieja.
- Al cerrar la ventana se termina el servicio.
- Carpetas nuevas: `voces/` (registros) y `voz_generada/` (audios generados). Se agregan al `.gitignore`, porque
  son grabaciones de voz.

## Memoria de la tarjeta

Whisper en float16 ocupa unos 1.6 GB, y la tarjeta tiene 6 GB. Lo primero que se hace al implementar es medir con
los dos modelos cargados y una frase larga. Si no caben, la ventana carga Whisper en el procesador (int8) cuando
la voz clonada está disponible. Esto hace más lenta la transcripción, pero no la rompe. La decisión se toma con
la medición.

## Pruebas

Las pruebas automáticas usan un servicio falso; no cargan modelos.

- Reglas: `elegir_muestra` (registro que llega al umbral, ninguno llega, sin registros, empate),
  `cfg_para`, la partición de frases (frases normales, frase larga con comas, texto sin puntuación) y la
  validación del nombre del registro.
- Protocolo: un script falso de servicio arrancado de verdad como proceso. Se prueban `listo`, pedido y
  respuesta, error del servicio como excepción, y proceso muerto como error claro.
- Servicio: la función que atiende pedidos, con un modelo falso. Se prueban la unión de pedazos con silencio y que
  un error no mate el ciclo.
- Ventana: con la casilla marcada, se pide la voz y la etiqueta dice qué voz se usó; sin la casilla, no se pide;
  Grabar detiene la reproducción; sin entorno de voz, la casilla queda desactivada; si la voz falla, el texto
  igual se muestra.
- Todas las pruebas existentes (41) siguen pasando.

Verificación con los modelos reales, al final:

- Generar en español y en inglés con tu grabación.
- Transcribir con Whisper lo generado, para confirmar que dice el texto completo.
- Medir el parecido con tu otra grabación (que no baje de 0.78).
- Medir la memoria de la tarjeta con los dos modelos.
- Abrir la ventana real con Abrir audio y la casilla marcada.

La prueba con micrófono la haces tú.

## Archivos

- Nuevos: `actualizacion/voz_clonada/servicio.py`, `actualizacion/asr_es/voz.py`, `asr_es/voz.py` (fachada),
  `actualizacion/tests_asr/test_voz.py` (con su fachada en `tests_asr/`) y `requirements_voz.txt`.
- Cambian: `interfaz.py` y `.gitignore`.
- Al terminar, se pueden borrar la carpeta de prueba `prueba_clonacion/` y el entorno temporal `ttsenv`. Antes se
  te pregunta.
