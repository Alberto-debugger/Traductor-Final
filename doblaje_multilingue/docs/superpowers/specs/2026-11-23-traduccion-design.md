# Traducción español ↔ inglés con voz clonada (diseño)

Fecha: 2026-11-23. El diseño se aprobó en la conversación; falta aprobar este documento.

## Para qué

Es la etapa 3 del doblaje. Quien usa la ventana habla en español o en inglés y elige en qué idioma le responde
su voz clonada: el mismo, español, inglés o los dos.

**Cómo se ve que salió bien:** al hablar en un idioma se escucha la misma idea en el otro, completa y con el
timbre de quien habló, sin internet.

## Metas

- Selector **Responder en: [Mismo] [Español] [English] [Los dos]**. Empieza en «Mismo», que se comporta como hoy.
- La caja muestra el texto original y la traducción, aunque la voz esté apagada o no instalada.
- Botones **▶ Español** y **▶ English** en lugar de «Escuchar otra vez».
- Funciona igual con Grabar y con Abrir audio, y sin usar más memoria de la tarjeta.

## Fuera de alcance

- Sincronizar labios o ajustar la duración al audio original.
- Otros idiomas, y mejorar la traducción del habla coloquial.
- Elegir otro ajuste de acento (`cfg_weight`): se conservan 0.0 en inglés y 0.5 en español.
- La carpeta `comprimir final`.

## Lo que no debe pasar

- Que un error al traducir o al generar la voz borre el texto original.
- Que se traduzca en la dirección equivocada sin avisar, porque el idioma se detectó mal.
- Que los dos audios suenen encimados.
- Que se reproduzca un audio enredado cuando se puede detectar.
- Que la ventana se congele. Todo corre en el hilo de trabajo, como hoy.

## Qué respalda la decisión (mediciones del 2026-11-23)

**Traductor.** Opus-MT en el procesador (Transformers, 4 haces): 9 frases, de 0.36 a 0.88 s cada una; cargar tarda
2.0 s (es→en) y 1.2 s (en→es). Las frases normales salieron bien. Fallas vistas: «No manches» → «No stains», «un
chorro de tráfico» → «a stream of traffic», y dos veces juntó dos oraciones con una coma.

**Voz.** 66 audios generados con muestras en español (dos frases; semillas 7, 1 y 2). «Enredado» es un error por
palabra mayor a 15 % al transcribirlo con Whisper. El parecido es contra otra grabación real de la misma persona.

| Idioma | Ajuste | Audios | Enredados | Parecido |
|---|---|---|---|---|
| Inglés | 0.0 (actual) | 12 | 1 | 0.792 |
| Inglés | 0.2 | 12 | 0 | 0.784 |
| Inglés | 0.3 | 12 | 0 | 0.783 |
| Inglés | 0.5 | 12 | 0 | 0.775 |
| Español | 0.0 | 6 | 0 | 0.780 |
| Español | 0.3 | 6 | 0 | 0.745 |
| Español | 0.5 (actual) | 6 | 0 | 0.753 |

El enredado (inglés, 0.0, semilla 7, muestra de 15.6 s) iba a **5.6** caracteres por segundo; los otros 65, de
**7.7** para arriba. La falla ya existe en el programa, sin traducción de por medio.

**Detector de idioma.** En 24 grabaciones, «Me gusta el penny del Carlos» se tomó como inglés con 0.628. Las otras
23 salieron en español con 0.9156 o más.

**Límites.**

- 1 de 12 contra 0 de 12 no demuestra que otro ajuste sea mejor, y el umbral de velocidad sale de un solo caso malo.
- No hay grabaciones reales en inglés. Con una voz en inglés *generada* como muestra, el español salió completo con
  0.5 (12.3 s) y enredado con 0.0 (22.0 s), con una prueba de cada una.
- El acento solo se juzga de oído.

## Enfoques considerados

- **A. Opus-MT con Transformers en el procesador (elegido).** Ya está descargado, solo falta `sentencepiece`, y
  Transformers ya es parte del entorno principal.
- B. Opus-MT convertido a CTranslate2. Ahorra menos de 1 s por frase y agrega un paso de conversión.
- C. NLLB-200. Pesa varias veces más y su licencia no permite uso comercial.
- D. Servicio en la nube. Pide internet y manda el texto afuera.

## Cómo funciona

```
Whisper ──texto, idioma──► traductor.traducir ──► textos {idioma: texto} ──► caja de texto
                                                        │ uno por idioma pedido
                                                        ▼
                             voz.decir(texto, idioma, frase) ──► voz_generada/..._es.wav, ..._en.wav
```

### Traductor (`actualizacion/asr_es/traductor.py`, con su fachada `asr_es/traductor.py`)

| Dirección | Modelo | Revisión fija |
|---|---|---|
| es→en | `Helsinki-NLP/opus-mt-es-en` | `c96e2c5399ebfae4fc43d9669556b9afa74bb69d` |
| en→es | `Helsinki-NLP/opus-mt-en-es` | `5bc4493d463cf000c1f0b50f8d56886a392ed4ab` |

- `disponible()` → si `sentencepiece` y `transformers` están instalados, sin importarlos.
- `oraciones(texto)` → corta después de `.`, `?` o `!` seguidos de espacio. Se traduce oración por oración.
- `traducir(texto, de, a)` → la traducción. Con `de == a` devuelve el texto igual, sin cargar nada. Con un idioma
  que no sea `es` o `en`, `ValueError`. Si la traducción sale vacía, `ErrorTraduccion`.
- `destinos(idioma, responder)` → idiomas a decir, en orden. `mismo` → `[idioma]`; `es` o `en` → ese; `ambos` →
  `[idioma, el otro]`.
- Cada modelo se carga la primera vez que se usa y se conserva. Primero busca en disco; solo si no está, descarga
  (como `whisper._model_folder`), y solo los archivos de PyTorch, no las copias de otros formatos. Siempre en
  `cpu`, con 4 haces.

### Protección contra audios enredados (`servicio.py`)

- Después de generar cada pedazo se calcula `caracteres / segundos`. Si el pedazo tiene **40 caracteres o más** y va
  a menos de **7.0**, se genera otra vez con `cfg_weight=0.5` y semilla 8, y se conserva el más corto de los dos.
- Una sola repetición. El mínimo de 40 caracteres evita repetir frases como «Hola.», donde medio segundo de
  silencio basta para bajar la velocidad.
- La respuesta de `hablar` agrega `"repetidos"`: cuántos pedazos se generaron dos veces.

### Ventana (`interfaz.py`)

```
Hablas en:    [Automático] [Español] [English]
Responder en: [Mismo] [Español] [English] [Los dos]
☑ Repetir con voz clonada
┌──────────────────────────────────────┐
│ Inglés: The river crosses the city.  │
│ Español: El río cruza la ciudad.     │
└──────────────────────────────────────┘
[▶ Español] [▶ English]   Idioma: inglés · Confianza: 0.83 · Voz: la frase grabada
```

- El original se muestra en cuanto Whisper termina. La traducción se agrega debajo, con el estado «Traduciendo...»
  mientras tanto. Si no hay traducción, la caja muestra solo el texto, sin etiqueta, como hoy.
- Con «Los dos» se genera primero el idioma hablado y suena en cuanto está. El segundo espera a que termine el
  primero. Grabar, Abrir audio, Registrar y los ▶ detienen lo que suena y cancelan lo que espera.
- Cada ▶ se activa cuando existe su audio. Los archivos terminan en `_es.wav` y `_en.wav`.
- **Idioma dudoso:** en «Automático», si `prob_idioma` es menor a **0.80**, la línea de abajo agrega «Idioma dudoso:
  fíjalo en "Hablas en"». No bloquea nada.
- Sin traductor instalado, el selector queda desactivado en «Mismo» y dice «(traductor no instalado)».

### Errores

| Falla | Qué pasa |
|---|---|
| La traducción | Se avisa «No se pudo traducir: ...». El original queda en la caja. Con «Los dos» suena el original; con un solo idioma traducido no suena nada. |
| La voz de un idioma | Se avisa y se intenta el otro. Los textos quedan. |
| Whisper no dio texto | Igual que hoy: no se traduce ni se genera voz. |

## Pruebas

Automáticas, con traductor y servicio falsos:

- `destinos`, `oraciones` y `traducir` (mismo idioma, idioma no soportado, salida vacía, varias oraciones en orden).
- Servicio: un pedazo lento se repite una vez y gana el más corto; uno normal o corto no se repite.
- Ventana: cada opción del selector, «Los dos» en orden y sin encimarse, cancelación al grabar, ▶ por idioma, idioma
  dudoso y cada fila de la tabla de errores.
- Las 81 pruebas existentes siguen pasando.

Con los modelos reales:

- Español→inglés e inglés→español de principio a fin por la ventana, con Abrir audio y sin internet. Como no hay
  grabaciones reales en inglés, esa dirección usa un audio generado, y así se reporta.
- El caso que se enredó (inglés, semilla 7, muestra larga): confirmar que se repite y sale completo.
- Memoria de la tarjeta: que no pase de lo medido en la versión actual (3969 MB de pico).

El micrófono, el inglés real y el acento los pruebas tú.

## Archivos

- Nuevos: `actualizacion/asr_es/traductor.py`, `asr_es/traductor.py` (fachada),
  `actualizacion/tests_asr/test_traductor.py` y su fachada.
- Cambian: `interfaz.py`, `actualizacion/voz_clonada/servicio.py`, `actualizacion/tests_asr/test_voz.py` y
  `requirements_asr.txt` (agrega `sentencepiece`).
