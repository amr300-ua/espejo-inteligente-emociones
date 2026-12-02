# Práctica 3 · T8 — Emoción expresada en conversaciones multimodales (cámara + audio)

**Entornos Inteligentes (AAL) · DTIC · Trabajo 8 · Curso 2026/27 · Grupo de prácticas 2**
Alejandro Martínez Riquelme · Jordi Blasco · Alejandro Parra — Tutor: José Manuel Ortega Candel

Servicio para un espejo inteligente que estima la **emoción expresada** (no la emoción real) en cada intervención de una conversación, combinando vídeo y audio, con estimación de la incertidumbre y abstención cuando la confianza es baja. Todo se procesa en local y solo se guardan *features*, nunca audio ni vídeo en bruto.

**Póster (A2, PDF):** [`poster/Poster_T8_A2.pdf`](poster/Poster_T8_A2.pdf)

## Estructura

```
Practica3/
├── 00_datos_y_folds.ipynb          # descripción de IEMOCAP y folds de evaluación
├── 01_features_audio_video.ipynb   # extracción de features (audio + vídeo)
├── 02_experimentos.ipynb           # baselines, audio, vídeo y fusión
├── 03_incertidumbre_variabilidad.ipynb  # calibración, abstención y lógica de decisión
├── 04_caso_estudio_ravdess.ipynb   # mismo modelo en RAVDESS (actor 01) y degradación del vídeo
├── src/                            # código reutilizable por todos los notebooks
│   ├── config.py                   # rutas relativas, semilla, parámetros
│   ├── datasets.py                 # metadatos de IEMOCAP y RAVDESS
│   ├── folds.py                    # folds leave-one-speaker-out
│   ├── experiments.py              # selección en validación, métricas y fusión
│   ├── uncertainty.py              # calibración, abstención y persistencia temporal
│   ├── transfer.py                 # reconstruye los modelos de los folds y los aplica a otro dataset
│   ├── degrade.py                  # degradación controlada del vídeo y medida del tamaño de la cara
│   ├── features_audio.py           # eGeMAPS (openSMILE) + embeddings HuBERT
│   └── features_video.py           # blendshapes faciales (MediaPipe)
├── data/
│   ├── raw/        # datasets originales (NO se suben: licencia)
│   ├── features/   # features extraídas (NO se suben)
│   ├── predictions/ # probabilidades por intervención (NO se suben)
│   └── models/     # modelo de MediaPipe (se descarga solo)
├── figures/        # figuras para el póster
├── results/        # resultados en JSON
├── poster/         # póster final en PDF (A2)
├── requirements.txt              # dependencias (sin versión)
├── requirements-lock.txt         # versiones exactas con las que se obtuvieron los resultados
└── README.md
```

Notebooks (ejecutadlos en orden):

| Notebook | Contenido |
|---|---|
| `00_datos_y_folds.ipynb` | Metadatos de IEMOCAP, 4 clases, 10 folds *leave-one-speaker-out* (test = 1 hablante, validación = su pareja de diálogo) |
| `01_features_audio_video.ipynb` | Features de audio (eGeMAPS, HuBERT) y de vídeo (blendshapes) |
| `02_experimentos.ipynb` | Baselines, solo audio, solo vídeo, early y late fusion, normalización por hablante y desgloses por hablante/contexto/captura |
| `03_incertidumbre_variabilidad.ipynb` | Calibración (temperature scaling, ECE), confianza frente al acuerdo entre anotadores, curva cobertura-rendimiento, abstención por hablante/contexto/emoción y regla de persistencia temporal |
| `04_caso_estudio_ravdess.ipynb` | Caso de estudio (n = 28, 1 actor): los modelos de IEMOCAP aplicados sin reentrenar a RAVDESS, normalización, incertidumbre fuera de dominio y degradación controlada del vídeo (resolución, encuadre, compresión) |

## Instalación (Windows)

Clonad el repositorio y, desde su carpeta (si la ruta tiene espacios, ponedla entre comillas):

```powershell
git clone <URL_DEL_REPOSITORIO> Practica3
cd Practica3
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name practica3 --display-name "Python (practica3)"
jupyter lab
```

Abrid los notebooks con el kernel **Python (practica3)**. No hace falta instalar ffmpeg: lo trae `imageio-ffmpeg`. La primera ejecución descarga el modelo HuBERT (~360 MB, caché de Hugging Face) y el de MediaPipe (pocos MB, en `data/models/`).

> Para reproducir exactamente las cifras de los notebooks, instalad las versiones fijadas: `pip install -r requirements-lock.txt` (generado en Windows con Python del `.venv`). Con otras versiones pueden cambiar algunas milésimas y, en el caso de estudio del notebook 04 (solo 28 clips), algún clip.
>
> Si `mediapipe` no se instala con vuestra versión de Python, cread el entorno con Python 3.11 (`py -3.11 -m venv .venv`).

## Datos

Ningún dataset se incluye en el repositorio. Cada miembro del equipo los descarga por su cuenta.

### IEMOCAP (dataset principal)
- Origen: USC SAIL — <https://sail.usc.edu/iemocap/>. Se solicita con el formulario de <https://sail.usc.edu/iemocap/release_form.php> usando un correo académico.
- Licencia: uso académico y no comercial; prohibida la redistribución.
- Colocación: descomprimir para que exista `data/raw/IEMOCAP_full_release/Session1 ... Session5`.

### RAVDESS (prueba del pipeline y caso de estudio del notebook 04)
- Origen: Zenodo — <https://zenodo.org/records/1188976>. Descargar `Video_Speech_Actor_01.zip` (basta con un actor).
- Licencia: CC BY-NC-SA 4.0.
- Colocación: descomprimir para que exista `data/raw/RAVDESS/Actor_01/*.mp4`.
- Son frases actuadas, no conversaciones: **no** se usa para entrenar ni para los resultados principales, solo para el caso de estudio fuera de IEMOCAP del notebook 04 (28 clips de 4 emociones de un actor).

## Ejecución

1. `00_datos_y_folds.ipynb` (solo IEMOCAP): *Run All*. Comprueba que hay 5.531 intervenciones de 4 clases y guarda los folds en `results/folds_iemocap.json`, que usan todos los experimentos.
2. `01_features_audio_video.ipynb`: en la celda de configuración elegid `DATASET = "ravdess"` (prueba) o `DATASET = "iemocap"`, y después *Run All*. Las features se guardan en `data/features/<dataset>/` y un resumen en `results/01_features_<dataset>.json`. Si las features ya existen, no se recalculan (`FORCE = False`).

3. `02_experimentos.ipynb`: *Run All* (unos 5 minutos en CPU; usa todos los núcleos, `N_JOBS = 1` si falta memoria). Guarda `results/02_resultados.json`, las figuras `figures/02_*` y `data/predictions/02_predicciones.csv`, que usará el notebook 03.
4. `03_incertidumbre_variabilidad.ipynb`: *Run All* (menos de un minuto). Usa `data/predictions/02_predicciones.csv` y guarda `results/03_incertidumbre.json` y las figuras `figures/03_*`.
5. `04_caso_estudio_ravdess.ipynb`: requiere haber ejecutado el notebook 01 con `DATASET = "ravdess"` y los notebooks 02-03. *Run All* (unos 2 minutos). La primera vez mide el tamaño de las caras en IEMOCAP y RAVDESS y extrae los blendshapes de los 4 niveles de degradación (unos 5 minutos más; necesita los vídeos en `data/raw/`); después usa la caché de `data/features/ravdess/degradacion/` (`FORCE = True` para repetirlo). Guarda `results/04_caso_estudio.json`, `data/predictions/04_predicciones_ravdess.csv` y las figuras `figures/04_*`.

## Privacidad

- Audio y vídeo se leen en memoria; no se escriben fotogramas ni audio a disco (tampoco los vídeos degradados del notebook 04, que se transforman fotograma a fotograma en memoria).
- Del vídeo solo se guardan estadísticos de 52 *blendshapes* (actividad muscular), no la imagen ni los 478 *landmarks*.
- Los embeddings de voz no son anónimos (permiten reconocer al hablante), así que se tratan como datos personales: quedan en local y fuera del repositorio.

## Referencias

- Antoniou, N., Katsamanis, A., Giannakopoulos, T., & Narayanan, S. (2023). Designing and evaluating speech emotion recognition systems: A reality check case study with IEMOCAP. *ICASSP 2023*. (Guía de uso indicada por los autores de IEMOCAP.)
- Busso, C. et al. (2008). IEMOCAP: Interactive emotional dyadic motion capture database. *Language Resources and Evaluation*, 42(4), 335–359.
- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE*, 13(5), e0196391.
- Eyben, F. et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2), 190–202.
- Hsu, W.-N. et al. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29, 3451–3460.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*.
- Google. MediaPipe Face Landmarker. <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
