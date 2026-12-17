import unicodedata
from pathlib import Path

import numpy as np
import streamlit as st
import tf_keras
from PIL import Image, ImageOps

CARPETA = Path(__file__).parent
UMBRAL = 0.70  # confianza mínima para dar una respuesta

CONSEJOS = {
    "plastico": "Recipiente **azul**. Vacía, limpia y aplasta el envase.",
    "papel": "Recipiente **gris**. Debe estar seco y sin grasa.",
    "vidrio y metal": "Vidrio: recipiente **blanco**. Metal: recipiente **amarillo**.",
    "organico": "Recipiente **verde**. Sirve para hacer compost.",
}


def normalizar(texto):
    """'Plástico' -> 'plastico', 'Vidrio_y_metal' -> 'vidrio y metal'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sin_tildes.lower().replace("_", " ").strip()


@st.cache_resource
def cargar_modelo():
    modelo = tf_keras.models.load_model(CARPETA / "keras_model.h5", compile=False)
    lineas = (CARPETA / "labels.txt").read_text(encoding="utf-8").splitlines()
    clases = [linea.split(" ", 1)[1].strip() for linea in lineas if linea.strip()]
    return modelo, clases


def predecir(modelo, imagen):
    imagen = ImageOps.fit(imagen, (224, 224), Image.Resampling.LANCZOS)
    datos = np.asarray(imagen, dtype=np.float32) / 127.5 - 1
    return modelo.predict(datos[np.newaxis, ...], verbose=0)[0]


st.set_page_config(page_title="Clasificador de residuos", page_icon="♻️")
st.title("♻️ Clasificador de residuos: EcoScan-AI")
st.write("Toma o sube una foto de un residuo y descubre en qué recipiente va.")

faltan = [a for a in ("keras_model.h5", "labels.txt") if not (CARPETA / a).exists()]
if faltan:
    st.error("Faltan archivos en el repositorio: " + ", ".join(faltan))
    st.stop()

modelo, clases = cargar_modelo()

opcion = st.radio("¿Cómo quieres enviar la foto?", ["Subir imagen", "Usar cámara"], horizontal=True)
if opcion == "Subir imagen":
    archivo = st.file_uploader("Elige una imagen", type=["jpg", "jpeg", "png"])
else:
    archivo = st.camera_input("Toma una foto")

if archivo:
    imagen = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")
    if opcion == "Subir imagen":
        st.image(imagen, width=300)

    probabilidades = predecir(modelo, imagen)
    i = int(np.argmax(probabilidades))
    clase, confianza = clases[i], float(probabilidades[i])

    if confianza < UMBRAL:
        st.warning("No estoy seguro. Acerca el objeto y usa un fondo claro.")
    elif normalizar(clase) == "fondo":
        st.info("No detecto ningún residuo.")
    else:
        st.success(f"**{clase}** ({confianza:.0%})")
        st.markdown(CONSEJOS.get(normalizar(clase), "No hay recomendación para esta clase."))

    st.subheader("Probabilidades")
    for nombre, p in zip(clases, probabilidades):
        st.progress(float(p), text=f"{nombre}: {p:.0%}")
