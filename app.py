import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np
import zipfile
import io
import os
import pandas as pd

# Configuración de la página
st.set_page_config(
    page_title="Clasificador de Imágenes - Keras Model Demo",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Clasificador de Imágenes con Modelo Keras")
st.markdown("Esta aplicación permite clasificar imágenes individuales o carpetas comprimidas (.ZIP) utilizando un modelo Keras pre-entrenado (Teachable Machine / MobileNet).")

# 1. Cargar modelo y etiquetas (con caché para optimizar el rendimiento)
@st.cache_resource
def cargar_modelo(model_path="keras_model.h5"):
    if os.path.exists(model_path):
        return load_model(model_path, compile=False)
    return None

@st.cache_data
def cargar_etiquetas(labels_path="labels.txt"):
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            # Limpiar índices o espacios si vienen en formato "0 Clase"
            labels = []
            for line in lines:
                parts = line.strip().split(" ", 1)
                labels.append(parts[1] if len(parts) > 1 else parts[0])
            return labels
    return None

model = cargar_modelo()
labels = cargar_etiquetas()

# Opción de respaldo en caso de que los archivos no estén subidos al repositorio
st.sidebar.header("⚙️ Configuración del Modelo")
if model is None or labels is None:
    st.sidebar.warning("⚠️ No se encontraron 'keras_model.h5' o 'labels.txt' en el repositorio.")
    uploaded_model = st.sidebar.file_uploader("Cargar keras_model.h5", type=["h5"])
    uploaded_labels = st.sidebar.file_uploader("Cargar labels.txt", type=["txt"])
    
    if uploaded_model and uploaded_labels:
        with open("keras_model.h5", "wb") as f:
            f.write(uploaded_model.getbuffer())
        with open("labels.txt", "wb") as f:
            f.write(uploaded_labels.getbuffer())
        st.experimental_rerun()
    else:
        st.error("Por favor, asegúrate de haber subido 'keras_model.h5' y 'labels.txt' a tu repositorio de GitHub o cárgalos en el panel lateral.")
        st.stop()
else:
    st.sidebar.success("✅ Modelo y etiquetas cargados correctamente desde el backend.")

# 2. Función de preprocesamiento y predicción
def preprocesar_y_predecir(image_bytes, model, labels):
    # Abrir imagen y convertir a RGB
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Redimensionar a 224x224 (requerido por MobileNet/Teachable Machine)
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    
    # Convertir a array y normalizar a [-1, 1]
    image_array = np.asarray(image_resized)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1.0
    
    # Formato batch (1, 224, 224, 3)
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    
    # Inferencia
    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction[0])
    class_name = labels[index]
    confidence_score = float(prediction[0][index])
    
    return class_name, confidence_score, prediction[0], image

# 3. Interfaz de usuario para carga de datos
opcion_carga = st.radio("Selecciona la modalidad de entrada:", ["Imagen Individual", "Conjunto de Imágenes (.ZIP)"], horizontal=True)

if opcion_carga == "Imagen Individual":
    archivo_imagen = st.file_uploader("Sube una imagen (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    
    if archivo_imagen is not None:
        col1, col2 = st.columns([1, 1])
        bytes_data = archivo_imagen.read()
        clase, confianza, probabilidades, img_obj = preprocesar_y_predecir(bytes_data, model, labels)
        
        with col1:
            st.image(img_obj, caption=f"Imagen: {archivo_imagen.name}", use_column_width=True)
            
        with col2:
            st.subheader("📊 Resultado de la Predicción")
            st.metric(label="Clase Predicha", value=clase)
            st.metric(label="Nivel de Confianza", value=f"{confianza * 100:.2f}%")
            
            st.markdown("### Probabilidades por clase:")
            df_prob = pd.DataFrame({
                "Clase": labels,
                "Probabilidad": probabilidades
            })
            st.bar_chart(df_prob.set_index("Clase"))

elif opcion_carga == "Conjunto de Imágenes (.ZIP)":
    archivo_zip = st.file_uploader("Sube un archivo comprimido (.ZIP) con imágenes", type=["zip"])
    
    if archivo_zip is not None:
        st.info("📦 Procesando paquete ZIP...")
        resultados = []
        
        with zipfile.ZipFile(archivo_zip, "r") as zip_ref:
            lista_archivos = [f for f in zip_ref.namelist() if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('__MACOSX')]
            
            if len(lista_archivos) == 0:
                st.error("No se encontraron imágenes en el archivo ZIP.")
            else:
                progress_bar = st.progress(0)
                
                for idx, nombre_archivo in enumerate(lista_archivos):
                    bytes_img = zip_ref.read(nombre_archivo)
                    clase, confianza, _, _ = preprocesar_y_predecir(bytes_img, model, labels)
                    
                    resultados.append({
                        "Nombre del Archivo": os.path.basename(nombre_archivo),
                        "Ruta en ZIP": nombre_archivo,
                        "Predicción": clase,
                        "Confianza (%)": round(confianza * 100, 2)
                    })
                    progress_bar.progress((idx + 1) / len(lista_archivos))
                
                st.success(f"✅ ¡Procesamiento completado! Total de imágenes analizadas: {len(resultados)}")
                
                df_res = pd.DataFrame(resultados)
                
                # Métricas de resumen
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.markdown("### 📈 Resumen por Clase")
                    conteo_clases = df_res["Predicción"].value_counts().reset_index()
                    conteo_clases.columns = ["Clase", "Cantidad"]
                    st.dataframe(conteo_clases, use_container_width=True)
                
                with col_m2:
                    st.markdown("### 📊 Distribución de Predicciones")
                    st.bar_chart(df_res["Predicción"].value_counts())
                
                st.markdown("### 📋 Detalle Individual de Predicciones")
                st.dataframe(df_res[["Nombre del Archivo", "Predicción", "Confianza (%)"]], use_container_width=True)
