# EcoClasifica: clasificador de residuos

## Equipo
- [Nombre y apellido]
- [Nombre y apellido]

## Problema
Clasifica fotos de residuos en plástico, papel y cartón, vidrio y metal, u orgánico, e indica en qué recipiente depositarlos. Ayudaría a estudiantes y familias que no saben cómo separar la basura, para que los materiales reciclables no se mezclen con los demás residuos.

## Datos
- Clases: Plastico, Papel (incluye cartón), Vidrio y metal, Organico y Fondo (sin residuo).
- Imágenes por clase: 150 de base, 750 en total. Fotos propias añadidas: [cantidad por clase].
  - Plastico, Papel y Vidrio y metal: [TrashNet](https://github.com/garythung/trashnet).
  - Organico: [Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset).
  - Fondo: recortes de zonas vacías de fotos de TrashNet.
- Cómo las revisamos: [describir: revisamos las imágenes de cada clase y quitamos las borrosas, repetidas o mal ubicadas].
- Cómo las dividimos: Teachable Machine separa automáticamente el 85 % de las imágenes para entrenar y el 15 % para evaluar. Además, probamos con [cantidad] fotos nuevas que no subimos al entrenamiento.

## Modelo
- Herramienta: Teachable Machine (proyecto de imagen, modelo estándar), exportado en formato Keras.
- Cómo lo entrenamos: por transferencia de aprendizaje, con [50] épocas, tamaño de lote [16] y tasa de aprendizaje [0.001].
- Cómo sabemos si funciona: revisamos la precisión por clase y la matriz de confusión (en Avanzado > Información detallada), y probamos con fotos nuevas.

| Clase | Fotos nuevas probadas | Aciertos |
|---|---|---|
| Plastico | | |
| Papel | | |
| Vidrio y metal | | |
| Organico | | |
| Fondo | | |

## Servicio
- Dónde está la demo: [enlace de la app en Streamlit]
- Cómo se usa:
  1. Abrir el enlace.
  2. Elegir "Subir imagen" o "Usar cámara".
  3. Enviar la foto de un solo residuo sobre un fondo claro.
  4. Leer la clase, el porcentaje de confianza y el recipiente recomendado. Si la confianza es menor al 70 %, la app pide otra foto.

## Resultados y límites
- Qué funcionó: [completar después de las pruebas].
- Dónde falla: [completar con los errores observados].
  - Riesgos a comprobar: fondos oscuros o desordenados, varios objetos a la vez y residuos orgánicos como cáscaras o restos de comida.
- Qué nos faltó: fotos tomadas en condiciones reales y más ejemplos de residuos orgánicos, ya que las imágenes de base son de frutas y verduras enteras. [Ajustar según lo que hayan añadido].
