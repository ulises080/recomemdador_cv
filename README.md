# 👁️ Detección de Rostros con OpenCV (Haar Cascades)

Proyecto de visión por computadora desarrollado en Python para la detección automática de rostros humanos en imágenes utilizando clasificadores en cascada de Haar (`CascadeClassifier`) con la librería OpenCV.

## 📋 Características
* **Preprocesamiento de imagen:** Conversión a escala de grises para optimizar la velocidad de procesamiento.
* **Detección facial:** Uso del modelo preentrenado `haarcascade_frontalface_default.xml` con ajuste de hiperparámetros (`scaleFactor`, `minNeighbors`, `minSize`).
* **Visualización:** Trazado de cuadros delimitadores (*bounding boxes*) sobre los rostros detectados.

## 🛠️ Tecnologías Utilizadas
* **Lenguaje:** Python 3.x
* **Librerías:** OpenCV (`opencv-python`), NumPy, Matplotlib (opcional para visualización en notebooks).
* **Entorno:** Jupyter Notebook / VS Code.

## ⚙️ Instalación y Configuración

1. **Clona este repositorio:**
   ```bash
   git clone https://github.com
   cd nombre-del-repositorio
   ```

2. **Crea un entorno virtual (recomendado):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   ```

3. **Instala las dependencias:**
   ```bash
   pip install opencv-python numpy matplotlib
   ```

> **💡 Nota sobre solución de problemas (`AttributeError`):** 
> Si al ejecutar el código obtienes el error `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'`, suele deberse a un conflicto entre paquetes de OpenCV instalados previamente. Para solucionarlo, ejecuta:
> ```bash
> pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
> pip install opencv-python
> ```

## 🚀 Uso

1. Abre el notebook principal (`deteccion_caras.ipynb`) en Jupyter o VS Code.
2. Asegúrate de colocar tu imagen de prueba en la ruta especificada dentro del código.
3. Ejecuta las celdas secuencialmente para visualizar la detección.

### Fragmento de código principal:
```python
import cv2

# Cargar clasificador preentrenado
cascade_cara = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Detectar rostros
caras = cascade_cara.detectMultiScale(imagen_gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

# Dibujar rectángulos
for (x, y, w, h) in caras:
    cv2.rectangle(imagen, (x, y), (x + w, y + h), (255, 0, 0), 2)
```

## 📁 Estructura del Proyecto
```text
├── data/                  # Imágenes de prueba
├── notebooks/             # Jupyter Notebooks con el desarrollo paso a paso
├── README.md              # Documentación del proyecto
└── requirements.txt       # Dependencias del entorno
```

## ✒️ Autor
* **Ulises Pérez** - [GitHub](https://github.com)
