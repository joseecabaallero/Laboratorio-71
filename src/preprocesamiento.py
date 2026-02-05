import cv2
import os

def preprocesar_imagen(ruta):
    """
    Lee una imagen y aplica:
    - Escala de grises
    - Blur
    - Bordes Canny
    - Resize 64x64
    """

    if not os.path.exists(ruta):
        print(f"⚠️ Archivo no encontrado: {ruta}")
        return None

    img = cv2.imread(ruta)
    if img is None:
        print(f"⚠️ Imagen corrupta o no válida: {ruta}")
        return None

    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(blur, 50, 150)
    resized = cv2.resize(bordes, (64, 64))

    return resized
