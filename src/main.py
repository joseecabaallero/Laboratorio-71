import os
import numpy as np

from preprocesamiento import preprocesar_imagen
from caracteristicas import extraer_hog
from modelo import entrenar_modelo
from evaluacion import evaluar_modelo

# RUTAS ABSOLUTAS
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_DIR = os.path.join(BASE_DIR, "datos")
PRUEBAS_DIR = os.path.join(BASE_DIR, "pruebas")

X = []
y = []

for etiqueta, clase in enumerate(["tornillos", "tuercas"]):
    carpeta = os.path.join(DATOS_DIR, clase)

    for archivo in os.listdir(carpeta):
        ruta = os.path.join(carpeta, archivo)

        img_proc = preprocesar_imagen(ruta)
        if img_proc is not None:
            feat = extraer_hog(img_proc)
            X.append(feat)
            y.append(etiqueta)

X = np.array(X)
y = np.array(y)

modelo, X_test, y_test = entrenar_modelo(X, y)
evaluar_modelo(modelo, X_test, y_test)

# Predicción
nombre_archivo = input("Introduce nombre de archivo (ej: prueba1.jpg): ")
ruta_prueba = os.path.join(PRUEBAS_DIR, nombre_archivo)

img = preprocesar_imagen(ruta_prueba)

if img is not None:
    feat = extraer_hog(img)
    pred = modelo.predict([feat])

    if pred[0] == 0:
        print("TORNILLO")
    else:
        print("TUERCA")
