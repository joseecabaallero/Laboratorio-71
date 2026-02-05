from skimage.feature import hog

def extraer_hog(imagen):
    """
    Extrae características HOG de una imagen.
    """
    caracteristicas = hog(
        imagen,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    return caracteristicas
