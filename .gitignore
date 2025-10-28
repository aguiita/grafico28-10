
import numpy as np
import os
import time
from skimage import io
import pyvista as pv

# ---------------------------
# 1. Cargar imágenes
# ---------------------------
ruta_imagenes = "C:/Users/agmendez/Downloads/agusmoneda2"
archivos = [os.path.join(ruta_imagenes, f) 
            for f in os.listdir(ruta_imagenes) 
            if f.lower().endswith(".jpg")]

imagenes = []
for archivo in archivos:
    try:
        img = io.imread(archivo, as_gray=True)
        imagenes.append(img)
        print(f"Leída correctamente: {archivo}")
    except Exception as e:
        print(f"No se pudo leer {archivo}: {e}")

inicio = time.time()

# Crear volumen 3D (Z, Y, X)# --- después de leer y apilar las imágenes ---
volumen = np.stack(imagenes, axis=0).astype(np.float32)
minI, maxI = volumen.min(), volumen.max()
print(f"Min/Max intensidad en el volumen: {minI:.3f} / {maxI:.3f}")

# Normalizar a 0.1 si las intensidades no están en ese rango
if maxI > 1.0 or minI < 0.0:
    print("Normalizando intensidades a rango 0..1")
    volumen = (volumen - minI) / (maxI - minI) #normalizo

# --- generar coordenadas y vectores planos ---
Z, Y, X = np.indices(volumen.shape)
x_all = X.ravel()
y_all = Y.ravel()
z_all = Z.ravel()
C_all = volumen.ravel()

def filtrar(valorumbral):
    mask = C_all > valorumbral
    return x_all[mask], y_all[mask], z_all[mask], C_all[mask]

# --- visualización inicial igual que antes ---
umbral_inicial = 0.8
x, y, z, C = filtrar(umbral_inicial)
points = np.column_stack((x, y, z))
cloud = pv.PolyData(points)
cloud['intensity'] = C

plotter = pv.Plotter()
# Guardamos el actor en un contenedor mutable,vector diccionario etc, para poder reemplazarlo dentro del callback
actor_holder = {}
actor_holder['actor'] = plotter.add_points(
    cloud,
    scalars='intensity',
    cmap='binary',
    point_size=3,
    render_points_as_spheres=True,
    show_scalar_bar=False
)

# lo necesito porque:
#La función actualizar_umbral(val) (el callback del slider) tiene que cambiar
# el actor que se está viendo cada vez que movés el slider.

# --- callback robusto: imprime y reemplaza el actor (seguro aunque menos eficiente) ---
def actualizar_umbral(val):
    print(f"[slider] valor recibido: {val}")
    x, y, z, C = filtrar(val)
    print(f"[slider] puntos seleccionados: {len(x)}")
    if len(x) == 0:
        print(" No hay puntos para este umbral -> removiendo actor (si existe)")
        try:
            plotter.remove_actor(actor_holder['actor'])
        except Exception as e:
            print(" remove_actor error:", e)
        plotter.render()
        return

    pts = np.column_stack((x, y, z))
    nueva_cloud = pv.PolyData(pts) #convierte los puntos en un objeto 3d 
    nueva_cloud['intensity'] = C

    # Intento rápido y seguro: remover y re-agregar el actor (funciona siempre)
    try:
        plotter.remove_actor(actor_holder['actor'])
    except Exception:
        pass

    actor_holder['actor'] = plotter.add_points( #aca grafico el nuevo actor 
        nueva_cloud,
        scalars='intensity',
        cmap='binary',
        point_size=3,
        render_points_as_spheres=True,
        show_scalar_bar=False
    )
    plotter.render()

plotter.add_slider_widget(
    callback=actualizar_umbral, #aca llamo a la funcion 
    rng=[0.0, 1.0],
    value=umbral_inicial,
    title="Umbral de intensidad",
    style="modern",
)

plotter.show()
