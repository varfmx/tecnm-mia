# =============================================================================
# Actividad 26: Aplicaciones prácticas interdisciplinares
# Tema 4.1 (subtema 4): Teorema de Bayes en medicina (detección de enfermedad)
# e ingeniería (control de calidad)
# Ejecutar: python act26.py   (figura en img/; también funciona en Google Colab)
# =============================================================================
import os

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option('display.width', 120)
SEMILLA = 42

BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
CARPETA_IMG = os.path.join(BASE, 'img')
os.makedirs(CARPETA_IMG, exist_ok=True)


def guardar(nombre):
    """Guarda la figura actual en la carpeta img/ y la muestra si se ejecuta en un notebook."""
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_IMG, nombre), dpi=150)
    if EN_NOTEBOOK:
        plt.show()
    plt.close()


def posteriores(previas, verosimilitudes):
    """Teorema de Bayes para varias hipótesis excluyentes H_i, dada una evidencia E.
    previas = P(H_i), verosimilitudes = P(E|H_i).
    Devuelve la evidencia P(E) = suma de P(E|H_i) P(H_i) y las posteriores P(H_i|E)."""
    previas = np.asarray(previas, dtype=float)
    verosimilitudes = np.asarray(verosimilitudes, dtype=float)
    productos = verosimilitudes * previas
    evidencia = productos.sum()
    return evidencia, productos / evidencia


# ---- Ejercicio 1 (medicina): detección de una enfermedad ----------------------
# Prevalencia 2 %; la prueba tiene sensibilidad 98 % y especificidad 92 %.
prevalencia, sensibilidad, especificidad = 0.02, 0.98, 0.92
falsos_pos = 1 - especificidad                       # P(+|¬E) = 0.08

print("=== Ejercicio 1: medicina ===")
print(f"Datos: P(E) = {prevalencia}, P(+|E) = {sensibilidad}, P(+|¬E) = {falsos_pos:.2f}")
evidencia, post = posteriores([prevalencia, 1 - prevalencia], [sensibilidad, falsos_pos])
print(f"P(+) = {sensibilidad} × {prevalencia} + {falsos_pos:.2f} × {1 - prevalencia} = {evidencia:.4f}")
print(f"P(E|+) = {sensibilidad * prevalencia:.4f} / {evidencia:.4f} = {post[0]:.4f}")

# Segunda prueba positiva, independiente de la primera: la posterior pasa a ser la previa
_, post2 = posteriores([post[0], 1 - post[0]], [sensibilidad, falsos_pos])
print(f"Con un segundo positivo: P(E|+,+) = {post2[0]:.4f}")

# Prueba negativa: P(E|-) con P(-|E) = 1 - sensibilidad y P(-|¬E) = especificidad
_, post_neg = posteriores([prevalencia, 1 - prevalencia], [1 - sensibilidad, especificidad])
print(f"Con un resultado negativo: P(E|-) = {post_neg[0]:.5f}")

# ---- Ejercicio 2 (ingeniería): control de calidad en tres líneas -------------
# Una pieza defectuosa sale de una de tres líneas de producción.
lineas = ['A', 'B', 'C']
participacion = [0.50, 0.30, 0.20]       # P(línea): proporción de piezas de cada línea
tasa_defectos = [0.01, 0.02, 0.04]       # P(defecto|línea)

print("\n=== Ejercicio 2: ingeniería ===")
evidencia_d, post_l = posteriores(participacion, tasa_defectos)
tabla = pd.DataFrame({'P(línea)': participacion, 'P(D|línea)': tasa_defectos,
                      'P(D|línea) P(línea)': np.array(tasa_defectos) * participacion,
                      'P(línea|D)': post_l}, index=lineas)
print(tabla.round(4))
print(f"P(D) = {evidencia_d:.4f};  suma de P(línea|D) = {post_l.sum():.4f}")

# ---- Comparación de los dos casos ---------------------------------------------
print("\n=== Comparación: cambio de la previa a la posterior ===")
print(f"Medicina:   P(E) = {prevalencia:.3f} -> P(E|+) = {post[0]:.3f}   (×{post[0] / prevalencia:.1f})")
for i, linea in enumerate(lineas):
    print(f"Ingeniería: P({linea}) = {participacion[i]:.2f} -> P({linea}|D) = {post_l[i]:.3f}   (×{post_l[i] / participacion[i]:.2f})")

# ---- Verificación por simulación -----------------------------------------------
rng = np.random.default_rng(SEMILLA)
n = 5_000_000
enfermo = rng.random(n) < prevalencia
positivo = np.where(enfermo, rng.random(n) < sensibilidad, rng.random(n) < falsos_pos)
linea = rng.choice(3, size=n, p=participacion)
defecto = rng.random(n) < np.array(tasa_defectos)[linea]
print(f"\nSimulación ({n:,} casos): P(E|+) = {enfermo[positivo].mean():.4f} (teórica {post[0]:.4f});  "
      f"P(A|D), P(B|D), P(C|D) = {np.round(np.bincount(linea[defecto]) / defecto.sum(), 4)}")

# ---- Figura --------------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3.8))
etiquetas = ['Previa', '1 positivo', '2 positivos']
valores = np.array([prevalencia, post[0], post2[0]]) * 100
barras = ejes[0].bar(etiquetas, valores, color=['#8C959F', '#0550AE', '#0550AE'])
for b, v in zip(barras, valores):
    ejes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center')
ejes[0].set_ylim(0, 100)
ejes[0].set_ylabel('Probabilidad de estar enfermo (%)')
ejes[0].set_title('Medicina: P(enfermedad)')
ejes[0].grid(axis='y', alpha=0.3)

x = np.arange(3)
ejes[1].bar(x - 0.2, np.array(participacion) * 100, 0.4, label='Previa P(línea)', color='#8C959F')
ejes[1].bar(x + 0.2, post_l * 100, 0.4, label='Posterior P(línea|D)', color='#0550AE')
ejes[1].set_xticks(x, [f'Línea {l}' for l in lineas])
ejes[1].set_ylabel('Probabilidad (%)')
ejes[1].set_title('Ingeniería: origen de una pieza defectuosa')
ejes[1].legend()
ejes[1].grid(axis='y', alpha=0.3)
guardar('comparacion.png')
