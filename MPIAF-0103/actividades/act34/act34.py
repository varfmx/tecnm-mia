# =============================================================================
# Actividad 34: Comparación de modelos con la prueba de Friedman
# Tema 4.4: friedmanchisquare() sobre los scores de la Actividad 33 (cv = 5, Iris)
# Ejecutar: python act34.py   (figura en img/; también funciona en Google Colab)
# =============================================================================
import os

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range

BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)

# ---- Código base del documento (ejemplo_validacion2.py) -----------------------------
# Resultados de ejemplo del documento
scores_nb = [0.93, 0.92, 0.91, 0.94, 0.90]
scores_svm = [0.94, 0.94, 0.93, 0.95, 0.91]
scores_dt = [0.91, 0.89, 0.90, 0.88, 0.89]

# Prueba de Friedman
stat, p = friedmanchisquare(scores_nb, scores_svm, scores_dt)
print("=== Ejemplo del documento ===")
print(f"Estadístico de Friedman: {stat:.4f}, p-value: {p:.4f}")
if p < 0.05:
    print("Hay diferencias significativas entre modelos.")
else:
    print("No se detectan diferencias estadísticamente significativas.")

# ---- Actividad: scores obtenidos en la Actividad 33 (Iris, cv = 5) ---------------------
# Se sustituyen las listas del ejemplo por las obtenidas con cross_val_score en la Actividad 33
scores_nb = [0.9333, 0.9667, 0.9333, 0.9333, 1.0]
scores_svm = [0.9667, 0.9667, 0.9667, 0.9333, 1.0]
scores_dt = [0.9667, 0.9667, 0.9, 0.9667, 1.0]

stat, p = friedmanchisquare(scores_nb, scores_svm, scores_dt)
print("\n=== Prueba de Friedman con los scores de la Actividad 33 ===")
print(f"Estadístico de Friedman: {stat:.4f}, p-value: {p:.4f}")
if p < 0.05:
    print("Hay diferencias significativas entre modelos.")
else:
    print("No se detectan diferencias estadísticamente significativas.")

# ---- Extensión 1: rangos por partición y rango promedio -------------------------------
# Friedman no compara los valores sino los rangos: en cada partición se ordenan los modelos
# (rango 1 = mejor accuracy; los empates reciben el rango promedio).
modelos = ['GaussianNB', 'SVC', 'Árbol de decisión']
M = np.array([scores_nb, scores_svm, scores_dt]).T          # filas = particiones, columnas = modelos
rangos = np.array([rankdata(-fila) for fila in M])           # -fila: el mayor accuracy recibe el rango 1
print("\n=== Extensión 1: rangos por partición (1 = mejor) ===")
print("Partición  " + "  ".join(f"{m:>17}" for m in modelos))
for i, r in enumerate(rangos, start=1):
    print(f"{i:^9}  " + "  ".join(f"{x:>17.1f}" for x in r))
rango_medio = rangos.mean(axis=0)
print("Rango medio" + " " * 0 + "  " + "  ".join(f"{x:>17.2f}" for x in rango_medio))
N, k = M.shape

# Estadístico de Friedman a mano, con la corrección por empates que aplica scipy
S = rangos.sum(axis=0)
q = 12 / (N * k * (k + 1)) * np.sum(S ** 2) - 3 * N * (k + 1)
empates = sum((t ** 3 - t) for fila in M for t in np.unique(fila, return_counts=True)[1])
corr = 1 - empates / (N * (k ** 3 - k))
print(f"\nEstadístico a mano: sin corrección = {q:.4f}, con corrección por empates = {q / corr:.4f}")

# ---- Extensión 2: ¿qué tan lejos está el p-value de ser significativo? ----------------
# Con N = 5 particiones y k = 3 modelos, el mayor estadístico posible (los mismos rangos en
# las 5 particiones) es 10, y es el que ocurre en el ejemplo del documento.
perfecto = friedmanchisquare([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7])
print("\n=== Extensión 2: valor mínimo posible del p-value con N = 5 y k = 3 ===")
print(f"Estadístico máximo = {perfecto.statistic:.4f}, p-value mínimo = {perfecto.pvalue:.4f}")

# ---- Extensión 3: diferencia crítica de Nemenyi ----------------------------------------
# Si Friedman fuera significativo, el post-hoc de Nemenyi diría qué pares difieren: dos modelos
# son distintos si la diferencia de sus rangos medios supera DC = q_alfa * sqrt(k (k+1) / (6 N)).
q_alfa = studentized_range.ppf(0.95, k, 10_000) / np.sqrt(2)
dc = q_alfa * np.sqrt(k * (k + 1) / (6 * N))
print("\n=== Extensión 3: diferencia crítica de Nemenyi (alfa = 0.05) ===")
print(f"q_alfa = {q_alfa:.3f}, diferencia crítica = {dc:.3f} rangos")
for i in range(k):
    for j in range(i + 1, k):
        d = abs(rango_medio[i] - rango_medio[j])
        print(f"{modelos[i]:>17} frente a {modelos[j]:<17}: diferencia de rangos = {d:.2f}  -> {'significativa' if d > dc else 'no significativa'}")

# ---- Figura ------------------------------------------------------------------------------
plt.figure(figsize=(6.4, 3.4))
orden = np.argsort(rango_medio)
y_pos = np.arange(k)
plt.barh(y_pos, rango_medio[orden], color=['#0550AE', '#1A7F37', '#CF222E'])
plt.yticks(y_pos, [modelos[i] for i in orden])
plt.gca().invert_yaxis()
for yy, v in zip(y_pos, rango_medio[orden]):
    plt.text(v + 0.03, yy, f'{v:.2f}', va='center')
plt.axvline(2, color='k', lw=0.8, ls='--')
plt.text(2.02, k - 0.45, 'rango medio\nbajo la hipótesis nula', fontsize=8)
plt.xlim(0, 3)
plt.xlabel('Rango medio (1 = mejor accuracy)')
plt.title('Rangos medios de Friedman (Actividad 33)')
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'img', 'rangos.png'), dpi=150)
if EN_NOTEBOOK:
    plt.show()
plt.close()
