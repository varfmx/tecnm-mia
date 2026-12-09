# =============================================================================
# Actividad 33: Comparación de modelos alternativos con k-fold y validación cruzada
# Tema 4.4: GaussianNB, SVC y árbol de decisión sobre Iris con cross_val_score (cv = 5)
# Ejecutar: python act33.py   (figuras en img/ y scores en scores.json; también funciona en Colab)
# =============================================================================
import json
import os

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

pd.set_option('display.width', 120)
BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)


def guardar(nombre):
    """Guarda la figura actual en la carpeta img/ y la muestra si se ejecuta en un notebook."""
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'img', nombre), dpi=150)
    if EN_NOTEBOOK:
        plt.show()
    plt.close()


# ---- Datos: Iris (los mismos del ejemplo de la actividad anterior) -----------------
X, y = load_iris(return_X_y=True)

# ---- Código base del documento (ejemplo_validacion1.py) -----------------------------
# Evaluar varios modelos con validación cruzada de 5 particiones (cv=5). Para un clasificador,
# cross_val_score usa 5 particiones estratificadas y la métrica accuracy por defecto.
# Al árbol se le fija random_state=0 para que los resultados sean reproducibles.
scores_nb = cross_val_score(GaussianNB(), X, y, cv=5)
scores_svm = cross_val_score(SVC(), X, y, cv=5)
scores_dt = cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=5)

# ---- Resultados: accuracy de cada partición y promedio ------------------------------
scores = {'GaussianNB': scores_nb, 'SVC': scores_svm, 'Árbol de decisión': scores_dt}
print("=== Accuracy por partición (cv = 5) ===")
for nombre, s in scores.items():
    print(f"{nombre:<18} {np.round(s, 4).tolist()}   media = {s.mean():.4f}, desv. = {s.std():.4f}")
mejor = max(scores, key=lambda k: scores[k].mean())
print(f"\nMejor accuracy promedio: {mejor} ({scores[mejor].mean():.4f})")
print(f"Diferencia entre el mejor y el peor promedio: {max(s.mean() for s in scores.values()) - min(s.mean() for s in scores.values()):.4f} "
      f"(equivale a {150 * (max(s.mean() for s in scores.values()) - min(s.mean() for s in scores.values())):.1f} flores de 150)")

# ---- Guardar los scores para la Actividad 34 (prueba de Friedman) -------------------
with open(os.path.join(BASE, 'scores.json'), 'w') as f:
    json.dump({k: [float(x) for x in v] for k, v in scores.items()}, f, indent=2)
print("\n=== Listas para copiar en la Actividad 34 ===")
print(f"scores_nb  = {[round(float(x), 4) for x in scores_nb]}")
print(f"scores_svm = {[round(float(x), 4) for x in scores_svm]}")
print(f"scores_dt  = {[round(float(x), 4) for x in scores_dt]}")

# ---- Extensión 1: otras métricas en las mismas particiones --------------------------
print("\n=== Extensión 1: accuracy y F1 macro (cv = 5) ===")
filas = []
for nombre, modelo in (('GaussianNB', GaussianNB()), ('SVC', SVC()),
                       ('Árbol de decisión', DecisionTreeClassifier(random_state=0))):
    r = cross_validate(modelo, X, y, cv=5, scoring=['accuracy', 'f1_macro'])
    filas.append((nombre, r['test_accuracy'].mean(), r['test_f1_macro'].mean(), r['fit_time'].mean() * 1000))
print(pd.DataFrame(filas, columns=['Modelo', 'Accuracy', 'F1 macro', 'Tiempo de ajuste (ms)']).round(4).to_string(index=False))

# ---- Extensión 2: validación cruzada repetida (10 x 5 particiones) ------------------
print("\n=== Extensión 2: validación cruzada repetida (10 repeticiones de 5 particiones = 50 scores) ===")
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
repetidos = {nombre: cross_val_score(modelo, X, y, cv=rcv)
             for nombre, modelo in (('GaussianNB', GaussianNB()), ('SVC', SVC()),
                                    ('Árbol de decisión', DecisionTreeClassifier(random_state=0)))}
for nombre, s in repetidos.items():
    print(f"{nombre:<18} media = {s.mean():.4f}, desv. = {s.std():.4f}, mín = {s.min():.4f}, máx = {s.max():.4f}")

# ---- Extensión 3: el árbol con distintas semillas-------------------------------------------
medias = [cross_val_score(DecisionTreeClassifier(random_state=s), X, y, cv=5).mean() for s in range(20)]
print("\n=== Extensión 3: árbol de decisión con 20 semillas distintas (cv = 5) ===")
print(f"Accuracy promedio: media = {np.mean(medias):.4f}, mín = {min(medias):.4f}, máx = {max(medias):.4f}")

# ---- Figuras --------------------------------------------------------------------------
colores = ['#0550AE', '#1A7F37', '#CF222E']
fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
for e, datos, titulo in ((ejes[0], scores, 'Validación cruzada (cv = 5): 5 scores'),
                         (ejes[1], repetidos, 'Validación cruzada repetida: 50 scores')):
    caja = e.boxplot(list(datos.values()), tick_labels=list(datos.keys()), patch_artist=True, widths=0.5)
    for parche, c in zip(caja['boxes'], colores):
        parche.set_facecolor(c)
        parche.set_alpha(0.35)
    for i, (k, v) in enumerate(datos.items(), start=1):
        e.scatter(np.random.default_rng(1).normal(i, 0.05, len(v)), v, s=14, color=colores[i - 1], zorder=3)
        e.scatter([i], [np.mean(v)], marker='D', color='black', zorder=4)
    e.set_title(titulo, fontsize=10)
    e.grid(axis='y', alpha=0.3)
ejes[0].set_ylabel('Accuracy')
guardar('scores.png')
