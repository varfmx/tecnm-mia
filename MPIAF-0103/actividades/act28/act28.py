# =============================================================================
# Actividad 28: Cálculo manual de probabilidades en Naive Bayes
# Tema 4.2: clasificación de una instancia del Weather Dataset (Tabla 2.2)
# Ejecutar: python act28.py   (figura en img/; también funciona en Google Colab)
# =============================================================================
import os
from fractions import Fraction

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

pd.set_option('display.width', 120)
BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)

# ---- Weather Dataset (Tabla 2.2 del cuaderno de trabajo) ----------------------
datos = pd.DataFrame([
    ('Sunny', 'Hot', 'High', False, 'No'),      ('Sunny', 'Hot', 'High', True, 'No'),
    ('Overcast', 'Hot', 'High', False, 'Yes'),  ('Rainy', 'Mild', 'High', False, 'Yes'),
    ('Rainy', 'Cool', 'Normal', False, 'Yes'),  ('Rainy', 'Cool', 'Normal', True, 'No'),
    ('Overcast', 'Cool', 'Normal', True, 'Yes'), ('Sunny', 'Mild', 'High', False, 'No'),
    ('Sunny', 'Cool', 'Normal', False, 'Yes'),  ('Rainy', 'Mild', 'Normal', False, 'Yes'),
    ('Sunny', 'Mild', 'Normal', True, 'Yes'),   ('Overcast', 'Mild', 'High', True, 'Yes'),
    ('Overcast', 'Hot', 'Normal', False, 'Yes'), ('Rainy', 'Mild', 'High', True, 'No'),
], columns=['Outlook', 'Temperature', 'Humidity', 'Windy', 'Play'])
datos['Windy'] = datos['Windy'].map({True: 'True', False: 'False'})

# Instancia a clasificar
nueva = {'Outlook': 'Sunny', 'Temperature': 'Cool', 'Humidity': 'High', 'Windy': 'True'}
atributos = list(nueva)
clases = ['Yes', 'No']
N = len(datos)

# ---- Paso 1: probabilidades a priori ------------------------------------------
print("=== Paso 1: probabilidades a priori ===")
priori = {}
for c in clases:
    n_c = int((datos['Play'] == c).sum())
    priori[c] = Fraction(n_c, N)
    print(f"P(Play={c}) = {n_c}/{N} = {float(priori[c]):.4f}")

# ---- Paso 2: probabilidades condicionales de cada atributo dada la clase ------
print("\n=== Paso 2: probabilidades condicionales ===")
condicional = {c: {} for c in clases}
for c in clases:
    sub = datos[datos['Play'] == c]
    for a in atributos:
        k = int((sub[a] == nueva[a]).sum())
        condicional[c][a] = Fraction(k, len(sub))
        print(f"P({a}={nueva[a]} | Play={c}) = {k}/{len(sub)} = {float(condicional[c][a]):.4f}")

# ---- Paso 3: producto Naive Bayes (numerador del teorema de Bayes) ------------
print("\n=== Paso 3: puntuación de cada clase (verosimilitud x a priori) ===")
puntuacion = {}
for c in clases:
    puntuacion[c] = priori[c]
    for a in atributos:
        puntuacion[c] *= condicional[c][a]
    factores = ' x '.join(str(condicional[c][a]) for a in atributos)
    print(f"Puntuación({c}) = {priori[c]} x {factores} = {puntuacion[c]} = {float(puntuacion[c]):.6f}")

# ---- Paso 4: decisión MAP y probabilidades posteriores normalizadas ------------
total = sum(puntuacion.values())
posterior = {c: puntuacion[c] / total for c in clases}
print("\n=== Paso 4: decisión MAP ===")
print(f"Suma de puntuaciones (proporcional a P(x)) = {float(total):.6f}")
for c in clases:
    print(f"P(Play={c} | x) = {float(puntuacion[c]):.6f} / {float(total):.6f} = {float(posterior[c]):.4f}")
clase_map = max(posterior, key=posterior.get)
print(f"Clase asignada (MAP): Play = {clase_map}")

# ---- Extensión 1: verificación con scikit-learn -------------------------------
codificador = OrdinalEncoder()
X = codificador.fit_transform(datos[atributos]).astype(int)
modelo = CategoricalNB(alpha=1e-10)           # alpha casi cero: sin suavizado, igual que el cálculo manual
modelo.fit(X, datos['Play'])
x_nueva = codificador.transform(pd.DataFrame([nueva])).astype(int)
prob = dict(zip(modelo.classes_, modelo.predict_proba(x_nueva)[0]))
print("\n=== Verificación con CategoricalNB (alpha ~ 0) ===")
print(f"P(Play=Yes | x) = {prob['Yes']:.4f},  P(Play=No | x) = {prob['No']:.4f},  predicción: {modelo.predict(x_nueva)[0]}")

# ---- Extensión 2: suavizado de Laplace (alpha = 1) ----------------------------
valores = {a: datos[a].nunique() for a in atributos}
print("\n=== Extensión: suavizado de Laplace (alpha = 1) ===")
laplace = {}
for c in clases:
    sub = datos[datos['Play'] == c]
    laplace[c] = float(priori[c])
    for a in atributos:
        laplace[c] *= ((sub[a] == nueva[a]).sum() + 1) / (len(sub) + valores[a])
suma = sum(laplace.values())
for c in clases:
    print(f"Puntuación({c}) = {laplace[c]:.6f};  P(Play={c} | x) = {laplace[c] / suma:.4f}")

# ---- Extensión 3: peso de cada atributo en la decisión ------------------------
print("\n=== Razón de verosimilitud por atributo: P(a | Yes) / P(a | No) ===")
for a in atributos:
    razon = float(condicional['Yes'][a] / condicional['No'][a])
    print(f"{a} = {nueva[a]:<7}: {razon:.3f}")
print(f"Razón de a priori P(Yes)/P(No) = {float(priori['Yes'] / priori['No']):.3f}")

# ---- Figura -------------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.6))
ejes[0].bar(clases, [float(puntuacion[c]) for c in clases], color=['#0550AE', '#CF222E'])
for i, c in enumerate(clases):
    ejes[0].text(i, float(puntuacion[c]) + 0.0004, f'{float(puntuacion[c]):.4f}', ha='center')
ejes[0].set_title('Puntuación sin normalizar')
ejes[0].set_ylabel('P(x | Play) P(Play)')
ejes[1].bar(clases, [float(posterior[c]) * 100 for c in clases], color=['#0550AE', '#CF222E'])
for i, c in enumerate(clases):
    ejes[1].text(i, float(posterior[c]) * 100 + 1.5, f'{float(posterior[c]):.1%}', ha='center')
ejes[1].set_title('Probabilidad posterior')
ejes[1].set_ylabel('P(Play | x) (%)')
ejes[1].set_ylim(0, 100)
for e in ejes:
    e.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'img', 'posterior.png'), dpi=150)
if EN_NOTEBOOK:
    plt.show()
plt.close()
