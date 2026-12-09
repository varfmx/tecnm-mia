# =============================================================================
# Actividad 29: Implementación del clasificador Naive Bayes en Python
# Tema 4.2: GaussianNB con scikit-learn (código base con Iris y análisis con Breast Cancer)
# Ejecutar: python act29.py   (figuras en img/; también funciona en Google Colab)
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
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


# ---- Parte 1: código base del documento (Iris) --------------------------------
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
modelo = GaussianNB()
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)
print("=== Parte 1: código base con Iris ===")
print("Accuracy:", accuracy_score(y_test, y_pred))

# ---- Parte 2: Breast Cancer ----------------------------------------------------
# Paso 1: cargar el dataset. 569 pacientes, 30 variables numéricas continuas (medidas de
# núcleos celulares); clase 0 = maligno, clase 1 = benigno.
datos = load_breast_cancer()
X, y = datos.data, datos.target
nombres = list(datos.target_names)                       # ['malignant', 'benign']
print("\n=== Parte 2: Breast Cancer ===")
print(f"Instancias: {X.shape[0]}, variables: {X.shape[1]}, valores faltantes: {int(np.isnan(X).sum())}")
print("Clases:", {str(n): int(c) for n, c in zip(nombres, np.bincount(y))})

# Paso 2: dividir en entrenamiento (70 %) y prueba (30 %), conservando la proporción de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEMILLA, stratify=y)
print(f"Entrenamiento: {len(y_train)}, prueba: {len(y_test)}")

# Paso 3: entrenar GaussianNB (las variables son continuas)
nb = GaussianNB().fit(X_train, y_train)
y_pred = nb.predict(X_test)
prob = nb.predict_proba(X_test)                          # columnas: [P(maligno|x), P(benigno|x)]

# Paso 4: métricas
print("\n=== Métricas en el conjunto de prueba (GaussianNB) ===")
print(f"Accuracy:   {accuracy_score(y_test, y_pred):.4f}")
print(f"AUC-ROC:    {roc_auc_score(y_test, prob[:, 1]):.4f}")
print(f"Log-loss:   {log_loss(y_test, prob):.4f}")
print(f"Brier:      {brier_score_loss(y_test, prob[:, 1]):.4f}")
cm = confusion_matrix(y_test, y_pred)
print("\nMatriz de confusión (filas = real, columnas = predicho):")
print(pd.DataFrame(cm, index=[f'real {n}' for n in nombres], columns=[f'pred {n}' for n in nombres]))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=nombres, digits=4))

# ---- Análisis crítico ----------------------------------------------------------
# (a) Comparación con una línea base y con un modelo alternativo (validación cruzada de 5 particiones)
print("=== Comparación con alternativas (validación cruzada estratificada de 5 particiones) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
modelos = {'Mayoría (línea base)': DummyClassifier(strategy='most_frequent'),
           'GaussianNB': GaussianNB(),
           'Regresión logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
filas = []
for nombre, m in modelos.items():
    acc = cross_val_score(m, X, y, cv=cv, scoring='accuracy')
    auc = cross_val_score(m, X, y, cv=cv, scoring='roc_auc')
    filas.append((nombre, acc.mean(), acc.std(), auc.mean()))
print(pd.DataFrame(filas, columns=['Modelo', 'Accuracy', 'Desv.', 'AUC-ROC']).round(4).to_string(index=False))

# (b) Supuesto de independencia: ¿qué tan correlacionadas están las variables?
corr = np.corrcoef(X, rowvar=False)
triangulo = np.abs(corr[np.triu_indices_from(corr, k=1)])
print("\n=== Supuesto de independencia ===")
print(f"Pares de variables: {len(triangulo)}; |r| medio = {triangulo.mean():.3f}")
print(f"Pares con |r| > 0.9: {(triangulo > 0.9).sum()};  pares con |r| > 0.7: {(triangulo > 0.7).sum()}")
i, j = np.unravel_index(np.argmax(np.abs(np.triu(corr, k=1))), corr.shape)
print(f"Mayor correlación: {datos.feature_names[i]} y {datos.feature_names[j]}: r = {corr[i, j]:.3f}")

# (c) Confianza de las probabilidades
p_clase = prob.max(axis=1)
seguras = p_clase > 0.99
print("\n=== Confianza de las probabilidades ===")
print(f"Predicciones con probabilidad > 0.99: {seguras.sum()} de {len(p_clase)} "
      f"({seguras.mean():.1%}); accuracy en ellas: {(y_pred[seguras] == y_test[seguras]).mean():.4f}")
errores = np.where(y_pred != y_test)[0]
for k in errores:
    print(f"Error: real {nombres[y_test[k]]}, predicho {nombres[y_pred[k]]} con probabilidad {p_clase[k]:.4f}")

# (d) Umbral de decisión: el error más costoso es no detectar un tumor maligno
print("\n=== Umbral de decisión sobre P(maligno | x) ===")
print("Umbral  Malignos no detectados  Benignos marcados como malignos")
for umbral in (0.5, 0.1, 0.01, 0.001):
    marcado_maligno = prob[:, 0] >= umbral
    fn = int(((y_test == 0) & ~marcado_maligno).sum())
    fp = int(((y_test == 1) & marcado_maligno).sum())
    print(f"{umbral:<7} {fn:>22} {fp:>33}")

# ---- Figuras ---------------------------------------------------------------------
plt.figure(figsize=(4.6, 3.8))
plt.imshow(cm, cmap='Blues')
for a in range(2):
    for b in range(2):
        plt.text(b, a, cm[a, b], ha='center', va='center', fontsize=16,
                 color='white' if cm[a, b] > cm.max() / 2 else 'black')
plt.xticks([0, 1], nombres)
plt.yticks([0, 1], nombres, rotation=90, va='center')
plt.xlabel('Clase predicha')
plt.ylabel('Clase real')
plt.title('Matriz de confusión (GaussianNB)')
guardar('matriz_confusion.png')

plt.figure(figsize=(6.2, 3.6))
plt.hist(prob[y_test == 0, 0], bins=20, range=(0, 1), alpha=0.7, label='Real: maligno', color='#CF222E')
plt.hist(prob[y_test == 1, 0], bins=20, range=(0, 1), alpha=0.7, label='Real: benigno', color='#0550AE')
plt.xlabel('P(maligno | x) predicha por GaussianNB')
plt.ylabel('Número de pacientes')
plt.yscale('log')
plt.legend()
plt.title('Distribución de las probabilidades predichas')
guardar('probabilidades.png')

plt.figure(figsize=(5.2, 4.2))
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
for etiqueta, m in (('GaussianNB', nb), ('Regresión logística', lr)):
    p = m.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f'{etiqueta} (AUC = {roc_auc_score(y_test, p):.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
plt.xlabel('Tasa de falsos positivos')
plt.ylabel('Tasa de verdaderos positivos')
plt.title('Curva ROC (clase positiva: benigno)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
guardar('roc.png')
