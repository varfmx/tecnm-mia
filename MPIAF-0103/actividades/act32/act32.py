# =============================================================================
# Actividad 32: Ejemplo básico de validación de un modelo bayesiano con el dataset Iris
# Tema 4.4: accuracy y log-loss de GaussianNB, y análisis de su confiabilidad
# Ejecutar: python act32.py   (figuras en img/; también funciona en Google Colab)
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
from scipy.stats import binomtest
from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             roc_auc_score)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)


def guardar(nombre):
    """Guarda la figura actual en la carpeta img/ y la muestra si se ejecuta en un notebook."""
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'img', nombre), dpi=150)
    if EN_NOTEBOOK:
        plt.show()
    plt.close()


# ---- Código base del documento (ejemplo_accuracy_log_loss.py) -------------------
# Datos
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Modelo bayesiano
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

# Evaluación
print("=== Código base ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Log-loss:", log_loss(y_test, y_proba))

# ---- Extensión 1: ¿qué significa accuracy = 1.0? ---------------------------------
n_test = len(y_test)
ic = binomtest(int((y_pred == y_test).sum()), n_test).proportion_ci(confidence_level=0.95, method='exact')
print("\n=== Extensión 1: significado de accuracy = 1.0 ===")
print(f"Instancias de prueba: {n_test}; cada error restaría {1 / n_test:.4f} al accuracy")
print(f"Intervalo de confianza exacto del 95 % para el accuracy: [{ic.low:.4f}, {ic.high:.4f}]")

# Se repite la partición con 200 semillas distintas
accs, losses = [], []
for semilla in range(200):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=semilla)
    m = GaussianNB().fit(a, c)
    accs.append(accuracy_score(d, m.predict(b)))
    losses.append(log_loss(d, m.predict_proba(b), labels=[0, 1, 2]))
accs, losses = np.array(accs), np.array(losses)
print(f"200 particiones 70/30: accuracy medio = {accs.mean():.4f} (desv. {accs.std():.4f}), "
      f"mín = {accs.min():.4f}, máx = {accs.max():.4f}")
print(f"Particiones con accuracy = 1.0: {(accs == 1.0).sum()} de 200 ({(accs == 1.0).mean():.1%})")
print(f"Log-loss medio = {losses.mean():.4f} (desv. {losses.std():.4f}), mín = {losses.min():.4f}, máx = {losses.max():.4f}")

# ---- Extensión 2: ¿qué implica log-loss = 0.0448? --------------------------------
p_clase_real = y_proba[np.arange(n_test), y_test]            # probabilidad asignada a la clase correcta
print("\n=== Extensión 2: significado de log-loss = 0.0448 ===")
print(f"Probabilidad media asignada a la clase correcta: {p_clase_real.mean():.4f}")
print(f"Probabilidad mínima asignada a la clase correcta: {p_clase_real.min():.4f}")
print(f"Instancias con probabilidad correcta < 0.99: {(p_clase_real < 0.99).sum()} de {n_test}")
print(f"Log-loss de una predicción al azar (1/3 por clase): {np.log(3):.4f}")
print(f"exp(-log-loss) = {np.exp(-log_loss(y_test, y_proba)):.4f}  (probabilidad geométrica media de la clase correcta)")

# ---- Extensión 3: más métricas -----------------------------------------------------
print("\n=== Extensión 3: otras métricas ===")
print(f"F1 macro: {f1_score(y_test, y_pred, average='macro'):.4f}")
print(f"AUC-ROC (uno contra el resto): {roc_auc_score(y_test, y_proba, multi_class='ovr'):.4f}")
brier = np.mean(np.sum((y_proba - np.eye(3)[y_test]) ** 2, axis=1))
print(f"Brier score multiclase: {brier:.4f}")
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))

# ---- Extensión 4: sobreajuste y comparación entrenamiento/prueba ---------------------
print("\n=== Extensión 4: entrenamiento frente a prueba (partición con random_state = 0) ===")
arbol = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
for nombre, mod in (('GaussianNB', model), ('Árbol de decisión', arbol)):
    acc_tr, acc_te = mod.score(X_train, y_train), mod.score(X_test, y_test)
    print(f"{nombre:<18} accuracy entrenamiento = {acc_tr:.4f}, prueba = {acc_te:.4f}")
print(f"GaussianNB: log-loss entrenamiento = {log_loss(y_train, model.predict_proba(X_train)):.4f}, "
      f"prueba = {log_loss(y_test, y_proba):.4f}")
cv = cross_validate(GaussianNB(), X, y, cv=5, scoring=['accuracy', 'neg_log_loss'])
print(f"Validación cruzada (5 particiones): accuracy = {cv['test_accuracy'].mean():.4f} "
      f"(desv. {cv['test_accuracy'].std():.4f}), log-loss = {-cv['test_neg_log_loss'].mean():.4f}")

# ---- Figuras ------------------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.6))
ejes[0].hist(accs, bins=np.arange(0.80, 1.0001, 1 / 45) - 1 / 90, color='#0550AE', edgecolor='white')
ejes[0].axvline(1.0, color='#CF222E', ls='--')
ejes[0].text(0.995, ejes[0].get_ylim()[1] * 0.9, 'random_state = 0', color='#CF222E', ha='right', fontsize=8)
ejes[0].set_xlabel('Accuracy en el conjunto de prueba')
ejes[0].set_ylabel('Número de particiones')
ejes[0].set_title('Accuracy en 200 particiones 70/30')
ejes[1].hist(losses, bins=25, color='#0550AE', edgecolor='white')
ejes[1].axvline(log_loss(y_test, y_proba), color='#CF222E', ls='--')
ejes[1].set_xlabel('Log-loss en el conjunto de prueba')
ejes[1].set_title('Log-loss en 200 particiones')
for e in ejes:
    e.grid(axis='y', alpha=0.3)
guardar('variabilidad.png')

orden = np.argsort(p_clase_real)
plt.figure(figsize=(7, 3.4))
plt.bar(range(n_test), p_clase_real[orden], color='#0550AE')
plt.axhline(1.0, color='k', lw=0.6)
plt.ylim(0.9, 1.005)
plt.xlabel('Instancias de prueba (ordenadas)')
plt.ylabel('P(clase correcta)')
plt.title('Probabilidad asignada a la clase correcta (eje vertical desde 0.9)')
plt.grid(axis='y', alpha=0.3)
guardar('probabilidad_correcta.png')
