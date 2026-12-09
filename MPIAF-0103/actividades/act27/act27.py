# =============================================================================
# Actividad 27: Actualizando creencias con evidencia: de la teoría a la práctica
# Tema 4.1 (actividad integradora): predicción de fallas de una bomba industrial
# Ejecutar: python act27.py   (figura en img/; también funciona en Google Colab)
# =============================================================================
import os

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np

SEMILLA = 42
BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)


def actualizar(previa, p_e_dado_h, p_e_dado_no_h):
    """Un paso de Bayes: devuelve P(H|E) a partir de P(H), P(E|H) y P(E|¬H)."""
    evidencia = p_e_dado_h * previa + p_e_dado_no_h * (1 - previa)   # P(E)
    return p_e_dado_h * previa / evidencia


# Hipótesis H: la bomba fallará en los próximos 30 días.
previa = 0.04                              # P(H): tasa histórica de fallas a 30 días
sensores = {'vibración alta': (0.80, 0.10),     # (P(E|H), P(E|¬H))
            'temperatura alta': (0.70, 0.15)}

creencia = [previa]
print("Previa P(falla) =", previa)
for nombre, (verosimilitud, falsa_alarma) in sensores.items():
    nueva = actualizar(creencia[-1], verosimilitud, falsa_alarma)
    print(f"Evidencia '{nombre}': P(falla | evidencia) = {nueva:.4f}  (era {creencia[-1]:.4f})")
    creencia.append(nueva)

# Verificación por simulación de 2 000 000 de bombas (sensores independientes dado H o ¬H)
rng = np.random.default_rng(SEMILLA)
n = 2_000_000
falla = rng.random(n) < previa
e1 = np.where(falla, rng.random(n) < 0.80, rng.random(n) < 0.10)
e2 = np.where(falla, rng.random(n) < 0.70, rng.random(n) < 0.15)
print(f"Simulación: P(falla | ambas señales) = {falla[e1 & e2].mean():.4f}  (teórica: {creencia[-1]:.4f})")

# Figura
etiquetas = ['Previa', '+ vibración\nalta', '+ temperatura\nalta']
barras = plt.bar(etiquetas, np.array(creencia) * 100, color=['#8C959F', '#0550AE', '#0550AE'])
for b, v in zip(barras, creencia):
    plt.text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f'{v:.1%}', ha='center')
plt.axhline(50, color='#CF222E', ls='--', lw=1)
plt.text(2.45, 51.5, 'umbral de decisión (50 %)', color='#CF222E', ha='right', fontsize=9)
plt.ylabel('Probabilidad de falla en 30 días (%)')
plt.ylim(0, 100)
plt.title('Actualización de la creencia con cada señal')
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'img', 'creencia.png'), dpi=150)
if EN_NOTEBOOK:
    plt.show()
plt.close()
