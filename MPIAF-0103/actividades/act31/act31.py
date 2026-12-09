# =============================================================================
# Actividad 31: Diagnóstico médico con probabilidades posteriores
# Tema 4.3: Teorema de Bayes, interpretación y decisión bajo incertidumbre
# Ejecutar: python act31.py   (figuras en img/; también funciona en Google Colab)
# =============================================================================
import os

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np

BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)


def guardar(nombre):
    """Guarda la figura actual en la carpeta img/ y la muestra si se ejecuta en un notebook."""
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'img', nombre), dpi=150)
    if EN_NOTEBOOK:
        plt.show()
    plt.close()


def posterior_positivo(prevalencia, sensibilidad, especificidad):
    """P(cáncer | ⊕) con el Teorema de Bayes: devuelve (P(⊕), P(cáncer|⊕))."""
    evidencia = sensibilidad * prevalencia + (1 - especificidad) * (1 - prevalencia)
    return evidencia, sensibilidad * prevalencia / evidencia


# ---- Paso 1: probabilidades necesarias -------------------------------------------
p_cancer = 0.008 / 100          # 0.008 % de la población
p_no_cancer = 1 - p_cancer
p_pos_cancer = 0.98             # sensibilidad: positivo correcto
p_neg_cancer = 1 - p_pos_cancer
p_neg_no_cancer = 0.97          # especificidad: negativo correcto
p_pos_no_cancer = 1 - p_neg_no_cancer

print("=== Paso 1: probabilidades ===")
print(f"P(cáncer)      = {p_cancer:.5f}      P(¬cáncer)      = {p_no_cancer:.5f}")
print(f"P(⊕|cáncer)    = {p_pos_cancer:.2f}         P(⊝|cáncer)    = {p_neg_cancer:.2f}")
print(f"P(⊕|¬cáncer)   = {p_pos_no_cancer:.2f}         P(⊝|¬cáncer)   = {p_neg_no_cancer:.2f}")

# ---- Paso 2: Teorema de Bayes para cada hipótesis ----------------------------------
num_si = p_pos_cancer * p_cancer
num_no = p_pos_no_cancer * p_no_cancer
p_pos = num_si + num_no
post_si = num_si / p_pos
post_no = num_no / p_pos
print("\n=== Paso 2: Teorema de Bayes ===")
print(f"P(⊕|cáncer) P(cáncer)    = {num_si:.7f}")
print(f"P(⊕|¬cáncer) P(¬cáncer)  = {num_no:.7f}")
print(f"P(⊕) = {p_pos:.7f}")
print(f"1. P(cáncer | ⊕)   = {num_si:.7f} / {p_pos:.7f} = {post_si:.6f}  ({post_si:.4%})")
print(f"2. P(¬cáncer | ⊕)  = {num_no:.7f} / {p_pos:.7f} = {post_no:.6f}  ({post_no:.4%})")
print(f"Suma = {post_si + post_no:.1f}")

# ---- Paso 3: interpretación -------------------------------------------------------
print("\n=== Paso 3: interpretación ===")
print(f"De cada positivo, solo 1 de {1 / post_si:.0f} tiene cáncer")
n = 1_000_000
print(f"Con {n:,} personas: {n * p_cancer:.0f} con cáncer ({n * p_cancer * p_pos_cancer:.1f} dan positivo) y "
      f"{n * p_no_cancer:,.0f} sin cáncer ({n * p_no_cancer * p_pos_no_cancer:,.0f} dan positivo)")
razon_pos = p_pos_cancer / p_pos_no_cancer
print(f"Razón de verosimilitud del positivo: {razon_pos:.1f}  (multiplica las probabilidades a favor)")
num_neg = p_neg_cancer * p_cancer
post_neg_si = num_neg / (num_neg + p_neg_no_cancer * p_no_cancer)   # P(cáncer | ⊝)
print(f"Con resultado negativo: P(cáncer | ⊝) = {post_neg_si:.2e}  (casi descartado)")

# ---- Extensión 1: pruebas adicionales independientes ------------------------------
print("\n=== Extensión: pruebas adicionales positivas (supuestas independientes) ===")
creencia = [p_cancer]
for _ in range(3):
    creencia.append(posterior_positivo(creencia[-1], p_pos_cancer, p_neg_no_cancer)[1])
for k, p in enumerate(creencia):
    print(f"Después de {k} positivo(s): P(cáncer) = {p:.6f} ({p:.4%})")

# ---- Extensión 2: sensibilidad a la prevalencia -----------------------------------
print("\n=== Extensión: P(cáncer | ⊕) según la prevalencia ===")
for prev in (0.00008, 0.0008, 0.008, 0.05, 0.20):
    print(f"Prevalencia {prev:>8.3%}: P(cáncer | ⊕) = {posterior_positivo(prev, p_pos_cancer, p_neg_no_cancer)[1]:.4%}")

# ---- Figuras ------------------------------------------------------------------------
prev = np.logspace(-5, -0.3, 300)
ppv = [posterior_positivo(p, p_pos_cancer, p_neg_no_cancer)[1] for p in prev]
plt.figure(figsize=(6.4, 3.8))
plt.plot(prev * 100, np.array(ppv) * 100, color='#0550AE', lw=2)
for p, etiqueta in ((p_cancer, 'Caso del problema'), (0.008, 'Prevalencia 0.8 %')):
    v = posterior_positivo(p, p_pos_cancer, p_neg_no_cancer)[1] * 100
    plt.scatter([p * 100], [v], color='#CF222E', zorder=3)
    plt.annotate(f'{etiqueta}: {v:.2f}%', (p * 100, v), xytext=(8, -14), textcoords='offset points', fontsize=8)
plt.xscale('log')
plt.xlabel('Prevalencia de la enfermedad (%)')
plt.ylabel('P(cáncer | ⊕) (%)')
plt.title('Probabilidad posterior según la prevalencia')
plt.grid(alpha=0.3, which='both')
guardar('prevalencia.png')

plt.figure(figsize=(6.0, 3.6))
etiquetas = ['Previa', '1 positivo', '2 positivos', '3 positivos']
barras = plt.bar(etiquetas, np.array(creencia) * 100, color=['#8C959F', '#0550AE', '#0550AE', '#0550AE'])
for b, v in zip(barras, creencia):
    plt.text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f'{v:.2%}', ha='center', fontsize=9)
plt.ylabel('P(cáncer) (%)')
plt.ylim(0, 85)
plt.title('Efecto de pruebas positivas sucesivas')
plt.grid(axis='y', alpha=0.3)
guardar('pruebas_sucesivas.png')
