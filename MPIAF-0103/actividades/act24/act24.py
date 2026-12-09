# =============================================================================
# Actividad 24: Aplicando el razonamiento bayesiano
# Tema 4.1 (subtema 2): Teorema de Bayes aplicado a la detección de fraude
# Ejecutar: python act24.py   (figuras en img/; también funciona en Google Colab)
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


def bayes(previa, verosimilitud, falsa_alarma):
    """Teorema de Bayes con una hipótesis H (fraude) y su complemento.
    previa = P(H), verosimilitud = P(E|H), falsa_alarma = P(E|¬H).
    Devuelve los pasos del cálculo: evidencia P(E) y posterior P(H|E)."""
    conjunta_h = verosimilitud * previa              # P(E|H) P(H)
    conjunta_nh = falsa_alarma * (1 - previa)        # P(E|¬H) P(¬H)
    evidencia = conjunta_h + conjunta_nh             # P(E), probabilidad total
    posterior = conjunta_h / evidencia               # P(H|E)
    return {'P(E|H)P(H)': conjunta_h, 'P(E|¬H)P(¬H)': conjunta_nh,
            'P(E)': evidencia, 'P(H|E)': posterior}


# ---- Paso 1: identificar los elementos del teorema ---------------------------
# H: la transacción es fraudulenta.   E: el sistema genera una alerta.
P_FRAUDE = 0.002        # probabilidad previa P(H): 0.2 % de las transacciones son fraude
P_ALERTA_FRAUDE = 0.95  # verosimilitud P(E|H): el sistema alerta el 95 % de los fraudes
P_ALERTA_LEGIT = 0.03   # P(E|¬H): alerta falsa en el 3 % de las transacciones legítimas

# ---- Pasos 2 a 4: cálculo paso a paso ---------------------------------------
paso = bayes(P_FRAUDE, P_ALERTA_FRAUDE, P_ALERTA_LEGIT)
print("=== Cálculo paso a paso ===")
print(f"Paso 1  P(H) = {P_FRAUDE},  P(¬H) = {1 - P_FRAUDE},  P(E|H) = {P_ALERTA_FRAUDE},  P(E|¬H) = {P_ALERTA_LEGIT}")
print(f"Paso 2  P(E|H) P(H)   = {P_ALERTA_FRAUDE} × {P_FRAUDE} = {paso['P(E|H)P(H)']:.5f}")
print(f"        P(E|¬H) P(¬H) = {P_ALERTA_LEGIT} × {1 - P_FRAUDE} = {paso['P(E|¬H)P(¬H)']:.5f}")
print(f"Paso 3  P(E) = {paso['P(E|H)P(H)']:.5f} + {paso['P(E|¬H)P(¬H)']:.5f} = {paso['P(E)']:.5f}")
print(f"Paso 4  P(H|E) = {paso['P(E|H)P(H)']:.5f} / {paso['P(E)']:.5f} = {paso['P(H|E)']:.4f}  ({paso['P(H|E)']:.2%})")

# Comprobación con frecuencias naturales: 100 000 transacciones
N = 100_000
fraudes = N * P_FRAUDE
detectados = fraudes * P_ALERTA_FRAUDE
falsas = (N - fraudes) * P_ALERTA_LEGIT
print(f"\nCon {N:,} transacciones: {fraudes:.0f} fraudes, {detectados:.0f} detectados, "
      f"{falsas:.0f} alertas falsas")
print(f"De {detectados + falsas:.0f} alertas, {detectados:.0f} son fraude: {detectados / (detectados + falsas):.4f}")

# ---- Sensibilidad a la probabilidad previa ------------------------------------
previas = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.10]
tabla = pd.DataFrame({'P(H)': previas,
                      'P(H|E)': [bayes(p, P_ALERTA_FRAUDE, P_ALERTA_LEGIT)['P(H|E)'] for p in previas]})
tabla['Aumento'] = tabla['P(H|E)'] / tabla['P(H)']
print("\n=== Sensibilidad a la probabilidad previa ===")
print(tabla.round(4).to_string(index=False))

# ---- Actualización con alertas sucesivas ---------------------------------------
# La posterior de una alerta es la previa de la siguiente (se supone que las alertas son
# independientes entre sí dado que la transacción es o no fraude).
creencia = [P_FRAUDE]
for _ in range(3):
    creencia.append(bayes(creencia[-1], P_ALERTA_FRAUDE, P_ALERTA_LEGIT)['P(H|E)'])
print("\n=== Alertas sucesivas ===")
for k, p in enumerate(creencia):
    print(f"Después de {k} alerta(s): P(fraude) = {p:.4f}")

# ---- Verificación por simulación -----------------------------------------------
rng = np.random.default_rng(SEMILLA)
n = 5_000_000
fraude = rng.random(n) < P_FRAUDE
alerta = np.where(fraude, rng.random(n) < P_ALERTA_FRAUDE, rng.random(n) < P_ALERTA_LEGIT)
print(f"\nSimulación ({n:,} transacciones): P(H|E) = {fraude[alerta].mean():.4f}  "
      f"(teórica: {paso['P(H|E)']:.4f})")

# ---- Figuras --------------------------------------------------------------------
x = np.linspace(0.0005, 0.20, 400)
y = [bayes(p, P_ALERTA_FRAUDE, P_ALERTA_LEGIT)['P(H|E)'] for p in x]
plt.figure(figsize=(6.2, 3.8))
plt.plot(x * 100, np.array(y) * 100, color='#0550AE', lw=2)
plt.scatter([P_FRAUDE * 100], [paso['P(H|E)'] * 100], color='#CF222E', zorder=3)
plt.annotate(f"Caso del reporte: {paso['P(H|E)']:.1%}", (P_FRAUDE * 100, paso['P(H|E)'] * 100),
             xytext=(4, 28), arrowprops=dict(arrowstyle='->'))
plt.xlabel('Probabilidad previa de fraude P(H) (%)')
plt.ylabel('Probabilidad posterior P(H|E) (%)')
plt.title('Efecto de la probabilidad previa en la posterior')
plt.grid(alpha=0.3)
guardar('sensibilidad.png')

plt.figure(figsize=(6.2, 3.8))
etiquetas = ['Previa', '1 alerta', '2 alertas', '3 alertas']
barras = plt.bar(etiquetas, np.array(creencia) * 100, color=['#8C959F', '#0550AE', '#0550AE', '#0550AE'])
for b, v in zip(barras, creencia):
    plt.text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f'{v:.1%}', ha='center')
plt.ylabel('Probabilidad de fraude (%)')
plt.ylim(0, 110)
plt.title('Actualización de la creencia con alertas sucesivas')
plt.grid(axis='y', alpha=0.3)
guardar('alertas.png')
