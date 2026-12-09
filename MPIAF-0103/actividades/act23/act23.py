# =============================================================================
# Actividad 23: Comprendiendo dependencias entre eventos
# Tema 4.1 (subtema 1): probabilidad condicional, cuadro de doble entrada y diagrama de árbol
# Ejecutar: python act23.py   (también funciona pegado en una celda de Google Colab)
# =============================================================================
import numpy as np
import pandas as pd

pd.set_option('display.width', 120)
SEMILLA = 42


def condicional(conjunta, marginal):
    """P(A|B) = P(A ∩ B) / P(B)  (ecuación 4.1 del documento fuente)."""
    return conjunta / marginal


# ---- Ejercicio 1: cuadro de doble entrada (diagnóstico médico) ---------------
# 1000 personas: 100 tienen la enfermedad; la prueba da positivo en 90 de ellas
# y también en 45 de las 900 sanas.
frecuencias = pd.DataFrame({'Positivo': [90, 45], 'Negativo': [10, 855]},
                           index=['Enferma', 'Sana'])
tabla = frecuencias.copy()
tabla['Total'] = tabla.sum(axis=1)
tabla.loc['Total'] = tabla.sum()
N = tabla.loc['Total', 'Total']

print("=== Ejercicio 1: cuadro de doble entrada ===")
print(tabla)

p_e = tabla.loc['Enferma', 'Total'] / N                  # P(E)
p_pos = tabla.loc['Total', 'Positivo'] / N               # P(+)
p_e_y_pos = tabla.loc['Enferma', 'Positivo'] / N         # P(E ∩ +)
print(f"\nP(E) = {p_e:.4f}   P(+) = {p_pos:.4f}   P(E ∩ +) = {p_e_y_pos:.4f}")
print(f"P(+|E)  = {condicional(p_e_y_pos, p_e):.4f}   (sensibilidad: de los enfermos, ¿cuántos dan positivo?)")
print(f"P(E|+)  = {condicional(p_e_y_pos, p_pos):.4f}   (de los positivos, ¿cuántos están enfermos?)")
print(f"P(+|¬E) = {frecuencias.loc['Sana', 'Positivo'] / tabla.loc['Sana', 'Total']:.4f}   (falsos positivos)")
print(f"P(E|-)  = {frecuencias.loc['Enferma', 'Negativo'] / tabla.loc['Total', 'Negativo']:.4f}   (enfermo aun con prueba negativa)")

# ¿Son independientes? Si lo fueran, P(E ∩ +) sería igual a P(E) P(+)
print(f"\nSi E y + fueran independientes: P(E) P(+) = {p_e * p_pos:.4f}  (real: {p_e_y_pos:.4f})")
print(f"P(E|+) = {condicional(p_e_y_pos, p_pos):.4f} frente a P(E) = {p_e:.4f}: el resultado de la prueba cambia la probabilidad")

# ---- Ejercicio 2: diagrama de árbol (falla de componentes) -------------------
# El proveedor A surte el 70 % de los componentes y el B el 30 %.
# Probabilidad de falla antes de 1000 h: 3 % con A y 8 % con B.
p_prov = {'A': 0.70, 'B': 0.30}
p_falla_dado = {'A': 0.03, 'B': 0.08}

conjunta = pd.DataFrame({'Falla': {p: p_prov[p] * p_falla_dado[p] for p in p_prov},
                         'No falla': {p: p_prov[p] * (1 - p_falla_dado[p]) for p in p_prov}})
p_falla = conjunta['Falla'].sum()

print("\n=== Ejercicio 2: diagrama de árbol ===")
print("Probabilidades conjuntas (producto de las ramas del árbol):")
print(conjunta.round(4))
print(f"\nP(Falla) = {p_falla:.4f}   (suma de las ramas que terminan en falla)")
for p in p_prov:
    print(f"P({p}|Falla) = {condicional(conjunta.loc[p, 'Falla'], p_falla):.4f}   "
          f"[P({p}) = {p_prov[p]:.2f}, P(Falla|{p}) = {p_falla_dado[p]:.2f}]")

# ---- Verificación por simulación ---------------------------------------------
rng = np.random.default_rng(SEMILLA)
n = 1_000_000
enferma = rng.random(n) < p_e
positivo = np.where(enferma, rng.random(n) < 0.90, rng.random(n) < 0.05)
print(f"\n=== Simulación ({n:,} repeticiones) ===")
print(f"P(E|+) simulada = {enferma[positivo].mean():.4f}   (teórica: {condicional(p_e_y_pos, p_pos):.4f})")

proveedor_a = rng.random(n) < p_prov['A']
falla = np.where(proveedor_a, rng.random(n) < p_falla_dado['A'], rng.random(n) < p_falla_dado['B'])
print(f"P(A|Falla) simulada = {proveedor_a[falla].mean():.4f}   (teórica: {condicional(conjunta.loc['A', 'Falla'], p_falla):.4f})")
