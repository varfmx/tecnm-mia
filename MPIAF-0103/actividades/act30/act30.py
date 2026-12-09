# =============================================================================
# Actividad 30: Construcción de una Red Bayesiana simple
# Tema 4.2: red Gripe-Tos-Fiebre con pgmpy (DAG, CPDs, verificación e inferencia)
# Ejecutar: python act30.py   (figura en img/)
# En Google Colab, instalar antes pgmpy en una celda aparte:  !pip install pgmpy
# =============================================================================
import os
import warnings

import matplotlib

# En Colab o Jupyter no existe __file__; ahí las figuras también se muestran en pantalla
EN_NOTEBOOK = '__file__' not in globals()
if not EN_NOTEBOOK:
    matplotlib.use('Agg')  # Como script, genera las figuras como archivos PNG sin abrir ventanas

warnings.filterwarnings('ignore', category=FutureWarning)  # avisos internos de pgmpy

import matplotlib.pyplot as plt
import networkx as nx
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

BASE = os.getcwd() if EN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, 'img'), exist_ok=True)

# ---- 1. Grafo dirigido acíclico (DAG) -------------------------------------------
# La gripe es la causa; la fiebre y la tos son sus efectos.
model = DiscreteBayesianNetwork([('Gripe', 'Fiebre'), ('Gripe', 'Tos')])
print("=== 1. DAG ===")
print("Nodos:", sorted(model.nodes()))
print("Aristas:", sorted(model.edges()))
print("¿Es acíclico?", nx.is_directed_acyclic_graph(model))
for nodo in ['Gripe', 'Fiebre', 'Tos']:
    print(f"Padres de {nodo}: {sorted(model.get_parents(nodo))}")

# ---- 2. Tablas de probabilidad condicional (CPDs) -------------------------------
# Los estados se nombran para consultar con 'Sí' y 'No' en lugar de 0 y 1.
estados = {'Gripe': ['No', 'Sí'], 'Fiebre': ['No', 'Sí'], 'Tos': ['No', 'Sí']}
cpd_gripe = TabularCPD('Gripe', 2, [[0.9], [0.1]], state_names={'Gripe': estados['Gripe']})
cpd_fiebre = TabularCPD(
    'Fiebre', 2,
    values=[[0.8, 0.3],      # Fiebre = No  (Gripe = No, Gripe = Sí)
            [0.2, 0.7]],     # Fiebre = Sí
    evidence=['Gripe'], evidence_card=[2],
    state_names={'Fiebre': estados['Fiebre'], 'Gripe': estados['Gripe']})
cpd_tos = TabularCPD(
    'Tos', 2,
    values=[[0.7, 0.2],      # Tos = No
            [0.3, 0.8]],     # Tos = Sí
    evidence=['Gripe'], evidence_card=[2],
    state_names={'Tos': estados['Tos'], 'Gripe': estados['Gripe']})
model.add_cpds(cpd_gripe, cpd_fiebre, cpd_tos)
print("\n=== 2. CPDs ===")
for cpd in (cpd_gripe, cpd_fiebre, cpd_tos):
    print(cpd)
    print()

# ---- 3. Verificación del modelo --------------------------------------------------
print("=== 3. Verificación con pgmpy ===")
print("model.check_model() =", model.check_model())
for cpd in model.get_cpds():
    suma = cpd.get_values().sum(axis=0)
    print(f"Columnas de la CPD de {cpd.variable} suman 1:", bool(abs(suma - 1).max() < 1e-12))

# ---- 4. Consultas de inferencia (eliminación de variables) -----------------------
inferencia = VariableElimination(model)


def consulta(variable, evidencia):
    """Devuelve la distribución de `variable` dada la evidencia, como diccionario Estado -> probabilidad."""
    factor = inferencia.query([variable], evidence=evidencia, show_progress=False)
    return dict(zip(factor.state_names[variable], factor.values))


print("\n=== 4. Inferencia ===")
print("Consulta 1: P(Gripe | Tos = Sí)")
print(inferencia.query(['Gripe'], evidence={'Tos': 'Sí'}, show_progress=False))
print("\nConsulta 2: P(Fiebre | Gripe = No)")
print(inferencia.query(['Fiebre'], evidence={'Gripe': 'No'}, show_progress=False))
print("\nConsulta 3: P(Gripe | Fiebre = Sí, Tos = Sí)")
print(inferencia.query(['Gripe'], evidence={'Fiebre': 'Sí', 'Tos': 'Sí'}, show_progress=False))

# Comprobación con el Teorema de Bayes a mano (probabilidades del documento)
p_g, p_f_g, p_f_ng, p_t_g, p_t_ng = 0.1, 0.7, 0.2, 0.8, 0.3
c1 = p_t_g * p_g / (p_t_g * p_g + p_t_ng * (1 - p_g))
c3 = p_f_g * p_t_g * p_g / (p_f_g * p_t_g * p_g + p_f_ng * p_t_ng * (1 - p_g))
print("\n=== Comprobación a mano ===")
print(f"P(Gripe=Sí | Tos=Sí)            = 0.8 x 0.1 / 0.35        = {c1:.4f}   (pgmpy: {consulta('Gripe', {'Tos': 'Sí'})['Sí']:.4f})")
print(f"P(Fiebre=Sí | Gripe=No)         = 0.2 (dato de la CPD)     = 0.2000   (pgmpy: {consulta('Fiebre', {'Gripe': 'No'})['Sí']:.4f})")
print(f"P(Gripe=Sí | Fiebre=Sí, Tos=Sí) = 0.056 / 0.110            = {c3:.4f}   (pgmpy: {consulta('Gripe', {'Fiebre': 'Sí', 'Tos': 'Sí'})['Sí']:.4f})")

# ---- Extensiones ----------------------------------------------------------------
print("\n=== Extensión: probabilidad conjunta (factorización de la red) ===")
conjunta = inferencia.query(['Gripe', 'Fiebre', 'Tos'], joint=True, show_progress=False)
print(conjunta)
print("P(Gripe=Sí, Fiebre=Sí, Tos=Sí) = P(Gripe) P(Fiebre|Gripe) P(Tos|Gripe) = 0.1 x 0.7 x 0.8 = 0.056")

print("\n=== Extensión: probabilidades marginales y razonamiento hacia adelante ===")
print(f"P(Fiebre=Sí) = {consulta('Fiebre', {})['Sí']:.4f}")
print(f"P(Tos=Sí) = {consulta('Tos', {})['Sí']:.4f}")
print(f"P(Tos=Sí | Fiebre=Sí) = {consulta('Tos', {'Fiebre': 'Sí'})['Sí']:.4f}   (la fiebre aumenta la probabilidad de tos)")
print(f"P(Tos=Sí | Fiebre=Sí, Gripe=Sí) = {consulta('Tos', {'Fiebre': 'Sí', 'Gripe': 'Sí'})['Sí']:.4f}")
print(f"P(Tos=Sí | Gripe=Sí)            = {consulta('Tos', {'Gripe': 'Sí'})['Sí']:.4f}   (si se conoce la gripe, la fiebre ya no informa)")

print("\n=== Extensión: independencias condicionales (d-separación) ===")
print("Independencias locales de Fiebre:", model.local_independencies('Fiebre'))
print("¿Fiebre y Tos están conectadas sin observar nada?       ", model.is_dconnected('Fiebre', 'Tos'))
print("¿Fiebre y Tos están conectadas si se observa Gripe?     ", model.is_dconnected('Fiebre', 'Tos', observed=['Gripe']))

# ---- Figura: efecto de la evidencia sobre P(Gripe = Sí) -------------------------
casos = [('Sin evidencia', {}), ('Tos = Sí', {'Tos': 'Sí'}), ('Fiebre = Sí', {'Fiebre': 'Sí'}),
         ('Fiebre = Sí\ny Tos = Sí', {'Fiebre': 'Sí', 'Tos': 'Sí'}),
         ('Fiebre = No\ny Tos = No', {'Fiebre': 'No', 'Tos': 'No'})]
valores = [consulta('Gripe', ev)['Sí'] for _, ev in casos]
print("\n=== P(Gripe = Sí) según la evidencia ===")
for (nombre, _), v in zip(casos, valores):
    print(f"{nombre.replace(chr(10), ' '):<22} {v:.4f}")

plt.figure(figsize=(7, 3.8))
barras = plt.bar([c[0] for c in casos], [v * 100 for v in valores],
                 color=['#8C959F', '#0550AE', '#0550AE', '#0550AE', '#1A7F37'])
for b, v in zip(barras, valores):
    plt.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, f'{v:.1%}', ha='center')
plt.ylabel('P(Gripe = Sí) (%)')
plt.ylim(0, 65)
plt.title('Efecto de la evidencia sobre la probabilidad de gripe')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'img', 'evidencia.png'), dpi=150)
if EN_NOTEBOOK:
    plt.show()
plt.close()
