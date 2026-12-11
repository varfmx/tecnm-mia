# MPIAF-0101: Aprendizaje Automático

Docente: M. Osiel Rendon Picaseño

## Instalación

```bash
cd MPIAF-0101
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Ejecutar el script de una actividad (el código vive en `actividades/actNN/`):

```bash
cd actividades/act04
python act04.py
```

Compilar el reporte PDF (requiere `latexmk` y `biber`):

```bash
cd actividades
./compilar.sh act04
```
