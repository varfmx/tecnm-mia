# MPIAF-0301: Seminario de Investigación I

Reportes en LaTeX (formato TecNM, citas APA 7). Sin código Python: las actividades son escritos.

## Uso

Compilar el reporte PDF (requiere `latexmk` y `biber`):

```bash
cd actividades
./compilar.sh act03b
```

## Estructura

- `actividades/tecnm.sty`: formato de portada y estilo
- `actividades/referencias.bib`: bibliografía común (APA 7)
- `actividades/_plantillas/pantilla.tex`: plantilla para nuevas actividades
- `actividades/actNN/actNN.tex`: cada actividad
