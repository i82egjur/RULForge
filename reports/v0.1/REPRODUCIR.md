# Reproducir la referencia

Ejecutar desde el worktree con el contenido de la captura. La ruta de `k40` corresponde al entorno verificado en esta máquina.

```bash
cd /home/regea/rul_lib-v0.1
export PATH="/home/regea/miniconda3/envs/k40/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rulforge_audit=$(mktemp -d /tmp/rulforge-v01-qa.XXXXXX)
rulforge_fd001=/home/regea/dataset/CMAPSS/train_FD001.txt
python -c 'import sys, torch, rulforge; print(sys.version, torch.__version__, rulforge.__file__)'
python reports/v0.1/capture_snapshot.py verify
python -m unittest discover -s tests -v
python scripts/generate_model_catalog.py --output-root "$rulforge_audit/generated"
python reports/v0.1/audit_captured.py "$rulforge_audit" "$rulforge_fd001"
python reports/v0.1/check_references.py "$rulforge_audit" "$rulforge_fd001"
python scripts/validate_survival_fd001.py "$rulforge_fd001" "$rulforge_audit/survival" --device cpu
python -m sphinx -W --keep-going -b html docs "$rulforge_audit/html"
```

`audit_captured.py` usa los motores 1–3 para ajustar la escala de sensores y el entrenamiento, 4–5 para validación, 6 para predicción con RUL conocida y 7 como fuente adicional sin etiqueta en las recetas compatibles. Usa doce ventanas contiguas finales por motor, con 30 pasos y 18 columnas para las recetas convencionales, y 50 pasos y las 14 columnas del lector FD001 para grafos. Limita el ajuste a una época por fase cuando el constructor lo admite. Sustituye la adyacencia de STFA por una matriz de unos, limita las muestras de BayesRUL a tres y los miembros del ensemble a dos, y desactiva el generador en SRGAN. Estos son ensayos de funcionamiento del código capturado con opciones explícitas. Los defaults completos quedan en el inventario.

La prueba de supervivencia usa un landmark común, ventanas de doce pasos, cohortes disjuntas y casos con y sin censura. Los checkpoints de prueba se escriben en el directorio temporal. Los checkpoints históricos se abren en lectura y se verifica su SHA-256 antes y después.
