# Captura previa a la migración

- Checkout original `/home/regea/rul_lib`, rama `main`, HEAD `594f6670bebf0e1c730bfcf8a3df72acfd042dbb`. El índice no contiene cambios staged.
- Worktree independiente `/home/regea/rul_lib-v0.1`, rama local `v0.1`, creado por el lanzador desde ese HEAD.
- `original-snapshot.json` registra el índice, el estado Git, las huellas SHA-256 y el modo ejecutable o el destino de enlace de las rutas seleccionadas. Se cotejaron 1.061 rutas, incluidas 216 eliminaciones. Las huellas del original coincidieron antes y después de copiar. La copia coincide con la captura.
- La selección incluye código, presets, benchmarks, scripts, tests y documentación nuevos. Los 38 archivos no rastreados de informes históricos enumerados en la captura quedaron fuera, así como datos, checkpoints, cachés y builds.
- **Commit BASELINE** `893a5c0ff90b56b618db60dc3553cdbfff41a8d7`, registrado externamente antes de la migración. Las mediciones iniciales corresponden al contenido de esa captura.
