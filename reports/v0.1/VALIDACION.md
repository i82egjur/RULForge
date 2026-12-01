# Validación de la copia previa a v0.1

Todas las pruebas se ejecutaron secuencialmente con Python 3.7.12 y PyTorch 1.0.1 en `k40`. `rulforge.__file__` apuntó al worktree. La instalación aislada confirmó un origen distinto en el destino temporal. Estos resultados corresponden a la captura descrita en [BASELINE.md](BASELINE.md).

| Comprobación | Estado | Resultado |
| --- | --- | --- |
| Importación y generador del catálogo | PASS | Import local verificado y documentación generada en un destino temporal |
| Suite Unittest | FAIL previo | 129 pruebas, 123 correctas, 2 errores y 4 omitidas |
| Carga de presets JSON | PASS | 42 presets desde una instalación temporal real de pip, con el checkout original fuera del origen de importación |
| FD001 de métodos de ventana | PASS | 41 presets públicos con ajuste breve, predicción terminal y salida finita. Incluye LOGO, HAGCN y las siete configuraciones bayesianas |
| FD001 de supervivencia | PASS en cuatro estimadores públicos | 8 ensayos, cuatro con censura. Se verificaron ajuste, predicción, curva residual y restauración |
| Configuración auxiliar FD001 `chu_cnn_lstm` | FAIL previo | El constructor registrado requiere `recurrent_widths`. La variante con censura del script se interrumpió antes de comenzar |
| Pérdidas canónicas | PASS | Valor y gradiente finitos para 31 operaciones en entradas fijas |
| Ejemplos originales | PASS | 175 bloques |
| HTML Sphinx | BLOCKED | El intérprete `k40` carece del módulo `sphinx` |
| API nueva | BLOCKED | La precondición de commit BASELINE impidió avanzar la migración |
| Equivalencia entre la API nueva y la captura | NOT_RUN | Pendiente de implementación |

## Fallos previos en Unittest

- `test_alternative_architectures_through_dispatch` pasa `hidden_dim` a `contrastive_mlp`, que rechaza el argumento.
- `test_injected_components_use_same_modular_training` falla al restaurar una receta modular supervisada con un flujo separado sin etiqueta.
- Las dos pruebas CUDA quedaron omitidas por ausencia de dispositivo. Otras dos pruebas de integración tienen un requisito conjunto de FD001 y FEMTO1 según el mensaje de omisión. Los ensayos FD001 de este informe se ejecutaron por separado.
- La primera ejecución del ensayo local eligió columnas de grafos sin desplazar los dos índices de identificador y tiempo, y pasó un argumento `epochs` inexistente al constructor de pseudoetiquetado. Tras corregir ambos errores del ensayo, los 41 presets pasaron. Los errores de esta primera ejecución quedan en `fd001-presets-first-attempt.log`.

## Checkpoints

- Predicción puntual LSTM, HNN, Deep Ensemble, Flipout convolucional y Radial. El pronóstico capturado se reprodujo bit a bit tras restaurar el checkpoint en un trainer inicializado con la misma geometría.
- BayesianLSTM, LRT y MC Dropout. Las huellas de pronósticos difirieron. Componentes loc/scale con semilla fija y misma geometría presentaron diferencias absolutas máximas de `3.28e-7`, `1.91e-6` y `3.81e-6` respectivamente. Los pesos de BayesianLSTM coincidieron exactamente. La repetición sobre la instancia original también difirió a nivel de bits. Los valores quedan en `fd001-preset-evidence.jsonl` para fijar el comparador de la migración.
- Similarity. La prueba existente pasa con las mismas referencias. En FD001 se guardaron pesos con referencias de 12 ventanas y se restauraron en una instancia ajustada con referencias de 4 ventanas, para un prefijo de prueba de 5. El pronóstico pasó de `0.6666666666782775` a `0.0`. El checkpoint no recuperó las referencias originales.
- Supervivencia. Los ocho ensayos nuevos del código capturado restauraron la predicción puntual, la curva de supervivencia y el estado de calibración. En los archivos históricos, 38 payloads se pudieron leer, 10 se restauraron y predijeron con la API original, 2 fallaron por el constructor auxiliar `chu_cnn_lstm` y 26 quedaron con restauración `NOT_RUN`. Se verificaron las huellas de los 38 originales antes y después.

## Evidencia

- [Resultados por entrada histórica y configuración propuesta](migration-status.csv)
- [Predicciones, etapas y huellas en FD001](fd001-preset-evidence.jsonl)
- [Ensayos de supervivencia con y sin censura](fd001-survival-evidence.json)
- [Valores y gradientes de referencia](fixed-losses.json)
- [Checkpoints históricos y huellas](archived-checkpoints.json)
- [Ejemplos ejecutados](baseline-examples.csv)
- [Instrucciones de reproducción](REPRODUCIR.md)
- [Cotejo final del original y del worktree](final-snapshot-verification.txt)

## Resultado de la migración

Resultados del árbol migrado en `k40`, con Python 3.7.12 y PyTorch 1.0.1. La matriz [por entrada histórica](migration-status.csv) distingue la prueba de funcionamiento, la equivalencia numérica y la restauración.

| Comprobación | Resultado |
| --- | --- |
| Configuraciones resueltas | 42 presets históricos y la configuración modular coinciden con la captura |
| FD001, regresión y similitud | 12 entradas pasaron ajuste, predicción y comparación. Incluye LOGO, HAGCN, LSTM, CNN autoencoder, Similarity y las siete configuraciones bayesianas |
| FD001, supervivencia | CoxPH reprodujo la pérdida y el gradiente de la captura en cohortes con y sin censura. Se verificaron el pronóstico residual, la curva y la restauración |
| Ensayos sintéticos | Pasaron 29 presets de ventanas restantes y los cuatro estimadores de supervivencia con censura |
| Valores y gradientes | Coincidencia para las 31 pérdidas canónicas |
| Checkpoints de la API nueva | Pasaron 11 restauraciones en los ensayos FD001 de ventanas y las dos de CoxPH. Similarity conserva las referencias aunque la instancia receptora haya usado otras |
| Tests dirigidos | 113 pruebas, 109 correctas, dos omisiones por CUDA y los dos errores previos del BASELINE |
| Ejemplos e instalación aislada | Seis bloques de la guía ejecutados. Instalación temporal con 42 presets, 26 métodos y 19 arquitecturas verificadas |
| Sphinx | BLOCKED. El entorno de validación carece de Sphinx |

Los errores previos son la opción `hidden_dim` rechazada por `contrastive_mlp` y la restauración modular supervisada que recibe un flujo adicional sin etiquetas. El fallo histórico de `chu_cnn_lstm` queda en la captura anterior. No se repitió la auditoría de checkpoints históricos.

En las predicciones FD001 se compararon valores disponibles de RUL, representaciones, parámetros y momentos de la mezcla con las mismas semillas y cohortes, usando tolerancias `rtol=1e-5` y `atol=3e-6` en la comprobación dirigida. En CoxPH se comparó el historial de pérdida, validación y gradiente con `rtol=1e-6` y `atol=1e-7`. Las entradas verificadas solo con datos sintéticos tienen equivalencia `NOT_RUN`.

- [FD001 de ventanas](migration-fd001.json)
- [FD001 con censura](migration-survival.json)
- [Ensayos sintéticos](migration-synthetic.json)
- [Valores y gradientes](migration-losses.json)
- [Ejemplos de v0.1](v01-examples.csv)
