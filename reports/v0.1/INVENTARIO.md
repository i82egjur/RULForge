# Inventario de la copia previa a la migración

[CODE_STRUCTURE.md](../../CODE_STRUCTURE.md) coincide con la huella SHA-256 de los archivos Python capturados, `06059418590eb7def1a13d715fee942ce75f510b285c503192c3988d4fdcb1d0`. El generador de documentación ejecutado en `k40` confirma los siguientes recuentos.

| Unidad | Recuento |
| --- | ---: |
| Clases de estimador exportadas | 40 |
| Arquitecturas completas convencionales | 7 |
| Arquitecturas completas de grafos | 12 |
| Componentes arquitectónicos públicos | 49 |
| Pérdidas canónicas | 31 |
| Selecciones de pérdidas | 35 |
| Presets JSON de métodos históricos | 42 |

Los 42 presets incluyen las seis variantes de `BayesRUL` y el preset interno `temporal_loss`. Los cuatro estimadores de supervivencia se configuran por constructor. `modular.json` es una configuración transversal adicional.

[inventory.json](inventory.json) registra entradas del catálogo, constructores, archivos de defaults, selección de red, inyección, datos, muestreo, etapas, pérdidas, predicción y contratos de checkpoint. Para componentes y pérdidas incluye las selecciones que aparecen en los presets y las coincidencias textuales de nombres en el código. Las coincidencias necesitan revisión cuando el mismo nombre se usa en varios roles o se construye sin pasar por el registro. Los alias y variantes se resuelven con la identidad de sus entradas en el registro original.

## Distinciones que debe conservar la migración

- **Regresión de grafos.** El adaptador recibe ventanas en orden tiempo–canal y aplica la preparación de la familia. LOGO suma `theta × graph_smoothness` al MSE, con `theta=0.001` en el preset base. HAGCN suma tres KL de pooling y multiplica por `alpha=100`. Ambos validan con MSE. RGCNU tiene una rama interna de dispersión y su adaptador activo devuelve RUL puntual.
- **BayesRUL.** Las seis variantes comparten la red gaussiana convolucional y el plan de ajuste condicional. HNN usa una sola gaussiana. MC Dropout agrega sorteos de dropout. Deep Ensemble usa por defecto cinco miembros con semillas sucesivas y una etapa por miembro. LRT, Flipout convolucional y Radial hacen cinco épocas de preentrenamiento del camino de medias y aplican NLL más KL dividido por el número de muestras de entrenamiento y elementos de entrada. LRT y Radial usan un sorteo por batch por defecto, Flipout usa dos. El código usa sorteos explícitos de pesos para validar los tres posteriores. Consultar [bayesian-configs/](bayesian-configs/) para NLL completa, escalas, priors, desenlaces y semillas exactos de cada preset.
- **BayesianLSTM.** La LSTM usa pesos Flipout en las puertas. Aplica flatten temporal y una cabeza MLP Flipout. La receta recurrente ajusta NLL gaussiana más KL ponderado por `1e-6`, selecciona por RMSE, usa scheduler plateau, diez sorteos de validación y 50 de inferencia. `fit` pasa por el muestreo LSTM con normalización de RUL por defecto. El constructor y el preset recurrentes quedan registrados de forma independiente de `bayesrul_fo`.
- **RVE.** MSE y KL sobre la representación variacional de las ventanas. Su salida empírica se obtiene muestreando el latente de la ventana en el readout. Las configuraciones de BayesRUL con incertidumbre de pesos se registran aparte.
- **Similarity.** El cargador de inferencia lee las trayectorias originales desde `trainer.data.train[0]`. El checkpoint público guarda pesos, estado de etapas e historial, y requiere un trainer inicializado. El ensayo de restauración con referencias distintas mide si la biblioteca de referencias acompaña al checkpoint.
- **Supervivencia.** La clase reconstruye la red con geometría y bins compatibles y restaura la forma, el horizonte, la discretización, la escala, la distribución de censura y, para Cox, la base de Breslow desde `stage_state`.
- **Pseudoetiquetado.** El profesor se ajusta con etiquetas observadas. La arquitectura del alumno se inicializa de forma independiente y ajusta una mezcla de objetivos duros y blandos. El checkpoint del motor incluye módulos de preentrenamiento.
- **Representaciones.** El inventario diferencia objetivos sobre pares y brechas de RUL, reconstrucción con transferencia, dinámica latente y entrenamiento conjunto o alternado. Los protocolos internos de difusión o pérdidas de supervivencia adicionales se conservan como evidencia y quedan fuera del recuento de estimadores públicos.

El [mapa por entrada](migration-status.csv) registra las rutas de v0.1 y los resultados de la validación.
