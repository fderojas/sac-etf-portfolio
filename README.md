# Asignación de carteras con Deep RL: auditoría de mi propio TFM

Agente **Soft Actor-Critic (SAC)** que reparte cada día una cartera entre cuatro ETFs (SPY, QQQ, XLE, XLF), comparado con una cartera **equal-weight** (25% en cada uno).

Este repositorio parte del código de mi Trabajo Fin de Máster y lo **audita**: diagnostico por qué el modelo original no funcionaba, lo corrijo y evalúo de nuevo fuera de muestra, con costes realistas.

## Resumen

- **El TFM concluía que SAC "converge a equal-weight".** Al revisarlo, descubrí que la red del actor estaba *muerta*: el 0% de sus neuronas se activaba y devolvía la misma acción todos los días, que el código traducía en pesos de 1/N. El agente no estaba usando los datos.
- **Causas:** variables sin escalar, entre ellas una columna con el número de fila del Excel (hasta 6.600); precios no estacionarios, y una recompensa cientos de veces menor que el bonus de entropía.
- **Tras corregirlo**, la red se activa (~27% de neuronas) y el agente toma decisiones reales. Pero **sobreajusta**: Sharpe de 2,3 en train y, fuera de muestra, peor que el equal-weight.
- **Conclusión:** la conclusión del TFM se mantiene (no supera al equal-weight), pero ahora por el motivo correcto.

![Valor de 1 € en el periodo holdout](img/holdout_valor.png)

## La historia, commit a commit

El historial de commits sigue el proceso completo:

1. **Código original del TFM**, tal y como se entregó (`tfm_original/`).
2. **Diagnóstico** (`diagnostico/diagnostico_actor.py`): con los modelos finales del TFM, la última capa oculta del actor tiene **0% de neuronas activas** en los datos de train. La acción es constante, y la correlación de los rendimientos del agente con los del equal-weight es superior a 0,999.
3. **Datos** (`src/datos.py`):
   - Elimino la columna `index` (el número de fila), que entraba en la red como si fuera una variable.
   - Sustituyo los precios y las medias móviles en niveles, no estacionarios, por la **distancia del precio a su media móvil**. Aunque se estandaricen con los datos de train, los precios de 2023-2025 quedaban a 4-8 desviaciones típicas de lo visto en entrenamiento (*distribution shift*).
   - Escalo todas las variables con un `StandardScaler` ajustado **solo con train**.
   - Elimino las columnas duplicadas (`VIX_y`, `FED_RATE_y`).
4. **Entorno** (`src/entorno.py`): softmax para convertir acciones en pesos; los pesos actuales entran en la observación, para que el agente pueda tener en cuenta el coste de rotar; y la recompensa del día *t* es el rendimiento de *t* a *t+1*, para evitar el sesgo de anticipación (*look-ahead bias*).
5. **Entrenamiento** (`src/entrenar.py`): coeficiente de entropía automático (`ent_coef="auto"`). En el TFM estaba fijado en 0,1, y la recompensa diaria rondaba 0,0003, así que al agente le compensaba más ser aleatorio que ganar dinero.
6. **Evaluación** (`src/evaluar.py`): Sharpe, rendimiento, máximo drawdown, giro y neuronas activas, en train, test y holdout.
7. **Experimento con costes realistas** de 10 puntos básicos por unidad de peso movida.

## Resultados

Agente entrenado y evaluado con costes de 10 pb, semilla 42. Sharpe anualizado, sin tipo libre de riesgo.

| | Train (1999-2019) | Test (2020-2022) | Holdout (2023-jun 2025) |
|---|---|---|---|
| Sharpe agente | 2,31 | −0,33 | 0,20 |
| Sharpe equal-weight | 0,27 | 0,33 | 1,11 |
| Máx. drawdown agente | −28% | −48% | −23% |
| Máx. drawdown equal-weight | −62% | −41% | −18% |
| Giro medio diario | 70% | 58% | 56% |
| Neuronas activas | 27% | 26% | 28% |

![Sharpe por tramo](img/sharpe_por_tramo.png)

**Lectura:**
- **Sobreajuste.** En train, el agente multiplica el capital de forma imposible (rendimiento total de ~190.000 veces): se ha aprendido de memoria 20 años de datos que ha visto una y otra vez. Fuera de muestra, la ventaja desaparece.
- **Giro excesivo.** Rota más de la mitad de la cartera cada día. Con costes de 10 pb, eso supone del orden de un 14% anual en comisiones.
- **Multiplicar el coste por 10 apenas reduce el giro** (de 64% a 56% en holdout). El coste diario de rotar (~0,06%) queda enterrado en la volatilidad diaria de la cartera (en torno al 1-1,5%), y en train rotar le compensa porque memoriza qué va a subir.

Los resultados completos están en `results/`.

## Lo que muestra este proyecto

- **Desconfiar de un resultado demasiado limpio.** Un modelo que empata exactamente con el baseline puede no estar haciendo nada.
- **Validar fuera de muestra** con tres tramos temporales sin solapamiento, y comparar siempre con un baseline sencillo.
- **Conceptos de econometría aplicados al ML:** estacionariedad, fuga de información, sesgo de anticipación.
- **Diagnosticar redes neuronales** mirando sus activaciones, no solo las métricas de salida.

## Estructura

```
├── src/
│   ├── config.py        parámetros del experimento (coste, semilla, pasos)
│   ├── datos.py         carga, variables estacionarias, división temporal y escalado
│   ├── entorno.py       entorno de Gymnasium
│   ├── entrenar.py      entrenamiento con Stable-Baselines3
│   └── evaluar.py       métricas frente a equal-weight
├── diagnostico/         diagnóstico de la red del TFM original
├── models/
│   ├── final/           modelos finales del TFM
│   └── corregido/       modelos tras la corrección
├── results/             métricas en CSV
├── tfm_original/        notebook del TFM, sin modificar
├── docs/                memoria del TFM
└── data/                datos diarios: 4 ETFs, indicadores técnicos, VIX y tipo de la Fed
```

## Cómo reproducirlo

```bash
pip install -r requirements.txt
python diagnostico/diagnostico_actor.py   # diagnóstico del modelo original
python src/entrenar.py                     # entrena con los parámetros de src/config.py
python src/evaluar.py                      # evalúa el modelo de src/config.py
```

El entrenamiento no es exactamente reproducible entre máquinas distintas, aunque se fije la semilla: las diferencias de hardware cambian los resultados.

## Limitaciones y siguientes pasos

- **Una sola semilla.** Hay que repetir el entrenamiento con varias para separar el efecto del método del azar.
- **Rebalanceo semanal** en lugar de diario, para reducir el giro, el ruido y la capacidad de memorizar.
- El equal-weight de referencia se rebalancea a diario sin costes. Su giro es pequeño, pero una comparación estricta debería cobrárselos también.
- Regularización y parada temprana usando el tramo de test como validación.

## Autor

Fernando de Rojas · Doctorando en finanzas cuantitativas
