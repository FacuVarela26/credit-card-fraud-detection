# Credit Card Fraud Detector

Mini proyecto de Machine Learning en Python con `scikit-learn` para detectar transacciones fraudulentas con tarjeta de crédito en un dataset altamente desbalanceado.

## El problema

El dataset ([David-Egea/Creditcard-fraud-detection](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection)) contiene **284.807 transacciones**, de las cuales solo **~0,17%** son fraude (98 casos positivos en el conjunto de test del 20%).

En un escenario con este nivel de desbalance:
- **`accuracy` es engañosa**: un modelo trivial que prediga siempre "normal" alcanza ~99,83% de accuracy sin detectar un solo fraude.
- Por eso la evaluación se centra en **PR-AUC (`Average Precision Score`)**, **Precision**, **Recall**, **F1-score** y la **matriz de confusión** sobre la clase positiva (`1` = fraude).

## Decisiones técnicas

- **Prevención de *data leakage***: el escalado (`StandardScaler`) se encapsula dentro de un `Pipeline` para que se ajuste únicamente sobre `X_train`.
- **Split estratificado (`stratify=y`)**: garantiza la misma proporción de fraudes (~0,17%) en entrenamiento y test (`80/20`, `random_state=42`).
- **Manejo de desbalance**: se utiliza `class_weight="balanced"` en ambos modelos para penalizar los falsos negativos en la clase minoritaria.
- **Preprocesamiento acorde al modelo**: `LogisticRegression` usa `StandardScaler`, mientras que `RandomForestClassifier` opera directo sobre las features originales (los árboles son invariantes a escalados monótonos).

## Resultados comparativos

Evaluación sobre el conjunto de test (**56.962 transacciones**: 56.864 normales y 98 fraudes):

| Métrica (Clase `1` - Fraude) | Logistic Regression | Random Forest |
| :--- | :---: | :---: |
| **Precision** | 0.06 | **0.93** |
| **Recall** | **0.92** | 0.80 |
| **F1-Score** | 0.11 | **0.86** |
| **Falsos Positivos (FP)** | 1.386 | **6** |
| **Falsos Negativos (FN)** | **8** | 20 |
| **Average Precision (PR-AUC)** | 0.7190 | **0.8689** |

### Conclusiones principales
- **Logistic Regression** logra un recall alto (92%), pero con el umbral por defecto (`0.50`) y `class_weight="balanced"` dispara **1.386 falsas alarmas** (precision del 6%). Su `PR-AUC` de `0.7190` indica que ordena razonablemente bien las probabilidades, pero el punto de corte `0.50` resulta demasiado agresivo.
- **Random Forest** captura las relaciones no lineales del dataset: reduce las falsas alarmas de **1.386 a 6** y eleva el **PR-AUC de `0.7190` a `0.8689`** (`F1 = 0.86`).

## Cómo ejecutarlo

### Con `uv` (recomendado)
```bash
uv sync
uv run python creditcard_fraud_detector.py
```

### Con `pip` y entorno virtual
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install pandas scikit-learn huggingface-hub
python creditcard_fraud_detector.py
```

## Estructura del proyecto

```text
credit-card-fraud-detection/
├── creditcard_fraud_detector.py   # Entrenamiento y evaluación comparativa
├── pyproject.toml                 # Configuración del proyecto y dependencias
├── .gitignore
└── README.md
```
