# Cristian Mestanza · Data Scientist

Portafolio web: **https://crismestanza.github.io/portafolio**

Ingeniero de Sistemas e Informática (UNSM) y estudiante de la Maestría en Ciencia de Datos (UPC).
Clasificación, forecasting y MLOps: Python, SQL, scikit-learn, MLflow, FastAPI, Docker y AWS.

## Casos de estudio (`/casos`)
12 proyectos resueltos de punta a punta con código ejecutable. Cada script genera su propio
dataset sintético (semilla fija), entrena, evalúa y reporta métricas:

| Archivo | Caso |
|---|---|
| `siat.py` | Reconocimiento facial: normalización de embeddings, EER, identificación |
| `kpi.py` | KPIs comerciales con SQL (CTE, ventanas) y A/B testing |
| `pd.py` | Credit scoring: WoE/IV, scorecard, AUC/Gini/KS, PSI |
| `el.py` | Pérdida esperada PD × LGD × EAD con etapas IFRS 9 y estrés |
| `price.py` | Elasticidad precio-demanda y simulación de precios |
| `churn.py` | Predicción de fuga con Gradient Boosting e interpretabilidad |
| `fraud.py` | Detección de fraude: SMOTE, PR-AUC y umbral por costo |
| `cob.py` | Propensión de pago y priorización de cobranza |
| `clv.py` | Segmentación RFM con K-Means y Customer Lifetime Value |
| `mlops.py` | Monitoreo de data drift (PSI/KS) y reentrenamiento automático |
| `hta.py` | Clasificación multiclase de riesgo en pacientes hipertensos |
| `m5.py` | Pronóstico de ventas estilo M5 con WRMSSE |

Requisitos: `pip install numpy pandas scipy scikit-learn matplotlib` · Ejecutar: `python casos/churn.py`
