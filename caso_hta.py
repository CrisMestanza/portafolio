# %% Datos clínicos :: Simulo 6 000 pacientes hipertensos con presión arterial, IMC, colesterol, glucosa, edad y hábitos. El nivel de riesgo (bajo, moderado o alto) sigue reglas clínicas aproximadas más ruido, y la clase "alto" es la minoritaria: justo la que no se puede fallar.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(17)
n = 6000
df = pd.DataFrame({
    "edad": rng.integers(30, 85, n), "sexo": rng.choice(["F", "M"], n),
    "pas": rng.normal(142, 16, n).round(), "pad": rng.normal(88, 10, n).round(),
    "imc": rng.normal(28, 4.5, n).round(1), "colesterol": rng.normal(205, 38, n).round(),
    "glucosa": rng.normal(108, 25, n).round(), "diabetes": rng.binomial(1, .22, n), "fumador": rng.binomial(1, .18, n),
    "actividad": rng.choice(["baja", "media", "alta"], n, p=[.45, .38, .17]),
})
s = (.045 * (df.pas - 140) + .03 * (df.pad - 90) + .035 * (df.edad - 55) + .08 * (df.imc - 27) + .01 * (df.colesterol - 200)
     + .012 * (df.glucosa - 100) + .9 * df.diabetes + .7 * df.fumador + df.actividad.map({"baja": .4, "media": 0, "alta": -.5}) + rng.normal(0, .6, n))
df["riesgo"] = pd.cut(s, [-np.inf, .35, 1.6, np.inf], labels=["bajo", "moderado", "alto"]).astype(str)
print(df.riesgo.value_counts(normalize=True).round(3).to_string())
X, y = df.drop(columns="riesgo"), df.riesgo
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=17)

# %% Pipeline de preprocesamiento :: Todo el preprocesamiento vive dentro de un Pipeline de scikit-learn: escalado de numéricas y one-hot de categóricas. Así el mismo objeto que se entrena es el que se despliega en la API, sin riesgo de transformar distinto en producción.
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
NUM = ["edad", "pas", "pad", "imc", "colesterol", "glucosa", "diabetes", "fumador"]; CAT = ["sexo", "actividad"]
prep = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

# %% Comparación de modelos con validación cruzada :: Comparo tres modelos con validación cruzada estratificada de 5 folds. Mido F1 macro (trata a las tres clases por igual) y el recall de la clase "alto". En el proyecto registré cada corrida en MLflow; aquí lo muestro en una tabla.
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score
rec_alto = make_scorer(lambda a, b: recall_score(a, b, labels=["alto"], average="macro"))
cands = {"Regresión logística": LogisticRegression(max_iter=2000, class_weight="balanced"),
         "Random Forest": RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=17, n_jobs=1),
         "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, class_weight="balanced", random_state=17)}
cv = StratifiedKFold(5, shuffle=True, random_state=17); filas = {}
for nom, m in cands.items():
    r = cross_validate(Pipeline([("prep", prep), ("m", m)]), Xtr, ytr, cv=cv, scoring={"f1_macro": "f1_macro", "recall_alto": rec_alto})
    filas[nom] = {"F1 macro": r["test_f1_macro"].mean(), "± ": r["test_f1_macro"].std(), "Recall alto": r["test_recall_alto"].mean()}
cmp_ = pd.DataFrame(filas).T; print(cmp_.round(3).to_string())
mejor = cmp_["F1 macro"].idxmax(); print(f"\nGanador: {mejor}")

# %% Evaluación final en test :: Reentreno el ganador con todo el entrenamiento y lo evalúo una sola vez en test.
from sklearn.metrics import classification_report, confusion_matrix, f1_score
final = Pipeline([("prep", prep), ("m", cands[mejor])]).fit(Xtr, ytr)
pred = final.predict(Xte)
print(classification_report(yte, pred, labels=["bajo", "moderado", "alto"], digits=3))
F1, REC_A = f1_score(yte, pred, average="macro"), recall_score(yte, pred, labels=["alto"], average="macro")
cm = confusion_matrix(yte, pred, labels=["bajo", "moderado", "alto"])
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="Blues"); ax.grid(False)
for i in range(3):
    for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#111", fontweight="bold")
ax.set(xticks=range(3), yticks=range(3), xticklabels=["bajo", "moderado", "alto"], yticklabels=["bajo", "moderado", "alto"], xlabel="Predicho", ylabel="Real", title=f"Matriz de confusión ({mejor})")
graves = cm[2, 0]
KPIS = [["F1 macro", f"{F1:.3f}"], ["Recall riesgo alto", f"{REC_A:.0%}"], ["Modelo", mejor], ["Alto → bajo", str(graves)]]
HALLAZGOS = [
    f"{mejor} gana la validación cruzada con F1 macro {cmp_.loc[mejor,'F1 macro']:.3f} ± {cmp_.loc[mejor,'± ']:.3f}.",
    f"En test detecta el {REC_A:.0%} de los pacientes de riesgo alto, la clase más importante clínicamente.",
    f"Solo {graves} paciente(s) de riesgo alto fueron clasificados como riesgo bajo, el error más grave." if graves else "Ningún paciente de riesgo alto fue clasificado como riesgo bajo, el error más grave.",
    "La mayoría de errores ocurre entre clases vecinas (bajo↔moderado, moderado↔alto), lo esperable cerca de los umbrales clínicos.",
]

# %% API con FastAPI [no se ejecuta aquí] :: El pipeline completo se guarda con joblib y se sirve desde una API: recibe los datos del paciente y devuelve el nivel de riesgo y las probabilidades.
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, pandas as pd
app = FastAPI(title="Riesgo en pacientes hipertensos")
pipe = joblib.load("pipeline_hta.joblib")
class Paciente(BaseModel):
    edad: int; sexo: str; pas: float; pad: float; imc: float
    colesterol: float; glucosa: float; diabetes: int; fumador: int; actividad: str
@app.post("/riesgo")
def riesgo(p: Paciente):
    X = pd.DataFrame([p.model_dump()])
    return {"riesgo": pipe.predict(X)[0], "probabilidades": dict(zip(pipe.classes_, pipe.predict_proba(X)[0].round(3)))}
