# %% Embeddings faciales simulados :: En SIAT, MTCNN detecta y alinea cada rostro y FaceNet lo convierte en un vector (embedding). Sin las cámaras reales, aquí simulo ese espacio: 60 personas registradas por DNI, 10 capturas por persona con variaciones de pose y luz, y un sesgo común de cámara (iluminación, ángulo) que "empuja" todos los vectores en la misma dirección. Ese sesgo es lo que hace que personas distintas parezcan similares.
import numpy as np, pandas as pd
rng = np.random.default_rng(21)
N_PER, N_IMG, D = 60, 10, 128
centros = rng.normal(size=(N_PER, D))
sesgo_camara = rng.normal(size=D)
X, y = [], []
for p in range(N_PER):
    for _ in range(N_IMG):
        X.append(centros[p] + rng.normal(scale=1.6, size=D) + sesgo_camara * rng.uniform(1, 5))
        y.append(p)
X, y = np.array(X), np.array(y)
print(f"{len(X)} embeddings de {D} dimensiones | {N_PER} personas registradas")

# %% Similitud coseno: antes y después de normalizar :: Comparo dos rostros con la similitud coseno. La mejora clave en SIAT fue normalizar mejor: centrar los vectores, quitar la dirección dominante que comparten todas las capturas (el sesgo de cámara, que es la primera componente principal) y llevar cada vector a norma 1. Mido la similitud entre capturas de la misma persona (genuinas) y entre personas distintas (impostoras).
def l2(M): return M / np.linalg.norm(M, axis=1, keepdims=True)
def pares(E):
    S = E @ E.T; iu = np.triu_indices(len(y), 1); mismo = (y[:, None] == y[None, :])[iu]
    return S[iu][mismo], S[iu][~mismo]
MEDIA = X.mean(axis=0)
v = np.linalg.svd(X - MEDIA, full_matrices=False)[2][0]      # dirección del sesgo común
def normalizar(M):
    Mc = M - MEDIA
    return l2(Mc - np.outer(Mc @ v, v))
crudo, norm = l2(X), normalizar(X)
gen_c, imp_c = pares(crudo); gen_n, imp_n = pares(norm)
t = pd.DataFrame({"genuinas (media)": [gen_c.mean(), gen_n.mean()], "genuinas p10–p90": [f"{np.percentile(gen_c,10):.2f}–{np.percentile(gen_c,90):.2f}", f"{np.percentile(gen_n,10):.2f}–{np.percentile(gen_n,90):.2f}"],
                  "impostoras (media)": [imp_c.mean(), imp_n.mean()]}, index=["Sin normalizar", "Normalizado"])
print(t.round(3).to_string())

# %% Umbral de decisión y tasa de error :: Para decidir "es la persona X" necesito un umbral. Busco el punto de igual error (EER), donde la tasa de falsas aceptaciones iguala a la de falsos rechazos, y la tasa de aceptación correcta cuando solo permito 1 % de falsas alarmas (TAR@FAR=1 %), que es lo que importa en vigilancia.
from sklearn.metrics import roc_curve
def evaluar(g, i):
    yy = np.r_[np.ones(len(g)), np.zeros(len(i))]; s = np.r_[g, i]
    fpr, tpr, th = roc_curve(yy, s)
    k = np.argmin(np.abs(fpr - (1 - tpr)))
    return fpr[k], th[k], np.interp(.01, fpr, tpr)
eer_c, th_c, tar_c = evaluar(gen_c, imp_c); eer_n, th_n, tar_n = evaluar(gen_n, imp_n)
print(f"Sin normalizar -> EER {eer_c:.1%} | umbral {th_c:.3f} | TAR@FAR1% {tar_c:.1%}")
print(f"Normalizado    -> EER {eer_n:.1%} | umbral {th_n:.3f} | TAR@FAR1% {tar_n:.1%}")

# %% Identificación contra la lista registrada :: Simulo el uso real: por persona guardo 3 capturas como "galería" (su DNI registrado) y las otras 7 llegan desde la cámara. Cada captura se compara contra las 60 galerías y se queda con la más parecida. Como comparar contra muchas personas infla la similitud máxima, el umbral de "desconocido" lo calibro con un grupo aparte de personas NO registradas para tolerar como máximo 2 % de falsas alarmas, y luego lo pruebo con otro grupo distinto.
def galerias(E):
    return np.array([l2(E[y == p][:3].mean(0, keepdims=True))[0] for p in range(N_PER)])
def ext_people(k):
    return np.array([rng.normal(size=D) + rng.normal(scale=1.6, size=D) + sesgo_camara * rng.uniform(1, 5) for _ in range(k)])
ext_cal, ext_test = ext_people(300), ext_people(300)
pr_idx = np.array([i for p in range(N_PER) for i in np.where(y == p)[0][3:]])
def identificar(E, f):
    gal = galerias(E)
    th = np.quantile((f(ext_cal) @ gal.T).max(1), .98)              # umbral open-set: 2 % de falsas alarmas
    S = E[pr_idx] @ gal.T
    ok = (S.argmax(1) == y[pr_idx]) & (S.max(1) >= th)
    fa = ((f(ext_test) @ gal.T).max(1) >= th).mean()
    return ok.mean(), fa, th
acc_c, fa_c, thc2 = identificar(crudo, l2)
acc_n, fa_n, thn2 = identificar(norm, normalizar)
print(f"Sin normalizar -> umbral {thc2:.3f} | identificación correcta {acc_c:.1%} | falsas alarmas con desconocidos {fa_c:.1%}")
print(f"Normalizado    -> umbral {thn2:.3f} | identificación correcta {acc_n:.1%} | falsas alarmas con desconocidos {fa_n:.1%}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, (g, i, th, tit) in zip(ax, [(gen_c, imp_c, th_c, "Sin normalizar"), (gen_n, imp_n, th_n, "Normalizado")]):
    a.hist(i, 60, alpha=.6, density=True, label="Personas distintas"); a.hist(g, 60, alpha=.6, density=True, label="Misma persona")
    a.axvline(th, ls="--", c="#111"); a.set(title=tit, xlabel="Similitud coseno")
ax[0].legend(loc="upper left")

KPIS = [["EER", f"{eer_c:.1%} → {eer_n:.1%}"], ["TAR@FAR 1 %", f"{tar_n:.0%}"], ["Identificación", f"{acc_n:.0%}"], ["Falsas alarmas", f"{fa_n:.1%}"]]
HALLAZGOS = [
    f"Sin normalizar, el sesgo de la cámara hace que personas distintas tengan similitud media {imp_c.mean():.2f}; al normalizar baja a {imp_n.mean():.2f} y las dos distribuciones se separan.",
    f"El error de igual tasa (EER) cae de {eer_c:.1%} a {eer_n:.1%}, y con 1 % de falsas aceptaciones se reconoce al {tar_n:.0%} de las capturas genuinas.",
    f"En identificación contra la lista registrada, con el umbral calibrado para ~2 % de falsas alarmas, el acierto sube de {acc_c:.0%} a {acc_n:.0%}.",
]
NOTA = "En el proyecto real (con FaceNet y video RTSP) la similitud de capturas genuinas subió de 82–88 % a 84–95 % al mejorar la normalización. Aquí reproduzco el mismo principio con embeddings simulados."
