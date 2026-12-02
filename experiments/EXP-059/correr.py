"""EXP-059: motor del PR #2 (config de EXP-052) con y sin las fotos del PR #3 (CLIP-L/14 + DINOv2-S).

Uso (desde la raiz del lab):  python experiments/EXP-059/correr.py
Sube los preprocesamientos que falten (GPU), despues los dos kernels del motor, baja las salidas y sube las submissions.
"""
import importlib.util, json, os

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(AQUI))
K = os.path.join(REPO, "orquestador", "kernels")
_s = importlib.util.spec_from_file_location("cola", os.path.join(REPO, "experiments", "cola.py"))
cola = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cola)
e37, USER = cola.e37, cola.USER

# Todo sale del manifiesto del PR #2 (orquestador/configs_exp058.json): config de lab2-exp-037 (EXP-052) y de sus preps.
MANIFIESTO = json.load(open(os.path.join(REPO, "orquestador", "configs_exp058.json"), encoding="utf-8"))
_K = {k["slug"]: k for k in MANIFIESTO["kernels"]}
BASE_KERNEL = _K["lab2-exp-037"]
assert BASE_KERNEL["exp_id"] == "EXP-052", BASE_KERNEL["exp_id"]
# preps que usa lab2-exp-037; dos ya estaban calculadas en esta cuenta con otro nombre y el mismo codigo + config
ALIAS = {"lab2-prep-dinov2-l": "lab2-prep-vis-dinov2-l", "lab2-prep-text-sota": "lab2-prep-txt-v2"}
PREPS = {}
for src in BASE_KERNEL["sources"]:
    if "/" in src:
        continue  # nickel/examen-lab-ii-preprocesado-texto (publico)
    k = _K[src]
    PREPS[ALIAS.get(src, src)] = (k["codigo"], k["config"], k["gpu"])
YA = ["lab2-prep-clip-l14", "lab2-prep-dinov2-s"]  # fotos del PR #3, ya calculadas en la cuenta

BASE = dict(BASE_KERNEL["config"])
VARIANTE = {**BASE, "exp": BASE["exp"] + " + CLIP-L/14 + DINOv2-S (EXP-059)",
            "vision_models": BASE["vision_models"] + ["clip-l14", "dinov2-s"]}
# nombres nuevos: lab2-exp-059-base y lab2-exp-059 (version 1) corrieron con la config reconstruida vieja, por error
MODELOS = {"lab2-exp-059-manifest-base": (BASE, list(PREPS)),
           "lab2-exp-059-manifest": (VARIANTE, list(PREPS) + YA)}
MSG = {"lab2-exp-059-manifest-base": "EXP-059 base: lab2-exp-037 (EXP-052) con su config real (configs_exp058.json)",
       "lab2-exp-059-manifest": "EXP-059 EXP-052 (config real) + CLIP-L14 + DINOv2-S del PR #3"}


def main():
    for slug, (archivo, cfg, gpu) in PREPS.items():
        st = e37.estado(slug)
        if st == "complete":
            print(slug, "ya esta: se reusa", flush=True)
        elif st not in ("running", "queued"):
            src = open(os.path.join(K, archivo), encoding="utf-8").read()
            cola.push(slug, archivo, f"CONFIG = {cfg!r}\n\n" + src, gpu, gpu, [])
    e37.esperar([s for s in PREPS if e37.estado(s) != "complete"], limite_min=360)  # lista vacia: vuelve enseguida
    src = open(os.path.join(K, "sota_engine.py"), encoding="utf-8").read()
    versiones = {}
    for slug, (cfg, fuentes) in MODELOS.items():
        st = e37.estado(slug)
        if st in ("running", "queued", "complete"):  # ya subido: el script se puede volver a correr sin relanzar
            print(slug, "ya esta en Kaggle (" + st + "): no se vuelve a subir", flush=True)
            versiones[slug] = 1
            continue
        versiones[slug] = cola.push(slug, "sota_engine.py", f"CONFIG = {cfg!r}\n\n" + src, False, False,
                                    [e37.TEXTO] + [f"{USER}/{f}" for f in fuentes])
    e37.esperar(list(MODELOS), limite_min=720)
    for slug in MODELOS:
        salida = os.path.join(AQUI, "salida", "variante" if slug == "lab2-exp-059-manifest" else "base")
        os.makedirs(salida, exist_ok=True)
        e37.kaggle("kernels", "output", f"{USER}/{slug}", "-p", salida)
        print(slug, open(os.path.join(salida, "resultado.txt"), encoding="utf-8").read(), flush=True)
        cola.submit(slug, versiones[slug], MSG[slug], salida)
    pr = cola.privates(list(MSG.values()))
    for slug, msg in MSG.items():
        print(slug, "private", pr.get(msg, "sin score todavia"), flush=True)
    b = json.load(open(os.path.join(AQUI, "salida", "base", "results.json")))
    v = json.load(open(os.path.join(AQUI, "salida", "variante", "results.json")))
    d = [x - y for x, y in zip(v["qwk_folds_exp"], b["qwk_folds_exp"])]
    print(f"== EXP-059 vs base: delta {sum(d) / 5:+.4f}, folds que mejoran {sum(x > 0 for x in d)}/5, por fold {[round(x, 4) for x in d]}", flush=True)
    print(f"   base {b['best_ens_name']} {b['qwk_mean_exp']:.4f} +/- {b['qwk_std_exp']:.4f} | variante {v['best_ens_name']} {v['qwk_mean_exp']:.4f} +/- {v['qwk_std_exp']:.4f}", flush=True)
    for m in BASE["models"]:
        print(f"   {m:15s} base {b['summary_5fold'][m]['qwk_mean']:.4f} variante {v['summary_5fold'][m]['qwk_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
