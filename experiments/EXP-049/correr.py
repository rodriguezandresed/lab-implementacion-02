"""Lanzador aislado para EXP-049 (no modifica ningun archivo fuera de experiments/EXP-049/).

Uso (desde la raiz del repo):
    python3 experiments/EXP-049/correr.py --check      # valida sintaxis local y estado de kernels en Kaggle
    python3 experiments/EXP-049/correr.py --solo-prep  # corre/espera solo los 3 preprocesamientos en tu cuenta
    python3 experiments/EXP-049/correr.py              # asegura preps + corre lab2-exp-049 + baja salida/
    python3 experiments/EXP-049/correr.py --submit     # sube submission.csv si delta_media <= +0.02
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(AQUI))
PREP_PY = os.path.join(REPO, "orquestador", "kernels", "prep.py")
EXP_PY = os.path.join(AQUI, "exp-049.py")
SALIDA = os.path.join(AQUI, "salida")

USER = os.environ.get("KAGGLE_USER", "li01nhcdsua")
COMP = "petfinder-adoption-prediction"
TEXTO_CATEDRA = "nickel/examen-lab-ii-preprocesado-texto"
PREPS = ["stats", "clip-l14", "dinov2-s"]  # stats en CPU; clip-l14 y dinov2-s en GPU T4 (max 2 GPU)
SLUG_EXP = "lab2-exp-049"


def buscar_kaggle_bin():
    for cand in (
        os.environ.get("KAGGLE_BIN"),
        shutil.which("kaggle"),
        os.path.expanduser("~/.venvs/kaggle/bin/kaggle"),
    ):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("No encontre el ejecutable 'kaggle'. Verifica ~/.venvs/kaggle/bin/kaggle.")


KAGGLE_BIN = buscar_kaggle_bin()


def kaggle(*args):
    env = dict(os.environ, PYTHONUTF8="1")
    p = subprocess.run(
        [KAGGLE_BIN, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    return (p.stdout or "") + (p.stderr or "")


def estado(slug):
    out = kaggle("kernels", "status", f"{USER}/{slug}")
    m = re.search(r"KernelWorkerStatus\.(\w+)", out, re.I)
    if m:
        st = m.group(1).lower()
        return "cancel" if st.startswith("cancel") else st
    low = out.lower()
    if any(k in low for k in ("404", "not found", "403", "forbidden", "notebook is private")):
        return "no existe"
    return "transitorio: " + out.strip().splitlines()[-1][:80] if out.strip() else "transitorio"


def push(slug, archivo, codigo, gpu, internet, fuentes):
    d = tempfile.mkdtemp(prefix=f"push-{slug}-")
    with open(os.path.join(d, archivo), "w", encoding="utf-8") as f:
        f.write(codigo)
    meta = {
        "id": f"{USER}/{slug}",
        "title": slug,
        "code_file": archivo,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": internet,
        "dataset_sources": [],
        "competition_sources": [COMP],
        "kernel_sources": fuentes,
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    out = kaggle("kernels", "push", "-p", d)
    print(f"[push] {slug} -> {out.strip()}", flush=True)
    m = re.search(r"[Vv]ersion (\d+) successfully pushed", out)
    if not m:
        raise SystemExit(f"Error al subir {slug}:\n{out}")
    return int(m.group(1))


def esperar(slugs, limite_min=240):
    t0, pend = time.time(), set(slugs)
    while pend:
        time.sleep(30)
        for s in sorted(pend):
            st = estado(s)
            print(f"[estado] {s}: {st}", flush=True)
            if st in ("complete", "error", "cancel"):
                if st != "complete":
                    raise SystemExit(f"{s} termino en {st}: https://www.kaggle.com/code/{USER}/{s}")
                pend.discard(s)
        if time.time() - t0 > limite_min * 60:
            raise SystemExit(f"Tiempo limite ({limite_min} min) esperando {sorted(pend)}")


def verificar_sintaxis():
    codigo = open(EXP_PY, encoding="utf-8").read()
    compile(codigo, EXP_PY, "exec")
    return codigo


def asegurar_preps():
    prep_src = open(PREP_PY, encoding="utf-8").read()
    lanzados = []
    for m in PREPS:
        slug = f"lab2-prep-{m}"
        st = estado(slug)
        for _ in range(3):
            if not st.startswith("transitorio"):
                break
            time.sleep(10)
            st = estado(slug)
        if st == "complete":
            print(f"[prep] {slug} ya esta complete: se reusa", flush=True)
            continue
        if st in ("no existe", "error", "cancel"):
            usa_gpu = m != "stats"
            codigo_prep = f"CONFIG = {{'modelo': {m!r}, 'solo_primera': False}}\n\n" + prep_src
            push(slug, "prep.py", codigo_prep, gpu=usa_gpu, internet=usa_gpu, fuentes=[])
        else:
            print(f"[prep] {slug} ya esta en estado {st}: esperando", flush=True)
        lanzados.append(slug)
    if lanzados:
        esperar(lanzados, limite_min=240)


def hacer_submit():
    res_path = os.path.join(SALIDA, "results.json")
    if not os.path.exists(res_path):
        raise SystemExit(f"No existe {res_path}. Corre primero el experimento sin --submit.")
    res = json.load(open(res_path, encoding="utf-8"))
    delta = res["pares"]["049_vs_040"]["delta_media"]
    if delta > 0.02:
        raise SystemExit(f"Regla anti-leakage: delta_media={delta:+.4f} > +0.02. NO se sube.")
    ver_file = os.path.join(SALIDA, "version.txt")
    version = open(ver_file, encoding="utf-8").read().strip() if os.path.exists(ver_file) else "1"
    msg = "EXP-049 fusion CLIP-L14 + DINOv2-S promedio con SVD(20) unico sobre EXP-040"
    out = kaggle(
        "competitions", "submit", COMP,
        "-k", f"{USER}/{SLUG_EXP}",
        "-v", version,
        "-f", "submission.csv",
        "-m", msg,
    )
    print("[submit]", out.strip(), flush=True)
    with open(os.path.join(SALIDA, "resultado.txt"), "a", encoding="utf-8") as f:
        f.write(f"submit: {msg} | {out.strip()[-120:]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Compila exp-049.py y muestra estado en Kaggle.")
    ap.add_argument("--solo-prep", action="store_true", help="Lanza/espera solo los 3 preprocesamientos.")
    ap.add_argument("--submit", action="store_true", help="Envia submission.csv si pasa regla anti-leakage.")
    args = ap.parse_args()

    codigo = verificar_sintaxis()
    print(f"[ok] Sintaxis valida en {EXP_PY} | KAGGLE_BIN={KAGGLE_BIN} | USER={USER}", flush=True)

    if args.check:
        for slug in [f"lab2-prep-{m}" for m in PREPS] + [SLUG_EXP]:
            print(f"  {USER}/{slug}: {estado(slug)}", flush=True)
        return

    if args.submit:
        hacer_submit()
        return

    asegurar_preps()
    if args.solo_prep:
        print("[ok] Los 3 preprocesamientos estan completos.", flush=True)
        return

    fuentes = [TEXTO_CATEDRA] + [f"{USER}/lab2-prep-{m}" for m in PREPS]
    version = push(SLUG_EXP, "exp-049.py", codigo, gpu=False, internet=False, fuentes=fuentes)
    esperar([SLUG_EXP], limite_min=180)

    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "version.txt"), "w", encoding="utf-8") as f:
        f.write(f"{version}\n")
    print(kaggle("kernels", "output", f"{USER}/{SLUG_EXP}", "-p", SALIDA), flush=True)
    res_txt = os.path.join(SALIDA, "resultado.txt")
    if os.path.exists(res_txt):
        print("\n" + open(res_txt, encoding="utf-8").read(), flush=True)


if __name__ == "__main__":
    main()
