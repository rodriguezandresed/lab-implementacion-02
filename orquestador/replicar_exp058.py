"""Replica EXP-058 (0.49016 Private LB) o exporta notebooks standalone (.ipynb + kernel-metadata.json).

Ejemplos:
  # 1) Exportar notebooks .ipynb + kernel-metadata.json listos para subir a Kaggle (con tu usuario):
  python3 orquestador/replicar_exp058.py --exportar ./export_exp058 --usuario TU_USUARIO_KAGGLE

  # 2) Exportar solo un kernel (por ejemplo el mejor individual EXP-056 o el stack final EXP-058):
  python3 orquestador/replicar_exp058.py --exportar ./export_exp058 --usuario TU_USUARIO_KAGGLE --slug lab2-exp-041-giant

  # 3) Lanzar directo en Kaggle por etapa usando orquestador.py (respeta orden del DAG):
  python3 orquestador/replicar_exp058.py --correr prep --wait
  python3 orquestador/replicar_exp058.py --correr l1_e2e --wait
  python3 orquestador/replicar_exp058.py --correr l1_gbdt --wait
  python3 orquestador/replicar_exp058.py --correr l1_nn --wait
  python3 orquestador/replicar_exp058.py --correr l2 --wait
"""
import argparse, json, os, pprint, sys

AQUI = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(AQUI, "configs_exp058.json")
COMP = "petfinder-adoption-prediction"


def resolver_sources(sources, usuario):
    return [s if "/" in s else f"{usuario}/{s}" for s in sources]


def hacer_notebook(entry, usuario):
    src_path = os.path.join(AQUI, "kernels", entry["codigo"])
    src = open(src_path, encoding="utf-8").read()
    sources = resolver_sources(entry["sources"], usuario)
    header_md = (
        f"# {entry['exp_id']} — `{entry['slug']}`\n\n"
        f"- **Script fuente:** `orquestador/kernels/{entry['codigo']}`\n"
        f"- **GPU:** `{entry['gpu']}` | **Internet:** `{entry['internet']}`\n"
        f"- **Competition source:** `{COMP}`\n"
        f"- **Kernel sources:** `{sources}`\n"
        f"- **Notas:** {entry['notas']}\n"
    )
    cfg_code = f"CONFIG = {pprint.pformat(entry['config'], sort_dicts=False, width=100)}\n"
    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in header_md.splitlines()]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cfg_code]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in src.splitlines()]},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    meta = {
        "id": f"{usuario}/{entry['slug']}",
        "title": entry["slug"],
        "code_file": f"{entry['slug']}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": bool(entry["gpu"]),
        "enable_internet": bool(entry["internet"]),
        "dataset_sources": [],
        "competition_sources": [COMP],
        "kernel_sources": sources,
    }
    return nb, meta


def exportar(entries, out_dir, usuario):
    os.makedirs(out_dir, exist_ok=True)
    for e in entries:
        d = os.path.join(out_dir, e["slug"])
        os.makedirs(d, exist_ok=True)
        nb, meta = hacer_notebook(e, usuario)
        nb_path = os.path.join(d, f"{e['slug']}.ipynb")
        meta_path = os.path.join(d, "kernel-metadata.json")
        json.dump(nb, open(nb_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"[OK] {e['etapa']:8s} | {e['exp_id']:14s} -> {nb_path}")


def correr(entries, wait, limite_min):
    sys.path.insert(0, AQUI)
    import orquestador as orq

    kg = orq.Kaggle()
    slugs = []
    for e in entries:
        sources = resolver_sources(e["sources"], kg.user)
        orq.push(kg, e["slug"], e["codigo"], e["config"], gpu=e["gpu"], internet=e["internet"], kernel_sources=sources)
        slugs.append(e["slug"])
    if wait and slugs:
        orq.esperar(kg, slugs, limite_min=limite_min)


def main():
    ap = argparse.ArgumentParser(description="Exportar notebooks standalone o lanzar EXP-058 en Kaggle.")
    ap.add_argument("--exportar", help="Carpeta destino donde generar .ipynb + kernel-metadata.json por kernel")
    ap.add_argument("--usuario", default="TU_USUARIO_KAGGLE", help="Tu username de Kaggle para kernel_sources (con --exportar)")
    ap.add_argument("--correr", choices=["prep", "l1_e2e", "l1_gbdt", "l1_nn", "l2", "todo"], help="Lanzar etapa directo en Kaggle")
    ap.add_argument("--etapa", choices=["prep", "l1_e2e", "l1_gbdt", "l1_nn", "l2"], help="Filtrar etapa (con --exportar)")
    ap.add_argument("--slug", help="Filtrar un unico kernel por slug (ej. lab2-exp-041-giant)")
    ap.add_argument("--wait", action="store_true", help="Esperar a que terminen los kernels lanzados")
    ap.add_argument("--limite-min", type=int, default=240)
    a = ap.parse_args()

    data = json.load(open(MANIFEST, encoding="utf-8"))
    entries = data["kernels"]
    if a.slug:
        entries = [e for e in entries if e["slug"] == a.slug]
        if not entries:
            raise SystemExit(f"Slug no encontrado en {MANIFEST}: {a.slug}")
    elif a.etapa:
        entries = [e for e in entries if e["etapa"] == a.etapa]
    elif a.correr and a.correr != "todo":
        entries = [e for e in entries if e["etapa"] == a.correr]

    if a.exportar:
        exportar(entries, a.exportar, a.usuario)
    elif a.correr:
        correr(entries, a.wait, a.limite_min)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
