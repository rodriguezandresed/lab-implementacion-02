"""Modelo final del equipo (EXP-059, private 0.49070): arma las 7 notebooks de esta carpeta y las sube a Kaggle.

Uso (desde la raíz del lab):
    python modelo_final/publicar.py                          # solo arma las notebooks en modelo_final/
    python modelo_final/publicar.py --subir preprocesamiento  # sube los 6 preprocesamientos (respeta el límite de 2 GPU)
    python modelo_final/publicar.py --subir modelo            # sube el modelo final (cuando los 6 terminaron) y lo envía
Se puede volver a correr: lo que ya está corriendo o terminó en Kaggle no se vuelve a subir.
"""
import argparse, importlib.util, json, os, pprint, re, subprocess, sys, time

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(AQUI)
KERNELS = os.path.join(REPO, "orquestador", "kernels")
USER = "rodriguezandresed"
COMP = "petfinder-adoption-prediction"
EQUIPO = ["Norberto Chiacchio", "Andres Rodriguez", "Marcos Maceo", "Ulises Catalano"]
CATEDRA = "nickel/examen-lab-ii-preprocesado-texto"  # 7 emociones de Description (kernel público de la cátedra)


def _modulo(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# notas por sección y cortado del código: las mismas que usa orquestador/publicar_final.py
pf = _modulo("publicar_final", os.path.join(REPO, "orquestador", "publicar_final.py"))
# la config del modelo sale del script que produjo el 0.49070, para que sea exactamente la misma
exp059 = _modulo("exp059", os.path.join(REPO, "experiments", "EXP-059", "correr.py"))

PREP = [
    dict(nombre="examen-lab-ii-preprocesado-stats-v2", codigo="prep_stats_v2.py", config={}, gpu=False,
         que="Calidad de **todas** las fotos (nitidez, brillo, contraste, tamaño, con OpenCV), 29 estadísticas de `Description` "
             "(largo, idioma, urgencia, contacto, precio) y los JSON completos de Google Vision (etiquetas, colores, recortes) "
             "y Google Natural Language (sentimiento por oración, entidades). Corre en CPU."),
    dict(nombre="examen-lab-ii-preprocesado-dinov2-l", codigo="prep_vision.py", config={"modelo": "dinov2-l", "max_fotos": 0}, gpu=True,
         que="Embeddings de **DINOv2-Large** (1024 números por foto) sobre todas las fotos de cada mascota: la foto 1, el promedio "
             "normalizado del álbum y estadísticas de qué tan variadas son las fotos."),
    dict(nombre="examen-lab-ii-preprocesado-siglip-so400m", codigo="prep_vision.py", config={"modelo": "siglip-so400m", "max_fotos": 8}, gpu=True,
         que="Embeddings de **SigLIP-SO400M** (1152 números por foto, imágenes de 384×384) sobre hasta 8 fotos por mascota, más 12 "
             "preguntas visuales de sí/no (tierno, cachorro, en jaula, borrosa, con una persona…) y la similitud entre la foto y la descripción."),
    dict(nombre="examen-lab-ii-preprocesado-texto-sota", codigo="prep_text.py", config={}, gpu=True,
         que="Embeddings de texto multilingües: **BGE-M3** sobre `Description` y sobre el perfil completo de la mascota escrito como "
             "texto, y **multilingual-e5-large** sobre `Description`. 1024 números cada uno; entienden inglés, malayo y chino sin traducir."),
    dict(nombre="examen-lab-ii-preprocesado-clip-l14", codigo="prep.py", config={"modelo": "clip-l14", "solo_primera": False}, gpu=True,
         que="Embeddings de **CLIP ViT-L/14** (768 números por foto): la foto 1 y el promedio normalizado de todas las fotos. "
             "Es la imagen que ganó en EXP-040 y que, sumada al motor, dio la mejora de EXP-059."),
    dict(nombre="examen-lab-ii-preprocesado-dinov2-s", codigo="prep.py", config={"modelo": "dinov2-s", "solo_primera": False}, gpu=True,
         que="Embeddings de **DINOv2-Small** (384 números por foto): la foto 1 y el promedio normalizado de todas las fotos. "
             "Junto con CLIP-L/14 es el aporte del PR #3 (EXP-049)."),
]
MODELO = dict(nombre="examen-lab-ii-modelo-final", codigo="sota_engine.py", config=dict(exp059.VARIANTE), gpu=False,
              fuentes=[CATEDRA] + [f"{USER}/{p['nombre']}" for p in PREP],
              que="**El modelo final (EXP-059).** Motor de árboles del PR #2 con la configuración exacta de EXP-052, más las fotos de "
                  "CLIP-L/14 y DINOv2-S del PR #3. Arma ~400 columnas (tabulares, JSON, emociones, estadísticas, SVD y sondas lineales de "
                  "cada embedding de imagen y texto, TF-IDF), entrena 6 modelos de árboles × 2 seeds (LightGBM, XGBoost, CatBoost) con "
                  "`StratifiedGroupKFold(5)` por `RescuerID`, los mezcla y corta en clases 0 a 4 con cortes por cuantiles. "
                  "**CV 0.5002 ± 0.0222, private 0.49070**, el mejor resultado del proyecto.")
assert MODELO["config"]["vision_models"] == ["dinov2-l", "siglip-so400m", "clip-l14", "dinov2-s"], MODELO["config"]


def cabecera(k, etapa, entradas, usan):
    return f"""
# {k["nombre"]}

**PetFinder Adoption Prediction · Laboratorio de Implementación II · Maestría en Ciencia de Datos, Universidad Austral**

**Equipo:** {", ".join(EQUIPO)}

{etapa}

## Qué hace
{k["que"]}

## Entradas
- Datos de la competencia `{COMP}`.
{entradas}

## La usa
{usan}

## Cómo encaja
El modelo final es una cadena de 7 notebooks:
1. **6 preprocesamientos** (`examen-lab-ii-preprocesado-*`): convierten fotos, texto y JSON en números. Cada uno se calcula una vez y queda como salida en Kaggle.
2. **1 modelo** (`examen-lab-ii-modelo-final`): lee esas salidas (y las emociones del kernel de la cátedra), entrena y genera `submission.csv`.

La validación es `StratifiedGroupKFold(5, shuffle=True, random_state=42)` agrupada por `RescuerID`: ninguna mascota de un rescatista de validación se usa para entrenar. Código fuente: `orquestador/kernels/{k["codigo"]}`; todo el detalle en `modelo_final/README.md` del repositorio del equipo.
"""


def notebook(k, etapa, entradas, usan):
    src = open(os.path.join(KERNELS, k["codigo"]), encoding="utf-8").read()
    celdas = [pf.md(cabecera(k, etapa, entradas, usan)),
              pf.md("## Configuración\nLos parámetros exactos de esta corrida. El código los lee con `CONFIG.get(...)`; lo que no figura acá toma su valor por defecto."),
              pf.code(f"# Configuración exacta ({k['nombre']})\nCONFIG = {pprint.pformat(k['config'], sort_dicts=False, width=100)}")]
    partes = pf.cortar_en_secciones(src)
    if len(partes) > 1:
        celdas.append(pf.md("## Código\nEl código está separado en sus secciones, cada una con una nota de qué hace."))
        for titulo, parte in partes:
            nota = pf.nota_seccion(titulo)
            if nota:
                celdas.append(pf.md(nota))
            celdas.append(pf.code(parte))
    else:
        celdas.append(pf.md("## Código\nScript completo, en una sola celda (sus comentarios internos están en inglés). Qué calcula, en resumen, está arriba en **Qué hace**."))
        celdas.append(pf.code(src))
    nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    compile("\n".join("".join(c["source"]) for c in celdas if c["cell_type"] == "code"), k["nombre"], "exec")
    return nb


def meta(k, fuentes):
    return {"id": f"{USER}/{k['nombre']}", "title": k["nombre"], "code_file": f"{k['nombre']}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": k["gpu"], "enable_internet": k["gpu"],
            "dataset_sources": [], "competition_sources": [COMP], "kernel_sources": fuentes}


def guardar(k, nb, m):
    d = os.path.join(AQUI, k["nombre"])
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, m["code_file"]), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(m, open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def armar():
    for k in PREP:
        nb = notebook(k, "Etapa 1 de 2 · preprocesamiento: convierte fotos, texto o JSON en columnas numéricas.",
                      "- Nada más: lee las fotos, el texto y los JSON de la competencia.", f"- `{MODELO['nombre']}`")
        guardar(k, nb, meta(k, []))
    entradas = "\n".join(f"- `{s}`" for s in MODELO["fuentes"])
    nb = notebook(MODELO, "Etapa 2 de 2 · modelo: entrena, valida y genera la submission.", entradas,
                  "- Nadie: es el último paso. Su `submission.csv` es la que se envía a la competencia.")
    guardar(MODELO, nb, {**meta(MODELO, MODELO["fuentes"]), "enable_internet": False})
    json.dump({"equipo": EQUIPO, "preprocesamientos": PREP, "modelo": MODELO}, open(os.path.join(AQUI, "configs.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("7 notebooks armadas en", AQUI, flush=True)


def kaggle(*args):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
    return (p.stdout or "") + (p.stderr or "")


def estado(nombre):
    out = kaggle("kernels", "status", f"{USER}/{nombre}").lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return "no existe"


def subir(nombre):
    """Sube una notebook; si Kaggle la rechaza por el límite de 2 GPU a la vez, reintenta cada 2 minutos."""
    while True:
        out = kaggle("kernels", "push", "-p", os.path.join(AQUI, nombre))
        m = re.search(r"[Vv]ersion (\d+) successfully pushed", out)
        if m:
            print(nombre, "-> version", m.group(1), flush=True)
            return int(m.group(1))
        print(nombre, "todavía no se puede subir:", out.strip()[-150:], flush=True)
        time.sleep(120)


def subir_preprocesamiento():
    # los más largos primero, así ocupan las 2 GPU mientras los cortos esperan lugar
    orden = ["examen-lab-ii-preprocesado-siglip-so400m", "examen-lab-ii-preprocesado-dinov2-l", "examen-lab-ii-preprocesado-stats-v2",
             "examen-lab-ii-preprocesado-texto-sota", "examen-lab-ii-preprocesado-clip-l14", "examen-lab-ii-preprocesado-dinov2-s"]
    for n in orden:
        st = estado(n)
        if st in ("complete", "running", "queued"):
            print(n, "ya está en Kaggle (" + st + "): no se vuelve a subir", flush=True)
            continue
        subir(n)
    print("los 6 preprocesamientos están subidos; ya no hace falta la PC hasta subir el modelo", flush=True)


def subir_modelo():
    falta = {p["nombre"]: estado(p["nombre"]) for p in PREP}
    falta = {n: s for n, s in falta.items() if s != "complete"}
    if falta:
        raise SystemExit(f"todavía no terminaron: {falta}. Volver a correr cuando estén en 'complete'.")
    n = MODELO["nombre"]
    v = 1 if estado(n) in ("complete", "running", "queued") else subir(n)
    while estado(n) in ("running", "queued", "no existe"):
        time.sleep(60)
    if estado(n) != "complete":
        raise SystemExit(f"{n} terminó en {estado(n)}: https://www.kaggle.com/code/{USER}/{n}")
    d = os.path.join(AQUI, "salida")
    os.makedirs(d, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{n}", "-p", d)
    print(open(os.path.join(d, "resultado.txt"), encoding="utf-8").read(), flush=True)
    msg = "Modelo final del equipo (EXP-059): examen-lab-ii-modelo-final"
    print("submit:", kaggle("competitions", "submit", COMP, "-k", f"{USER}/{n}", "-v", str(v), "-f", "submission.csv", "-m", msg)[-200:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subir", choices=["preprocesamiento", "modelo"])
    a = ap.parse_args()
    armar()
    if a.subir == "preprocesamiento":
        subir_preprocesamiento()
    elif a.subir == "modelo":
        subir_modelo()


if __name__ == "__main__":
    main()
