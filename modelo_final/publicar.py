"""Modelo final del equipo (EXP-059, private 0.49070): arma las 8 notebooks de esta carpeta y las sube a Kaggle.

Uso (desde la raíz del lab):
    python modelo_final/publicar.py                          # solo arma las notebooks en modelo_final/
    python modelo_final/publicar.py --subir preprocesamiento  # sube los 7 preprocesamientos (respeta el límite de 2 GPU)
    python modelo_final/publicar.py --subir modelo            # sube el modelo final (cuando los 7 terminaron) y lo envía
Se puede volver a correr: lo que ya está corriendo o terminó en Kaggle no se vuelve a subir.
"""
import argparse, importlib.util, json, os, pprint, re, subprocess, time

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(AQUI)
KERNELS = os.path.join(REPO, "orquestador", "kernels")
USER = "rodriguezandresed"
COMP = "petfinder-adoption-prediction"
EQUIPO = ["Norberto Chiacchio", "Andres Rodriguez", "Marcos Maceo", "Ulises Catalano"]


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
    dict(nombre="examen-lab-ii-preprocesado-texto", codigo="prep_emociones.py", config={}, gpu=True,
         que="Las **7 emociones** de `Description` (anger, disgust, fear, joy, neutral, sadness, surprise) con "
             "`j-hartmann/emotion-english-distilroberta-base`. Es el preprocesamiento de la cátedra, en la copia del equipo."),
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
              fuentes=[f"{USER}/{p['nombre']}" for p in PREP],
              que="**El modelo final (EXP-059).** Motor de árboles del PR #2 con la configuración exacta de EXP-052, más las fotos de "
                  "CLIP-L/14 y DINOv2-S del PR #3. Arma ~400 columnas (tabulares, JSON, emociones, estadísticas, SVD y sondas lineales de "
                  "cada embedding de imagen y texto, TF-IDF), entrena 6 modelos de árboles × 2 seeds (LightGBM, XGBoost, CatBoost) con "
                  "`StratifiedGroupKFold(5)` por `RescuerID`, los mezcla y corta en clases 0 a 4 con cortes por cuantiles. "
                  "**CV 0.5002 ± 0.0222, private 0.49070**, el mejor resultado del proyecto.")
assert MODELO["config"]["vision_models"] == ["dinov2-l", "siglip-so400m", "clip-l14", "dinov2-s"], MODELO["config"]
MODELO["config"]["exp"] = "EXP-059"  # solo la etiqueta que aparece en resultado.txt

# descripción de cada notebook, en el encabezado
QUE = {
    "examen-lab-ii-preprocesado-texto": "Calcula 7 emociones de la descripción (anger, disgust, fear, joy, neutral, sadness, surprise) con el modelo `j-hartmann/emotion-english-distilroberta-base`. Es el mismo preprocesamiento que dio la cátedra.",
    "examen-lab-ii-preprocesado-stats-v2": "Saca estadísticas de calidad de todas las fotos (nitidez, brillo, contraste, tamaño), 29 estadísticas de la descripción y los datos de los JSON de Google Vision y Google Natural Language. Corre en CPU.",
    "examen-lab-ii-preprocesado-dinov2-l": "Pasa todas las fotos de cada mascota por DINOv2-Large y guarda el embedding de la primera foto, el promedio del álbum y algunas medidas de cuánto varían las fotos entre sí.",
    "examen-lab-ii-preprocesado-siglip-so400m": "Pasa hasta 8 fotos por mascota por SigLIP-SO400M. Además de los embeddings, le hace 12 preguntas a cada foto (si el animal parece tierno, si es cachorro, si está en una jaula, si la foto está borrosa, etc.) y mide cuánto se parece la foto a la descripción.",
    "examen-lab-ii-preprocesado-texto-sota": "Calcula embeddings de la descripción con BGE-M3 y con multilingual-e5-large, y otro con BGE-M3 sobre el perfil completo de la mascota (raza, edad, salud, tarifa y descripción juntos). Los dos modelos entienden inglés, malayo y chino.",
    "examen-lab-ii-preprocesado-clip-l14": "Pasa todas las fotos por CLIP ViT-L/14 y guarda el embedding de la primera foto y el promedio del álbum.",
    "examen-lab-ii-preprocesado-dinov2-s": "Pasa todas las fotos por DINOv2-Small y guarda el embedding de la primera foto y el promedio del álbum.",
    "examen-lab-ii-modelo-final": "Entrena el modelo final. Arma unas 400 columnas con los datos de la competencia y los 7 preprocesamientos, entrena 6 modelos de árboles (LightGBM, XGBoost y CatBoost) con 2 semillas y los combina. Valida con `StratifiedGroupKFold` de 5 folds agrupado por `RescuerID`, y corta la predicción en las clases 0 a 4 respetando la proporción de cada clase en train. CV 0.5002, private 0.49070.",
}
for _k in PREP + [MODELO]:
    _k["que"] = QUE[_k["nombre"]]

# notas antes de cada sección del código (clave: comienzo del separador "# ----- ..." del script)
NOTAS = {
    None: "### Imports\nLibrerías y una función para encontrar los archivos de entrada.",
    "Datos de los estados de Malasia": "### Datos de los estados de Malasia\nPoblación, PBI per cápita y superficie de cada estado (datos externos permitidos por la competencia).",
    "Columnas tabulares": "### Columnas tabulares\nEdad, tarifa, razas, colores, cantidad de fotos, cantidad de publicaciones del rescatista y comparaciones contra el promedio de la raza o del estado. Ninguna usa `AdoptionSpeed`.",
    "Carga de embeddings": "### Embeddings\nCarga los embeddings de imagen y de texto de los preprocesamientos.",
    "Columnas calculadas dentro de cada fold": "### Columnas calculadas dentro de cada fold\nLo que usa `AdoptionSpeed` se ajusta solo con el train del fold: promedios por grupo, SVD, TF-IDF y una regresión Ridge por cada embedding cuya predicción entra como columna.",
    "Modelos": "### Modelos\nLightGBM, XGBoost y CatBoost, en regresión, en clasificación (usando el valor esperado) y en versión ordinal.",
    "Cortes y métricas": "### Cortes y métrica\nCorta la predicción en clases 0 a 4 respetando la proporción de cada clase en train y calcula el QWK.",
    "Entrenamiento con StratifiedGroupKFold": "### Entrenamiento\nCorre los 5 folds, combina los modelos y guarda la submission.",
    "1. Calidad de todas las fotos": "### Calidad de las fotos",
    "2. Estadísticas del texto": "### Estadísticas de la descripción",
    "3. JSON de Google Natural Language": "### Sentimiento (Google Natural Language)\nPuntaje y magnitud por documento y por oración, y entidades.",
    "4. JSON de Google Vision": "### Etiquetas de las fotos (Google Vision)\nEtiquetas, colores dominantes y recortes sugeridos de todas las fotos.",
}


def nota(titulo):
    if titulo is None:
        return NOTAS[None]
    return next((v for k, v in NOTAS.items() if k and titulo.startswith(k)), None)


# archivos que deja cada notebook en su salida (los que lee el modelo final)
SALIDA = {
    "examen-lab-ii-preprocesado-texto": "`train.parquet`, `test.parquet`: las 7 emociones por mascota.",
    "examen-lab-ii-preprocesado-stats-v2": "`img_stats_v2_*`, `txt_stats_v2_*`, `metadata_num_*`, `metadata_txt_*`, `sentiment_num_*`, `sentiment_txt_*` (train y test).",
    "examen-lab-ii-preprocesado-dinov2-l": "`img_dinov2-l_first_*`, `img_dinov2-l_mean_*`, `img_dinov2-l_extra_*` (train y test).",
    "examen-lab-ii-preprocesado-siglip-so400m": "`img_siglip-so400m_first_*`, `img_siglip-so400m_mean_*`, `img_siglip-so400m_extra_*`, `img_siglip_zs_*` (train y test).",
    "examen-lab-ii-preprocesado-texto-sota": "`txt_emb_bgem3_*`, `txt_emb_bgem3_full_*`, `txt_emb_e5l_*` (train y test).",
    "examen-lab-ii-preprocesado-clip-l14": "`img_clip-l14_first_*`, `img_clip-l14_mean_*` (train y test).",
    "examen-lab-ii-preprocesado-dinov2-s": "`img_dinov2-s_first_*`, `img_dinov2-s_mean_*` (train y test).",
    "examen-lab-ii-modelo-final": "`submission.csv`, `resultado.txt` y `results.json` (QWK por fold y por modelo), `oof_preds.parquet`, `test_preds.parquet`.",
}


_REQUISITO = "Hay que haber aceptado las reglas de la competencia (si no, Kaggle no da acceso a los datos)."
CORRER = {
    "gpu": f"""1. **Copy & Edit**.
2. **Save Version → Save & Run All**.

Usa GPU (T4) e internet, para bajar los pesos del modelo desde Hugging Face; los dos ya están activados en la copia. Kaggle solo los habilita en cuentas verificadas con teléfono, y la corrida consume cuota semanal de GPU. {_REQUISITO}""",
    "cpu": f"""1. **Copy & Edit**.
2. **Save Version → Save & Run All**.

Corre en CPU y sin internet. {_REQUISITO}""",
    "modelo": f"""**Solo el modelo (alrededor de una hora, CPU, sin internet):**
1. **Copy & Edit**. La copia mantiene adjuntas como entrada las salidas de los 7 preprocesamientos del equipo (panel **Input**), así que no hace falta recalcular nada.
2. **Save Version → Save & Run All**.
3. Para enviarla: en la versión terminada, pestaña **Output**, **Submit** con `submission.csv`.

**Todo desde cero (varias horas):**
1. Hacer **Copy & Edit** y correr cada una de las 7 notebooks `examen-lab-ii-preprocesado-*`. Seis usan GPU e internet: necesitan una cuenta verificada con teléfono y gastan unas 3 a 4 horas de la cuota semanal de GPU.
2. En la copia de esta notebook, panel **Input**, sacar las 7 entradas del equipo y agregar las 7 copias propias. El código busca cada archivo por nombre, así que funciona con cualquier copia.
3. **Save Version → Save & Run All**.

{_REQUISITO}""",
}


def cabecera(k, entradas):
    lee = f"\n## Lee\n{entradas}\n" if entradas else ""
    lee += f"\n## Cómo correrla\n{CORRER['modelo' if k is MODELO else 'gpu' if k['gpu'] else 'cpu']}\n"
    return f"""
# {k["nombre"]}

**PetFinder Adoption Prediction · Laboratorio de Implementación II · Maestría en Ciencia de Datos, Universidad Austral**
**Equipo:** {", ".join(EQUIPO)}

## Qué hace
{k["que"]}
{lee}
## Salida
{SALIDA[k["nombre"]]}
"""


def notebook(k, entradas=""):
    src = open(os.path.join(KERNELS, k["codigo"]), encoding="utf-8").read()
    celdas = [pf.md(cabecera(k, entradas)),
              pf.code(f"# Configuración de esta corrida (lo que no figura toma el valor por defecto del código)\n"
                      f"CONFIG = {pprint.pformat(k['config'], sort_dicts=False, width=100)}")]
    partes = pf.cortar_en_secciones(src)
    if len(partes) > 1:
        for titulo, parte in partes:
            n = nota(titulo)
            if n:
                celdas.append(pf.md(n))
            celdas.append(pf.code(parte))
    else:
        celdas.append(pf.code(src))
    nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    compile("\n".join("".join(c["source"]) for c in celdas if c["cell_type"] == "code"), k["nombre"], "exec")
    return nb


def meta(k, fuentes):
    return {"id": f"{USER}/{k['nombre']}", "title": k["nombre"], "code_file": f"{k['nombre']}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": False, "enable_gpu": k["gpu"], "enable_internet": k["gpu"],
            "dataset_sources": [], "competition_sources": [COMP], "kernel_sources": fuentes,
            # imagen actual de Kaggle: la notebook vieja con este nombre quedó fijada a una de Python 3.7 sin acceso a Hugging Face
            "docker_image_pinning_type": "latest"}


def guardar(k, nb, m):
    d = os.path.join(AQUI, k["nombre"])
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, m["code_file"]), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(m, open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def armar():
    for k in PREP:
        guardar(k, notebook(k), meta(k, []))
    entradas = "La salida de los 7 preprocesamientos:\n" + "\n".join(f"- `{s.split('/')[1]}`" for s in MODELO["fuentes"])
    nb = notebook(MODELO, entradas)
    guardar(MODELO, nb, {**meta(MODELO, MODELO["fuentes"]), "enable_internet": False})
    json.dump({"equipo": EQUIPO, "preprocesamientos": PREP, "modelo": MODELO}, open(os.path.join(AQUI, "configs.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(len(PREP) + 1, "notebooks armadas en", AQUI, flush=True)


def kaggle(*args):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
    return (p.stdout or "") + (p.stderr or "")


def estado(nombre):
    # solo se lee la línea 'has status "KernelWorkerStatus.X"'; si la notebook no existe, la CLI responde
    # con un "Client Error" que no es un error de la corrida
    out = kaggle("kernels", "status", f"{USER}/{nombre}")
    m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', out)
    if not m:
        return "no existe"
    s = m.group(1).lower()
    return "cancel" if s.startswith("cancel") else s


REGISTRO = os.path.join(AQUI, "subidos.json")  # versión subida por este script de cada notebook


def registro():
    return json.load(open(REGISTRO, encoding="utf-8")) if os.path.exists(REGISTRO) else {}


def subir(nombre):
    """Sube una notebook; si Kaggle la rechaza por el límite de 2 GPU a la vez, reintenta cada 2 minutos."""
    while True:
        out = kaggle("kernels", "push", "-p", os.path.join(AQUI, nombre))
        m = re.search(r"[Vv]ersion (\d+) successfully pushed", out)
        if m:
            print(nombre, "-> version", m.group(1), flush=True)
            reg = registro()
            reg[nombre] = int(m.group(1))
            json.dump(reg, open(REGISTRO, "w", encoding="utf-8"), indent=1)
            return int(m.group(1))
        print(nombre, "todavía no se puede subir:", out.strip()[-150:], flush=True)
        time.sleep(120)


def ya_subida(nombre):
    """True si este script ya la subió y en Kaggle está corriendo o terminó (una notebook vieja con el mismo nombre no cuenta)."""
    return nombre in registro() and estado(nombre) in ("complete", "running", "queued")


def subir_preprocesamiento():
    # los más largos primero, así ocupan las 2 GPU mientras los cortos esperan lugar
    orden = ["examen-lab-ii-preprocesado-siglip-so400m", "examen-lab-ii-preprocesado-dinov2-l", "examen-lab-ii-preprocesado-stats-v2",
             "examen-lab-ii-preprocesado-texto-sota", "examen-lab-ii-preprocesado-texto", "examen-lab-ii-preprocesado-clip-l14",
             "examen-lab-ii-preprocesado-dinov2-s"]
    for n in orden:
        if ya_subida(n):
            print(n, "ya subida (versión", registro()[n], "): no se vuelve a subir", flush=True)
            continue
        subir(n)
    print("los 7 preprocesamientos están subidos; ya no hace falta la PC hasta subir el modelo", flush=True)


def subir_modelo():
    falta = {p["nombre"]: estado(p["nombre"]) for p in PREP}
    falta = {n: s for n, s in falta.items() if s != "complete" or n not in registro()}
    if falta:
        raise SystemExit(f"todavía no terminaron: {falta}. Volver a correr cuando estén en 'complete'.")
    n = MODELO["nombre"]
    # si la versión registrada falló, no se vuelve a subir sola: hay que corregir y borrarla de subidos.json
    if n in registro() and estado(n) in ("error", "cancel"):
        raise SystemExit(f"{n} terminó en {estado(n)} (versión {registro()[n]}): https://www.kaggle.com/code/{USER}/{n}")
    v = registro()[n] if ya_subida(n) else subir(n)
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
