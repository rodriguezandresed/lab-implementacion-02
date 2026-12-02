"""Publica en Kaggle la cadena completa del mejor modelo (EXP-058, stack final) como notebooks comentadas.

Lee orquestador/configs_exp058.json (configs exactas del PR #2), renombra los 17 kernels, arma una notebook
por kernel con encabezado en castellano (equipo, qué hace, entradas, salidas, dónde encaja) y la sube con la
cuenta de la CLI de Kaggle (~/.kaggle/kaggle.json), respetando el orden del DAG y el límite de 2 GPU a la vez.

Uso (desde la raíz del lab):
    python orquestador/publicar_final.py --armar           # solo genera las notebooks en experiments/EXP-058/kaggle/
    python orquestador/publicar_final.py --correr          # genera, sube en orden, espera y sube la submission final
Se puede volver a correr: lo que ya terminó o está corriendo en Kaggle no se vuelve a subir.
"""
import argparse, json, os, pprint, re, subprocess, sys, tempfile, time

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(AQUI)
MANIFIESTO = os.path.join(AQUI, "configs_exp058.json")
SALIDA = os.path.join(REPO, "experiments", "EXP-058", "kaggle")
USER = "rodriguezandresed"
COMP = "petfinder-adoption-prediction"
EQUIPO = ["Norberto Chiacchio", "Andres Rodriguez", "Marcos Maceo", "Ulises Catalano"]
ORDEN = ["prep", "l1_e2e", "l1_gbdt", "l1_nn", "l2"]

# nombre en el manifiesto -> nombre publicado (preprocesamientos con el patrón de la cátedra)
NOMBRES = {
    "lab2-prep-stats-v2": "examen-lab-ii-preprocesado-stats-v2",
    "lab2-prep-dinov2-l": "examen-lab-ii-preprocesado-dinov2-l",
    "lab2-prep-siglip-so400m": "examen-lab-ii-preprocesado-siglip-so400m",
    "lab2-prep-convnext-l": "examen-lab-ii-preprocesado-convnext-l",
    "lab2-prep-dinov2-g": "examen-lab-ii-preprocesado-dinov2-g",
    "lab2-prep-text-sota": "examen-lab-ii-preprocesado-texto-sota",
    "lab2-ft-deberta": "examen-lab-ii-modelo-deberta-e2e",
    "lab2-ft-vision-e2e": "examen-lab-ii-modelo-convnext-e2e",
    "lab2-exp-037": "examen-lab-ii-modelo-exp052-gbdt",
    "lab2-exp-038": "examen-lab-ii-modelo-exp053-gbdt-ordinal",
    "lab2-exp-039": "examen-lab-ii-modelo-exp054-gbdt-deberta",
    "lab2-exp-040-knn": "examen-lab-ii-modelo-exp055-gbdt-knn",
    "lab2-exp-041-giant": "examen-lab-ii-modelo-exp056-gbdt-giant",
    "lab2-ft-mm-nn": "examen-lab-ii-modelo-red-multimodal",
    "lab2-ft-mm-nn-giant": "examen-lab-ii-modelo-red-multimodal-giant",
    "lab2-ft-nn-v3": "examen-lab-ii-modelo-red-resnet",
    "lab2-stack-final": "examen-lab-ii-modelo-final",
}

QUE_HACE = {
    "lab2-prep-stats-v2": "Calidad de **todas** las fotos (nitidez, brillo, contraste, tamaño, con OpenCV), 29 estadísticas de `Description` (largo, idioma, urgencia, contacto, precio) y los JSON completos de Google Vision (etiquetas, colores, recortes) y Google Natural Language (sentimiento por oración, entidades). Corre en CPU.",
    "lab2-prep-dinov2-l": "Embeddings de **DINOv2-Large** (1024 números por foto) sobre todas las fotos de cada mascota: la foto 1, el promedio normalizado del álbum y estadísticas de qué tan variadas son las fotos.",
    "lab2-prep-siglip-so400m": "Embeddings de **SigLIP-SO400M** (1152 números por foto, imágenes de 384×384) sobre hasta 8 fotos por mascota, más 12 preguntas visuales de sí/no (tierno, cachorro, en jaula, borrosa, con una persona…) y la similitud entre la foto y la descripción.",
    "lab2-prep-convnext-l": "Embeddings de **ConvNeXt-Large** (1536 números por foto) sobre todas las fotos. Captura detalle local: pelaje, tamaño, patrón de raza.",
    "lab2-prep-dinov2-g": "Embeddings de **DINOv2-Giant** (1.100 millones de parámetros, 1536 números por foto) sobre hasta 8 fotos por mascota.",
    "lab2-prep-text-sota": "Embeddings de texto multilingües: **BGE-M3** sobre `Description` y sobre el perfil completo de la mascota escrito como texto, y **multilingual-e5-large** sobre `Description`. 1024 números cada uno; entienden inglés, malayo y chino sin traducir.",
    "lab2-ft-deberta": "Ajuste fino de punta a punta de **DeBERTa-v3-base** sobre el texto crudo de `Description`, con los mismos 5 folds agrupados por `RescuerID`. Solo es débil (CV 0.3770) pero se equivoca distinto que los árboles: entra al stack con 1.4% del peso.",
    "lab2-ft-vision-e2e": "Ajuste fino de punta a punta de **ConvNeXt-Small** sobre los píxeles de las fotos más columnas tabulares, con TTA de espejo horizontal. CV 0.3715; entra al stack con 1.8% del peso.",
    "lab2-exp-037": "Motor GBDT (`sota_engine.py`) con DINOv2-L, SigLIP, los tres embeddings de texto, TF-IDF y los JSON; 6 modelos de árboles × 2 seeds. Es **EXP-052**: CV 0.4964, private 0.48549.",
    "lab2-exp-038": "El mismo motor con objetivos que respetan el orden de las clases: ordinal (4 binarios acumulativos), multiclase con valor esperado. Es **EXP-053**: CV 0.4967.",
    "lab2-exp-039": "Agrega ConvNeXt-L y la predicción de DeBERTa como columna; 9 modelos de árboles. Es **EXP-054**: CV 0.4937. Solo, peor; en el stack aporta diversidad.",
    "lab2-exp-040-knn": "Agrega vecinos más cercanos por coseno sobre las imágenes, dejando afuera al mismo rescatista. Es **EXP-055**: CV 0.4950; aporta diversidad al stack.",
    "lab2-exp-041-giant": "Los cuatro modelos de imagen juntos (DINOv2-Giant, SigLIP, ConvNeXt-L, DINOv2-L), 7 modelos de árboles × 2 seeds. Es **EXP-056**, el mejor kernel individual: CV 0.4971, 29.5% del peso del stack.",
    "lab2-ft-mm-nn": "Red neuronal PyTorch sobre los embeddings y las columnas tabulares (CV 0.4309, 3.8% del stack).",
    "lab2-ft-mm-nn-giant": "La misma red sobre 13.568 dimensiones crudas, con los cuatro modelos de imagen (CV 0.4500, 7.0% del stack).",
    "lab2-ft-nn-v3": "**PetResNetV2**: rama tabular (RankGauss + embeddings de categorías), rama SVD y atajos directos de las sondas lineales (CV 0.4736, 4.2% del stack).",
    "lab2-stack-final": "**EXP-058, el modelo final.** Toma las predicciones fuera de fold de los 50 modelos de los 10 kernels de nivel 1 y aprende un peso por modelo (NNLS: pesos ≥ 0 que suman 100%), dentro de cada fold. Después corta en clases 0 a 4 con los cortes por cuantiles de EXP-009. CV 0.4976, **private 0.49016**.",
}

ETAPA_TXT = {
    "prep": "Etapa 1 de 3 · preprocesamiento: convierte fotos, texto y JSON en columnas numéricas.",
    "l1_e2e": "Etapa 2 de 3 · modelo de nivel 1 ajustado de punta a punta (lee los datos crudos de la competencia).",
    "l1_gbdt": "Etapa 2 de 3 · modelo de nivel 1 de árboles (lee los preprocesamientos).",
    "l1_nn": "Etapa 2 de 3 · red neuronal de nivel 1 (lee los preprocesamientos).",
    "l2": "Etapa 3 de 3 · stack final: combina las predicciones de los 10 kernels de nivel 1.",
}

# notas en castellano antes de cada sección del código (clave = texto del separador "# ----- ...")
SECCIONES = {
    "Malaysia State Demographics": "**Datos externos.** Población, PBI per cápita y área de cada estado de Malasia, del hilo oficial de datos externos de la competencia (#78040).",
    "Base & Tabular Feature Engineering": "**Columnas tabulares, sin mirar el objetivo.** Edad, tarifa, razas, colores, cantidad de fotos, comparación con el promedio de su raza o estado, perfil del rescatista (contado dentro de cada dataset), y la unión con las estadísticas, los JSON y las emociones de la cátedra.",
    "Load External Embedding Matrices": "**Carga de embeddings.** Lee los embeddings de imagen (foto 1 y promedio) y de texto que generaron los preprocesamientos.",
    "In-Fold Leakage-Free Feature Generators": "**Columnas que dependen del objetivo, sin fuga.** Todo se ajusta solo con el train de cada fold: estadísticas por grupo, SVD, TF-IDF y las sondas Ridge (resueltas con Cholesky), anidadas con un `GroupKFold(5)` por `RescuerID` adentro del train, así ninguna mascota se puntúa con un modelo que la vio.",
    "Model Families": "**Familias de modelos.** LightGBM, XGBoost y CatBoost en regresión (RMSE, Huber), multiclase con valor esperado y ordinal (4 clasificadores binarios: ¿velocidad ≥ 1?, ≥ 2, ≥ 3, ≥ 4).",
    "Thresholding & Metrics": "**Cortes y métricas.** Cortes por cuantiles (EXP-009: cada clase recibe su proporción del train), QWK y la mezcla de los modelos de este kernel.",
    "Run Exact 5-Fold StratifiedGroupKFold": "**Corrida.** `StratifiedGroupKFold(5, seed 42)` por `RescuerID`, predicciones fuera de fold, mezcla, `submission.csv` y las predicciones que usa el stack final.",
    "1. All-photo image quality stats": "**Calidad de imagen de todas las fotos** con OpenCV.",
    "2. Rich text stats": "**Estadísticas de `Description`**: largo, palabras, idiomas, mayúsculas, urgencia, contacto, precio.",
    "3. Google NL Sentiment JSON": "**JSON de Google Natural Language**: sentimiento y magnitud por documento y por oración, entidades mencionadas.",
    "4. Google Vision Metadata JSON": "**JSON de Google Vision** de todas las fotos: etiquetas, colores dominantes, recortes sugeridos.",
}
SEP = re.compile(r"^# -{10,}\s*(.*)$")


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": texto.strip("\n").splitlines(keepends=True)}


def cortar_en_secciones(src):
    """Corta el script en los separadores de nivel 0; cada parte se puede compilar sola (si no, una sola celda)."""
    partes, actual, titulo = [], [], None
    for linea in src.splitlines(keepends=True):
        m = SEP.match(linea)
        if m and actual:
            partes.append((titulo, "".join(actual)))
            actual, titulo = [], m.group(1).strip()
        elif m:
            titulo = m.group(1).strip()
        actual.append(linea)
    partes.append((titulo, "".join(actual)))
    try:
        for _, p in partes:
            compile(p, "<seccion>", "exec")
    except SyntaxError:
        return [(None, src)]
    return partes


def nota_seccion(titulo):
    if not titulo:
        return "**Imports y utilidades.** Librerías y la función que busca cada archivo de entrada dentro de `/kaggle/input`."
    for clave, txt in SECCIONES.items():
        if titulo.startswith(clave):
            return txt
    return None


def fuentes(entry):
    return [s if "/" in s else f"{USER}/{NOMBRES[s]}" for s in entry["sources"]]


def notebook(entry, todos):
    slug, nuevo = entry["slug"], NOMBRES[entry["slug"]]
    src = open(os.path.join(AQUI, "kernels", entry["codigo"]), encoding="utf-8").read()
    usados_por = [NOMBRES[k["slug"]] for k in todos if entry["slug"] in k["sources"]]
    entradas = "\n".join(f"- `{s}`" for s in fuentes(entry)) or "- Solo los datos de la competencia."
    salen = "\n".join(f"- `{s}`" for s in usados_por) or "- Nadie: es el último paso. Su `submission.csv` es la que se sube a la competencia."
    cabecera = f"""
# {nuevo}

**PetFinder Adoption Prediction · Laboratorio de Implementación II · Maestría en Ciencia de Datos, Universidad Austral**

**Equipo:** {", ".join(EQUIPO)}

{ETAPA_TXT[entry["etapa"]]}

## Qué hace
{QUE_HACE[slug]}

## Entradas
- Datos de la competencia `{COMP}`.
{entradas}

## La usan
{salen}

## Cómo encaja
El modelo final (EXP-058, private 0.49016) es una cadena de 17 notebooks:
1. **6 preprocesamientos** (`examen-lab-ii-preprocesado-*`): fotos, texto y JSON a números.
2. **10 modelos de nivel 1** (`examen-lab-ii-modelo-*`): 5 motores de árboles, 3 redes neuronales y 2 modelos ajustados de punta a punta. Juntos son 50 modelos.
3. **1 stack final** (`examen-lab-ii-modelo-final`): aprende cuánto confiar en cada uno de los 50.

Todos usan la misma partición, `StratifiedGroupKFold(5, shuffle=True, random_state=42)` agrupada por `RescuerID`: ninguna mascota de un rescatista de validación se usa para entrenar. Código fuente: `orquestador/kernels/{entry["codigo"]}` en el repositorio del equipo; configuración exacta: `orquestador/configs_exp058.json` (`{slug}`).
"""
    celdas = [md(cabecera),
              md("## Configuración\nLos parámetros de esta corrida, tal como se usaron para el resultado informado. El código de abajo los lee con `CONFIG.get(...)`; lo que no figura acá toma su valor por defecto."),
              code(f"# Configuración exacta de {slug} (orquestador/configs_exp058.json)\nCONFIG = {pprint.pformat(entry['config'], sort_dicts=False, width=100)}")]
    partes = cortar_en_secciones(src)
    if len(partes) > 1:
        celdas.append(md("## Código\nEl código está separado en sus secciones, cada una con una nota de qué hace."))
        for titulo, parte in partes:
            nota = nota_seccion(titulo)
            if nota:
                celdas.append(md(nota))
            celdas.append(code(parte))
    else:
        celdas.append(md("## Código\nScript completo del kernel, en una sola celda (sus comentarios internos están en inglés). Qué calcula, en resumen, está arriba en **Qué hace**."))
        celdas.append(code(src))
    nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    meta = {"id": f"{USER}/{nuevo}", "title": nuevo, "code_file": f"{nuevo}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": bool(entry["gpu"]),
            "enable_internet": bool(entry["internet"]), "dataset_sources": [], "competition_sources": [COMP],
            "kernel_sources": fuentes(entry)}
    return nb, meta


def armar():
    entries = json.load(open(MANIFIESTO, encoding="utf-8"))["kernels"]
    assert set(NOMBRES) == {e["slug"] for e in entries}, "el manifiesto cambió: revisar NOMBRES"
    for e in entries:
        nb, meta = notebook(e, entries)
        d = os.path.join(SALIDA, NOMBRES[e["slug"]])
        os.makedirs(d, exist_ok=True)
        json.dump(nb, open(os.path.join(d, meta["code_file"]), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        # control: todo el código de la notebook compila junto
        compile("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), meta["code_file"], "exec")
    return entries


def kaggle(*args):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONUTF8="1"))
    return (p.stdout or "") + (p.stderr or "")


def estado(slug):
    out = kaggle("kernels", "status", f"{USER}/{slug}").lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return "no existe"


def subir(nuevo):
    while True:  # el límite de 2 GPU a la vez rechaza el push: se reintenta hasta que haya lugar
        out = kaggle("kernels", "push", "-p", os.path.join(SALIDA, nuevo))
        m = re.search(r"[Vv]ersion (\d+) successfully pushed", out)
        if m:
            print(nuevo, "-> version", m.group(1), flush=True)
            return int(m.group(1))
        print(nuevo, "no se pudo subir todavía:", out.strip()[-160:], flush=True)
        time.sleep(120)


def correr(entries):
    versiones = {}
    for etapa in ORDEN:
        lote = [e for e in entries if e["etapa"] == etapa]
        for e in lote:
            nuevo = NOMBRES[e["slug"]]
            st = estado(nuevo)
            if st in ("complete", "running", "queued"):
                print(nuevo, "ya está en Kaggle (" + st + "): no se vuelve a subir", flush=True)
                continue
            versiones[nuevo] = subir(nuevo)
        pendientes = {NOMBRES[e["slug"]] for e in lote}
        while pendientes:
            time.sleep(60)
            for n in sorted(pendientes):
                st = estado(n)
                if st in ("error", "cancel"):
                    raise SystemExit(f"{n} terminó en {st}: https://www.kaggle.com/code/{USER}/{n}")
                if st == "complete":
                    print(n, "complete", flush=True)
                    pendientes.discard(n)
        print("== etapa", etapa, "lista", flush=True)
    final = NOMBRES["lab2-stack-final"]
    d = os.path.join(REPO, "experiments", "EXP-058", "salida")
    os.makedirs(d, exist_ok=True)
    print(kaggle("kernels", "output", f"{USER}/{final}", "-p", d)[-300:], flush=True)
    v = versiones.get(final, 1)  # si ya estaba subida de una corrida anterior, es la versión 1
    msg = "EXP-058 stack final (cadena publicada en rodriguezandresed, notebooks examen-lab-ii-*)"
    print("submit:", kaggle("competitions", "submit", COMP, "-k", f"{USER}/{final}", "-v", str(v), "-f", "submission.csv", "-m", msg)[-200:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--armar", action="store_true")
    ap.add_argument("--correr", action="store_true")
    a = ap.parse_args()
    entries = armar()
    print("notebooks armadas en", SALIDA, "(", len(entries), ")", flush=True)
    if a.correr:
        correr(entries)


if __name__ == "__main__":
    main()
