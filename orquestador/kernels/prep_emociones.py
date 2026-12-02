# Preprocesamiento de emociones de la descripción (el de la cátedra, copia del equipo: preprocesado/texto/).
#
# Para cada mascota, el modelo j-hartmann/emotion-english-distilroberta-base lee Description y devuelve la
# probabilidad de 7 emociones: anger, disgust, fear, joy, neutral, sadness, surprise (suman 1).
# Salida: train.parquet y test.parquet, una fila por PetID y una columna por emoción. El modelo final las lee
# por nombre de archivo ({train,test}.parquet).
#
# Igual que el original: descripción vacía -> el texto "empty"; se corta a 512 tokens.
# Única diferencia: top_k=None en lugar de return_all_scores=True (las versiones nuevas de transformers ya no
# aceptan ese argumento); devuelve lo mismo, con las columnas reordenadas al orden del modelo. Comprobado en EXP-036: reproduce la salida de la cátedra (máx. |dif| 1.2e-06).
import glob, os
import pandas as pd
from transformers import pipeline

try:
    CONFIG
except NameError:
    CONFIG = {}
MODELO = CONFIG.get("modelo", "j-hartmann/emotion-english-distilroberta-base")
OUT = "/kaggle/working"


def buscar(archivo):
    # Kaggle monta la competencia en /kaggle/input/<nombre>/ o más adentro según cómo se creó el kernel
    for prof in range(0, 5):
        for d in glob.glob("/kaggle/input/" + "*/" * prof):
            if os.path.exists(os.path.join(d, archivo)):
                return os.path.join(d, archivo)
    raise FileNotFoundError(archivo)


train = pd.read_csv(buscar("train/train.csv")).set_index("PetID")
test = pd.read_csv(buscar("test/test.csv")).set_index("PetID")

# GPU si hay (device=0), si no CPU
import torch
clasificador = pipeline("text-classification", model=MODELO, top_k=None, device=0 if torch.cuda.is_available() else -1)


def emociones(df):
    textos = df["Description"].fillna("empty").astype(str).tolist()
    res = clasificador(textos, max_length=512, truncation=True)
    # top_k=None ordena las etiquetas por puntaje; se vuelven a poner en el orden fijo del modelo (anger, ..., surprise),
    # como devolvía return_all_scores. Si no, train y test pueden quedar con las columnas en distinto orden
    orden = [clasificador.model.config.id2label[i] for i in range(len(clasificador.model.config.id2label))]
    return pd.DataFrame([{r["label"]: r["score"] for r in fila} for fila in res], index=df.index)[orden]


emo_train, emo_test = emociones(train), emociones(test)
emo_train.to_parquet(f"{OUT}/train.parquet")
emo_test.to_parquet(f"{OUT}/test.parquet")
print(emo_train.shape, emo_test.shape, list(emo_train.columns))
print(emo_train.describe().round(3).T)
