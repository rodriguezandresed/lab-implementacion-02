"""EXP-049: Fusion CLIP-L/14 + DINOv2-S promedio con SVD(20) unico sobre EXP-040.

Script aislado para correr en Kaggle (CPU, sin internet).
Evalua en la misma sesion el baseline vigente (040) y la variante (049) sobre
5 particiones StratifiedGroupKFold(5) agrupadas por RescuerID (seeds 42, 1, 2, 3, 4),
y entrena la variante con KFold(5) para generar submission.csv.
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import KFold, StratifiedGroupKFold

CONFIG = {
    "exp": "EXP-049",
    "n_svd": 20,
    "specs": {
        "040": {
            "img": "clip-l14_mean",
            "l2_norm": False,
            "emo": "catedra",
            "drop": ["RescuerID"],
        },
        "049": {
            "img": ["clip-l14_mean", "dinov2-s_mean"],
            "l2_norm": True,
            "emo": "catedra",
            "drop": ["RescuerID"],
        },
    },
    "pares": [("049", "040")],
    "ref_kfold": "EXP-040: 0.4683",
    "seeds": [42, 1, 2, 3, 4],
    "variante": "049",
}

OUT = "/kaggle/working"
N_SVD = CONFIG["n_svd"]
BEST_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    colsample_bytree=0.6,
    random_state=42,
    verbose=-1,
)


def buscar(archivo):
    for prof in range(0, 5):
        for d in glob.glob("/kaggle/input/" + "*/" * prof):
            ruta = os.path.join(d, archivo)
            if os.path.exists(ruta):
                return ruta
    raise FileNotFoundError(
        f"{archivo} no esta en /kaggle/input: {sorted(glob.glob('/kaggle/input/*/*'))[:60]}"
    )


def l2_normalizar_filas(df_emb):
    vals = df_emb.values.astype("float32", copy=True)
    norms = np.linalg.norm(vals, axis=1, keepdims=True)
    ok = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
    vals[ok] = vals[ok] / norms[ok]
    return pd.DataFrame(vals, index=df_emb.index, columns=df_emb.columns)


def cargar_img(spec, parte):
    fuentes = spec["img"]
    if isinstance(fuentes, str):
        return pd.read_parquet(buscar(f"img_{fuentes}_{parte}.parquet"))
    bloques = []
    for nombre in fuentes:
        emb = pd.read_parquet(buscar(f"img_{nombre}_{parte}.parquet"))
        if spec.get("l2_norm", False):
            emb = l2_normalizar_filas(emb)
        bloques.append(emb)
    comb = pd.concat(bloques, axis=1, join="inner")
    comb.columns = [f"img_feat_{i + 1}" for i in range(comb.shape[1])]
    return comb


def emociones(fuente, parte):
    return pd.read_parquet(
        buscar(f"{parte}.parquet" if fuente == "catedra" else f"emo_{fuente}_{parte}.parquet")
    )


def armar(df, parte, spec):
    """Mismo orden de columnas que EXP-040: tabulares, emociones, img_feat_*, txt_stats, img_stats, rescuer_count."""
    df = df.join(emociones(spec.get("emo", "catedra"), parte))
    df = df.join(cargar_img(spec, parte)).select_dtypes(exclude="O")
    df = df.join(pd.read_parquet(buscar(f"txt_stats_{parte}.parquet")))
    df = df.join(pd.read_parquet(buscar(f"img_stats_{parte}.parquet")))
    rescatista = df["RescuerID"].astype(str)
    df["rescuer_count"] = rescatista.map(rescatista.value_counts()).astype(int)
    return df.drop(columns=spec.get("drop", []))


def reducir(X, svd, IMG):
    Z = pd.DataFrame(np.nan, index=X.index, columns=[f"img_svd_{i}" for i in range(N_SVD)])
    tiene = X[IMG].notna().all(axis=1)
    if tiene.any():
        Z.loc[tiene] = svd.transform(X.loc[tiene, IMG].values)
    return X.drop(columns=IMG).join(Z)


def cortes_cuantiles(p, y):
    props = y.value_counts(normalize=True).sort_index().reindex(range(5), fill_value=0).values
    return np.quantile(p, np.cumsum(props)[:-1])


def correr(train_df, test_df, folds):
    IMG = [c for c in train_df.columns if c.startswith("img_feat_")]
    fold_preds, test_out = [], []
    for fold in folds:
        X_train = train_df.drop(fold).drop("AdoptionSpeed", axis=1).select_dtypes(exclude="O")
        y_train = train_df.drop(fold)["AdoptionSpeed"]
        X_valid = train_df.loc[fold].drop("AdoptionSpeed", axis=1).select_dtypes(exclude="O")
        X_test = test_df[X_train.columns]
        svd = TruncatedSVD(n_components=N_SVD, random_state=42)  # fit solo con el train del fold
        svd.fit(X_train.loc[X_train[IMG].notna().all(axis=1), IMG].values)
        X_train = reducir(X_train, svd, IMG)
        X_valid = reducir(X_valid, svd, IMG)
        X_test = reducir(X_test, svd, IMG)
        learner = LGBMRegressor(**BEST_PARAMS)
        learner.fit(X_train, y_train)
        p_valid = learner.predict(X_valid)
        fold_preds.append(pd.Series(np.digitize(p_valid, cortes_cuantiles(p_valid, y_train)), index=fold))
        test_out.append(pd.Series(learner.predict(X_test), index=test_df.index))
    p_test = sum(test_out) / len(test_out)
    t = pd.Series(np.digitize(p_test, cortes_cuantiles(p_test, train_df["AdoptionSpeed"])), index=test_df.index)
    return pd.concat(fold_preds), t.rename("AdoptionSpeed"), len(IMG)


def main():
    train = pd.read_csv(buscar("train/train.csv")).set_index("PetID")
    test = pd.read_csv(buscar("test/test.csv")).set_index("PetID")
    folds_kf = [train.index[v] for _, v in KFold(5).split(train)]

    cat_cols = [
        "Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "FurLength", "MaturitySize", "Vaccinated", "Dewormed", "Sterilized",
        "Health", "State", "RescuerID",
    ]
    for c in cat_cols:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")

    def qwk_por_fold(pred, folds):
        return [cohen_kappa_score(train.loc[f, "AdoptionSpeed"], pred.loc[f], weights="quadratic") for f in folds]

    specs, pares, seeds = CONFIG["specs"], CONFIG["pares"], CONFIG["seeds"]
    datos = {n: (armar(train, "train", s), armar(test, "test", s)) for n, s in specs.items()}
    sin_img = {}
    for n, (tr, te) in datos.items():
        assert len(tr) == len(train) and len(te) == len(test)
        sin_tr = int(tr.filter(like="img_feat_").isna().all(axis=1).sum())
        sin_te = int(te.filter(like="img_feat_").isna().all(axis=1).sum())
        sin_img[n] = {"train": sin_tr, "test": sin_te}
        print(
            f"spec {n}: cols={tr.shape[1] - 1} | img_dims={len(tr.filter(like='img_feat_').columns)} "
            f"| sin_img train={sin_tr} test={sin_te}",
            flush=True,
        )

    qwk = {}
    for s in seeds:
        fg = [
            train.index[v]
            for _, v in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(
                train, train["AdoptionSpeed"], groups=train["RescuerID"]
            )
        ]
        for n in specs:
            pred, _, _ = correr(datos[n][0], datos[n][1], fg)
            qwk[(n, s)] = qwk_por_fold(pred, fg)
            print(f"seed {s} spec {n}: media {np.mean(qwk[(n, s)]):.4f}", flush=True)

    lineas = []
    res = {
        "exp": CONFIG["exp"],
        "seeds": seeds,
        "specs": specs,
        "sin_img": sin_img,
        "qwk": {f"{n}_{s}": v for (n, s), v in qwk.items()},
        "pares": {},
    }
    medias = pd.DataFrame(
        {n: [np.mean(qwk[(n, s)]) for s in seeds] for n in specs},
        index=[f"seed_{s}" for s in seeds],
    )
    res["medias_por_seed"] = {n: medias[n].tolist() for n in specs}
    res["qwk_mean"] = {n: float(medias[n].mean()) for n in specs}
    res["qwk_std_seeds"] = {n: float(medias[n].std(ddof=1)) for n in specs}

    lineas += [
        "QWK medio por seed (folds agrupados por RescuerID)",
        medias.round(4).to_string(),
        "promedio " + "  ".join(f"{n} {medias[n].mean():.4f} (std {medias[n].std(ddof=1):.4f})" for n in specs),
        "",
    ]

    for v, b in pares:
        d_fold = np.array([np.array(qwk[(v, s)]) - np.array(qwk[(b, s)]) for s in seeds])
        d_seed = d_fold.mean(axis=1)
        r = {
            "delta_media": float(d_fold.mean()),
            "delta_min_seed": float(d_seed.min()),
            "delta_max_seed": float(d_seed.max()),
            "seeds_mejoran": int((d_seed > 0).sum()),
            "seeds_empeoran": int((d_seed < 0).sum()),
            "folds_mejoran": int((d_fold > 0).sum()),
            "delta_por_seed": d_seed.tolist(),
        }
        if r["delta_media"] > 0.02:
            r["decision"] = "sospechar y frenar (delta > +0.02)"
        elif r["delta_media"] >= 0.004 and r["seeds_mejoran"] >= 4:
            r["decision"] = "gana la variante"
        elif r["delta_media"] <= -0.004 or r["seeds_empeoran"] >= 4:
            r["decision"] = "pierde la variante"
        else:
            r["decision"] = "empate"
        res["pares"][f"{v}_vs_{b}"] = r
        lineas.append(
            f"{v} vs {b}: delta {r['delta_media']:+.4f} "
            f"(por seed {r['delta_min_seed']:+.4f} a {r['delta_max_seed']:+.4f}), "
            f"mejora en {r['seeds_mejoran']}/5 seeds y {r['folds_mejoran']}/25 folds -> {r['decision']}"
        )
        lineas.append("   por seed: " + "  ".join(f"{s}:{d:+.4f}" for s, d in zip(seeds, d_seed)))

    txt = "\n".join(lineas)
    print("== resultado ==\n" + txt, flush=True)
    with open(f"{OUT}/resultado.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    # Submission: la variante con KFold(5), igual que EXP-040
    var = CONFIG["variante"]
    tr_v, te_v = datos[var]
    pred_k, test_preds, _ = correr(tr_v, te_v, folds_kf)
    kf = float(np.mean(qwk_por_fold(pred_k, folds_kf)))
    linea_kf = f"CV KFold(5) del modelo de la submission: {kf:.4f} ({CONFIG['ref_kfold']})"
    print(linea_kf, flush=True)
    with open(f"{OUT}/resultado.txt", "a", encoding="utf-8") as f:
        f.write(linea_kf + "\n")

    res["qwk_kfold_submission"] = kf
    with open(f"{OUT}/results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    test_preds.to_csv(f"{OUT}/submission.csv")
    print("distribucion submission:", test_preds.value_counts().sort_index().to_dict(), flush=True)


if __name__ == "__main__":
    main()
