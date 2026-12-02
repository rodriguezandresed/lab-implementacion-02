#!/usr/bin/env bash
# Espera a que terminen los 7 preprocesamientos en Kaggle, sube el modelo final, lo envía a la competencia
# y sube a GitHub el registro de lo publicado y la salida del modelo. Correr desde la raíz del lab.
set -u
LOG=modelo_final/subida_modelo.log
until python -u modelo_final/publicar.py --subir modelo >> "$LOG" 2>&1; do
    # el último mensaje lista el estado de cada preprocesamiento: si alguno falló en Kaggle, se frena
    # y si el que falló es el modelo, el mensaje es "terminó en error": tampoco se reintenta
    if tail -1 "$LOG" | grep -q "'error'\|'cancel'\|en error\|en cancel"; then
        echo "una notebook falló en Kaggle: ver $LOG" | tee -a "$LOG"
        exit 1
    fi
    sleep 300
done
git add modelo_final/subidos.json modelo_final/salida modelo_final/subida.log "$LOG"
git commit -q -m "modelo_final: publicado en Kaggle (7 preprocesamientos + modelo final) y enviado a la competencia

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q origin main
echo "listo: publicado, enviado y subido a GitHub" | tee -a "$LOG"
