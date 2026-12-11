# -*- coding: utf-8 -*-
r"""
verificar_chips.py - verifica uma exportação de chips (Classified Tiles).

Para cada pasta indicada mostra:
  - quantas imagens e etiquetas existem nas pastas images e labels;
  - quantas linhas tem o map.txt e quantas são diferentes (linhas repetidas = chips
    gravados com o mesmo número por instâncias paralelas diferentes);
  - os pares imagem/etiqueta com extensões diferentes (imagem de um sítio e etiqueta
    de outro: pares trocados).

Executar no Python Command Prompt do ArcGIS Pro:
    python verificar_chips.py
"""
import os
from collections import Counter
import arcpy

TRAINING = r"D:\Users\Cap_Almeida\Projeto\126\126_RedeViaria\Training"
PASTAS = [
    r"D:\Users\Cap_Almeida\Projeto\126\126_RedeViaria\Training1\ferrovia_chip512_binario",   # 4 bandas
    os.path.join(TRAINING, "ferrovia_chip512_binario_ndsm"),
    os.path.join(TRAINING, "ferrovia_chip512_binario_rgb"),
]
TOL = 0.01   # metros


def tifs(pasta):
    return sorted(f for f in os.listdir(pasta) if f.lower().endswith((".tif", ".tiff")))


def verificar(pasta):
    print(f"\n=== {pasta}")
    if not os.path.isdir(pasta):
        print("  não existe")
        return
    imgs, labs = tifs(os.path.join(pasta, "images")), tifs(os.path.join(pasta, "labels"))
    print(f"  ficheiros: {len(imgs)} imagens | {len(labs)} etiquetas")

    with open(os.path.join(pasta, "map.txt"), encoding="utf-8") as fh:
        linhas = [" ".join(l.split()[:2]) for l in fh if l.strip()]
    rep = {l: n for l, n in Counter(linhas).items() if n > 1}
    print(f"  map.txt: {len(linhas)} linhas | {len(set(linhas))} diferentes | "
          f"{len(rep)} linhas repetidas ({sum(rep.values()) - len(rep)} a mais)")
    for l, n in list(rep.items())[:5]:
        print(f"    {n}x  {l}")

    trocados = []
    for f in imgs:
        lab = os.path.join(pasta, "labels", f)
        if not os.path.exists(lab):
            continue
        a = arcpy.Describe(os.path.join(pasta, "images", f)).extent
        b = arcpy.Describe(lab).extent
        if max(abs(a.XMin - b.XMin), abs(a.YMin - b.YMin), abs(a.XMax - b.XMax), abs(a.YMax - b.YMax)) > TOL:
            trocados.append((f, round(a.XMin - b.XMin, 1), round(a.YMin - b.YMin, 1)))
    print(f"  pares com imagem e etiqueta em sítios diferentes: {len(trocados)}")
    for f, dx, dy in trocados[:10]:
        print(f"    {f}: desvio da etiqueta {dx} m, {dy} m")


for p in PASTAS:
    verificar(p)