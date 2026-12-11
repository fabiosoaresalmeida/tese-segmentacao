# -*- coding: utf-8 -*-
r"""
56_comparar_bandas.py - compara os modelos de TODAS AS CLASSES treinados com as diferentes
bandas de entrada, todos avaliados pelo 55 com TTA nas mesmas 3 ortos de teste
(126-I-3, 126-II-4, 126-IV-3):

  RGB+NIR   1_4bandas_NIR/2_Avaliacao        (55)
  RGB       3_3bandas_RGB/2_Avaliacao        (3_3bandas_RGB/4_avaliar_rgb_TTA.py)
  RGB+nDSM  4_4bandas_RGB_nDSM/2_Avaliacao   (4_4bandas_RGB_nDSM/4_avaliar_rgb_ndsm_TTA.py)

Le so os CSV das avaliacoes (metricas_globais.csv e metricas_classe.csv): nao usa o arcpy,
a GPU nem as pastas do PC, basta o Python com a biblioteca padrao. Para cada variante usa a
pasta 2_Avaliacao deste repositorio; se nao existir la, usa a pasta da avaliacao no PC
(D:\DL\Avaliacao\...). Com --pc usa sempre as pastas do PC. Uma variante sem avaliacao e
saltada com um aviso.

Para cada agrupamento do 55 (completa, generalizada, rede_viaria, ocupacao sem construcoes
e vias...) e para o TOTAL das 3 ortos:
  - metricas globais (OA, kappa, mIoU, fwIoU, F1 macro) de cada variante;
  - F1 por classe de cada variante;
  - diferencas, em pontos, entre as variantes com avaliacao:
      RGB      - RGB+NIR    efeito de tirar o NIR
      RGB+nDSM - RGB        efeito de acrescentar o nDSM ao RGB
      RGB+nDSM - RGB+NIR    nDSM ou NIR como 4.a banda

Saidas em 5_Avaliacao_Figuras/comparacao_bandas/ (ou na pasta indicada com --saida):
  comparacao_bandas.txt            tabelas para ler
  comparacao_bandas_globais.csv    uma linha por modelo, agrupamento e metrica (separador ;)
  comparacao_bandas_classes.csv    uma linha por modelo, agrupamento e classe

Correr em qualquer Python 3 (no PC, o do ArcGIS Pro serve):
    python 56_comparar_bandas.py
    python 56_comparar_bandas.py --pc
    python 56_comparar_bandas.py --saida D:\DL\Avaliacao\comparacao_todas_classes
"""
import os
import sys
import csv
from datetime import datetime

AQUI = os.path.dirname(os.path.abspath(__file__))
TODAS = os.path.dirname(AQUI)

# (nome, pasta 2_Avaliacao no repositorio, pasta da avaliacao no PC, sufixo do rotulo do modelo)
VARIANTES = [
    ("RGB+NIR",  os.path.join(TODAS, "1_4bandas_NIR", "2_Avaliacao"),
     r"D:\DL\Avaliacao\126_todas_classes_TTA", ""),
    ("RGB",      os.path.join(TODAS, "3_3bandas_RGB", "2_Avaliacao"),
     r"D:\DL\Avaliacao\126_todas_classes_rgb_TTA", "_rgb"),
    ("RGB+nDSM", os.path.join(TODAS, "4_4bandas_RGB_nDSM", "2_Avaliacao"),
     r"D:\DL\Avaliacao\126_todas_classes_rgb_ndsm_TTA", "_rgb_ndsm"),
]
# diferencas a calcular: (variante A, variante B, o que mede) -> A - B
DIFERENCAS = [
    ("RGB", "RGB+NIR", "tirar o NIR"),
    ("RGB+nDSM", "RGB", "acrescentar o nDSM ao RGB"),
    ("RGB+nDSM", "RGB+NIR", "nDSM em vez de NIR"),
]
MODELOS = ["samlora_todas", "deeplabv3_todas", "unet_todas"]     # rotulos base (sem o sufixo)
METRICAS = [("exatidao_global", "OA"), ("kappa", "kappa"), ("mIoU", "mIoU"), ("fwIoU", "fwIoU"),
            ("F1_macro", "F1mac")]

USAR_PC = "--pc" in sys.argv
SAIDA = sys.argv[sys.argv.index("--saida") + 1] if "--saida" in sys.argv else os.path.join(AQUI, "comparacao_bandas")


def ler(pasta, nome):
    caminho = os.path.join(pasta, nome)
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if r["orto"] == "TOTAL"]


def carregar():
    """G[var][(modelo, agr)] = linha global ; F[var][(modelo, agr, classe)] = F1 ; origem[var] = pasta."""
    G, F, origem = {}, {}, {}
    for nome, repo, pc, suf in VARIANTES:
        for pasta in ([pc] if USAR_PC else [repo, pc]):
            g, c = ler(pasta, "metricas_globais.csv"), ler(pasta, "metricas_classe.csv")
            if g is not None and c is not None:
                break
        else:
            print(f"AVISO: sem avaliacao {nome} ({repo} nem {pc}) - variante saltada")
            continue
        base = {m + suf: m for m in MODELOS}
        G[nome] = {(base[r["modelo"]], r["agrupamento"]): r for r in g if r["modelo"] in base}
        F[nome] = {(base[r["modelo"]], r["agrupamento"], r["nome"]): float(r["F1"])
                   for r in c if r["modelo"] in base}
        origem[nome] = pasta
    return G, F, origem


def main():
    G, F, origem = carregar()
    vars_ok = [v[0] for v in VARIANTES if v[0] in G]
    if len(vars_ok) < 2:
        raise SystemExit(f"Sao precisas pelo menos 2 variantes com avaliacao; ha {vars_ok}")
    difs = [d for d in DIFERENCAS if d[0] in vars_ok and d[1] in vars_ok]
    agrupamentos = list(dict.fromkeys(k[1] for v in vars_ok for k in G[v]))

    txt = ["TODAS AS CLASSES: bandas de entrada - total das 3 ortos de teste, com TTA",
           f"Data: {datetime.now():%Y-%m-%d %H:%M}", "Avaliacoes usadas:"]
    txt += [f"  {v:<9} {os.path.relpath(origem[v], TODAS) if origem[v].startswith(TODAS) else origem[v]}"
            for v in vars_ok]
    txt += ["Diferencas em pontos (positivo = a primeira variante e melhor):"]
    txt += [f"  {a} - {b}: {o}" for a, b, o in difs]

    def fmt(v):
        return f"{v:>9.3f}" if v is not None else f"{'-':>9}"

    def dif(a, b):
        return f"{100 * (a - b):>+11.1f}" if a is not None and b is not None else f"{'-':>11}"

    cab_dif = "".join(f"{a + '-' + b:>22}" for a, b, _ in difs)
    lin_g, lin_c = [], []
    for agr in agrupamentos:
        txt += ["", "=" * 110, f"AGRUPAMENTO: {agr}", "=" * 110]
        for k, n in METRICAS:
            cab = f"{n:<18}" + "".join(f"{v:>9}" for v in vars_ok) + cab_dif
            txt += ["", cab, "-" * len(cab)]
            for m in MODELOS:
                vals = {v: (float(G[v][(m, agr)][k]) if (m, agr) in G[v] else None) for v in vars_ok}
                if all(x is None for x in vals.values()):
                    continue
                txt.append(f"{m:<18}" + "".join(fmt(vals[v]) for v in vars_ok) +
                           "".join(f"{dif(vals[a], vals[b]):>22}" for a, b, _ in difs))
                reg = {"modelo": m, "agrupamento": agr, "metrica": n}
                reg.update({v: (round(vals[v], 4) if vals[v] is not None else "") for v in vars_ok})
                reg.update({f"dif_{a}_menos_{b}_pp": (round(100 * (vals[a] - vals[b]), 2)
                                                      if vals[a] is not None and vals[b] is not None else "")
                            for a, b, _ in difs})
                lin_g.append(reg)

        classes = list(dict.fromkeys(k[2] for v in vars_ok for k in F[v] if k[1] == agr))
        for m in MODELOS:
            if not any((m, agr, cl) in F[v] for v in vars_ok for cl in classes):
                continue
            cab = f"  F1 {m:<20}" + "".join(f"{v:>9}" for v in vars_ok) + cab_dif
            txt += ["", cab, "  " + "-" * (len(cab) - 2)]
            for cl in classes:
                vals = {v: F[v].get((m, agr, cl)) for v in vars_ok}
                if all(x is None for x in vals.values()):
                    continue
                txt.append(f"  {cl[:22]:<23}" + "".join(fmt(vals[v]) for v in vars_ok) +
                           "".join(f"{dif(vals[a], vals[b]):>22}" for a, b, _ in difs))
                reg = {"modelo": m, "agrupamento": agr, "classe": cl}
                reg.update({f"F1_{v}": (round(vals[v], 4) if vals[v] is not None else "") for v in vars_ok})
                reg.update({f"dif_{a}_menos_{b}_pp": (round(100 * (vals[a] - vals[b]), 2)
                                                      if vals[a] is not None and vals[b] is not None else "")
                            for a, b, _ in difs})
                lin_c.append(reg)

    os.makedirs(SAIDA, exist_ok=True)
    for nome, linhas in (("comparacao_bandas_globais.csv", lin_g), ("comparacao_bandas_classes.csv", lin_c)):
        with open(os.path.join(SAIDA, nome), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0]), delimiter=";")
            w.writeheader()
            w.writerows(linhas)
    with open(os.path.join(SAIDA, "comparacao_bandas.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\nGravado em {SAIDA}")


if __name__ == "__main__":
    main()
