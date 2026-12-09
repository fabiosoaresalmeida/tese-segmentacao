# -*- coding: utf-8 -*-
r"""
5_comparar_variantes.py - compara os modelos de TODAS AS CLASSES treinados com as diferentes
bandas de entrada, todos avaliados pelo 55 com TTA nas mesmas 3 ortos de teste:

  RGB+NIR   (55, pasta 4_TodasClasses)
  RGB       (4_avaliar_rgb_TTA.py, pasta TodasClasses_RGB)
  RGB+nDSM  (4_avaliar_rgb_ndsm_TTA.py, esta pasta)

Le so os CSV das avaliacoes (nao precisa do arcpy nem da GPU). Uma variante cuja avaliacao
ainda nao exista e saltada com um aviso.

Para cada agrupamento (completa, generalizada, rede_viaria, ocupacao_sem_constr_vias, ...)
e para o TOTAL das 3 ortos de teste:
  - metricas globais (OA, kappa, mIoU, fwIoU, F1 macro) de cada variante;
  - F1 por classe de cada variante;
  - diferencas do RGB+nDSM: contra o RGB (o que o nDSM acrescenta) e contra o RGB+NIR
    (nDSM ou NIR como 4.a banda), em pontos.

Saidas em D:\DL\Avaliacao\126_todas_classes_rgb_ndsm_TTA:
  comparacao_variantes_globais.csv, comparacao_variantes_classes.csv,
  comparacao_variantes.txt (tabela legivel)

Correr no Python Command Prompt do ArcGIS Pro (ou em qualquer Python 3):
    python 5_comparar_variantes.py
"""
import os
import csv
from datetime import datetime

import comum_todas_rgb_ndsm as C

METRICAS = [("exatidao_global", "OA"), ("kappa", "kappa"), ("mIoU", "mIoU"), ("fwIoU", "fwIoU"),
            ("F1_macro", "F1mac")]
ALVO = "RGB+nDSM"                     # a variante desta pasta
CONTRA = ["RGB", "RGB+NIR"]           # diferencas calculadas: ALVO - cada uma destas


def ler(pasta, nome):
    caminho = os.path.join(pasta, nome)
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if r["orto"] == "TOTAL"]


def main():
    # G[var][(modelo_base, agr)] = linha global ; F[var][(modelo_base, agr, classe)] = F1
    G, F, vars_ok = {}, {}, []
    for nome, pasta, suf in C.VARIANTES:
        g, c = ler(pasta, "metricas_globais.csv"), ler(pasta, "metricas_classe.csv")
        if g is None or c is None:
            print(f"AVISO: sem avaliacao {nome} em {pasta} - variante saltada")
            continue
        base = {rot + suf: rot for rot in C.MODELOS.values()}
        G[nome] = {(base[r["modelo"]], r["agrupamento"]): r for r in g if r["modelo"] in base}
        F[nome] = {(base[r["modelo"]], r["agrupamento"], r["nome"]): float(r["F1"]) for r in c if r["modelo"] in base}
        vars_ok.append(nome)
    if ALVO not in vars_ok:
        raise FileNotFoundError(f"Falta a avaliacao {ALVO} em {C.AVAL} (correr o 4_avaliar_rgb_ndsm_TTA.py)")
    contra = [v for v in CONTRA if v in vars_ok]
    agrupamentos = list(dict.fromkeys(k[1] for v in vars_ok for k in G[v]))

    lin_g, lin_c = [], []
    txt = ["TODAS AS CLASSES: bandas de entrada - total das 3 ortos de teste, com TTA",
           f"Data: {datetime.now():%Y-%m-%d %H:%M}"]
    txt += [f"  {n}: {p}" for n, p, _ in C.VARIANTES if n in vars_ok]
    txt.append(f"Diferencas = {ALVO} - outra variante, em pontos (positivo = o {ALVO} e melhor)")

    def fmt(v):
        return f"{v:>8.3f}" if v is not None else f"{'-':>8}"

    def dif(a, b):
        return f"{100 * (a - b):>+8.1f}" if a is not None and b is not None else f"{'-':>8}"

    for agr in agrupamentos:
        txt += ["", "=" * 100, f"AGRUPAMENTO: {agr}", "=" * 100]
        for k, n in METRICAS:
            cab = f"{n + ' por modelo':<20}" + "".join(f"{v:>10}" for v in vars_ok) + \
                  "".join(f"{'dif ' + c:>13}" for c in contra)
            txt += ["", cab, "-" * len(cab)]
            for rot in C.MODELOS.values():
                vals = {v: (float(G[v][(rot, agr)][k]) if (rot, agr) in G[v] else None) for v in vars_ok}
                txt.append(f"{rot:<20}" + "".join(f"{fmt(vals[v]):>10}" for v in vars_ok) +
                           "".join(f"{dif(vals[ALVO], vals[c]):>13}" for c in contra))
                reg = {"modelo": rot, "agrupamento": agr, "metrica": n}
                reg.update({v: (round(vals[v], 4) if vals[v] is not None else "") for v in vars_ok})
                reg.update({f"dif_{c}_pp": (round(100 * (vals[ALVO] - vals[c]), 2)
                                            if vals[ALVO] is not None and vals[c] is not None else "")
                            for c in contra})
                lin_g.append(reg)

        nomes_cl = list(dict.fromkeys(k[2] for v in vars_ok for k in F[v] if k[1] == agr))
        for rot in C.MODELOS.values():
            cab = f"  F1 {rot:<21}" + "".join(f"{v:>10}" for v in vars_ok) + \
                  "".join(f"{'dif ' + c:>13}" for c in contra)
            txt += ["", cab, "  " + "-" * (len(cab) - 2)]
            for cl in nomes_cl:
                vals = {v: F[v].get((rot, agr, cl)) for v in vars_ok}
                if all(x is None for x in vals.values()):
                    continue
                txt.append(f"  {cl[:23]:<24}" + "".join(f"{fmt(vals[v]):>10}" for v in vars_ok) +
                           "".join(f"{dif(vals[ALVO], vals[c]):>13}" for c in contra))
                reg = {"modelo": rot, "agrupamento": agr, "classe": cl}
                reg.update({f"F1_{v}": (round(vals[v], 4) if vals[v] is not None else "") for v in vars_ok})
                reg.update({f"dif_{c}_pp": (round(100 * (vals[ALVO] - vals[c]), 2)
                                            if vals[ALVO] is not None and vals[c] is not None else "")
                            for c in contra})
                lin_c.append(reg)

    os.makedirs(C.AVAL, exist_ok=True)
    for nome, linhas in (("comparacao_variantes_globais.csv", lin_g), ("comparacao_variantes_classes.csv", lin_c)):
        if linhas:
            with open(os.path.join(C.AVAL, nome), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(linhas[0]), delimiter=";")
                w.writeheader()
                w.writerows(linhas)
    with open(os.path.join(C.AVAL, "comparacao_variantes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\nGravado em {C.AVAL}")


if __name__ == "__main__":
    main()
