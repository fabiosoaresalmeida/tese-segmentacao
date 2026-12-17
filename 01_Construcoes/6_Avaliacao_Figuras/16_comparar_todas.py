# -*- coding: utf-8 -*-
r"""
16_comparar_todas.py - compara TODAS as fases das construcoes (A, B, C, D, E) a partir dos CSV
das pastas 2_Avaliacao/ deste repositorio. Nao usa o arcpy, a GPU nem as pastas do PC: basta o
Python com a biblioteca padrao (o matplotlib, se existir, e usado so para o grafico).

  A  R, G, B, NIR                 1_4bandas_NIR/2_Avaliacao
  B  R, G, B, NIR + MDS           2_5bandas_MDS/2_Avaliacao
  C  R, G, B, NIR + nDSM          3_5bandas_nDSM/2_Avaliacao
  D  R, G, B                      4_3bandas_RGB/2_Avaliacao
  E  R, G, B + nDSM               5_4bandas_RGB_nDSM/2_Avaliacao

Usa o TOTAL das 3 ortos de teste e a referencia REFERENCIA (edicao, por omissao). As metricas por
objeto sao dos poligonos regularizados (produto final); F1px e kappa sao da classificacao.

Saidas (pasta 6_Avaliacao_Figuras/comparacao_fases/, ou a indicada com --saida):
  comparacao_fases.txt              tabelas para ler (e para a tese):
                                      1. F1 por objeto, modelo x fase
                                      2. todas as metricas, por modelo e fase
                                      3. diferencas entre fases (efeito do nDSM, do NIR e do MDS)
                                      4. F1 por objeto por ortofoto
                                      5. detecao por classe de area
                                      6. classificacao de todos os modelos avaliados
  comparacao_fases.csv              todas as metricas, uma linha por modelo e fase (separador ;)
  comparacao_diferencas.csv         as diferencas entre fases, uma linha por modelo e comparacao
  comparacao_f1_objeto.png          grafico de barras do F1 por objeto (se houver matplotlib);
                                    barras tracejadas = modelos cortados cedo pela paragem antecipada

Correr em qualquer Python (por exemplo, o do ArcGIS Pro), na pasta 01_Construcoes\6_Avaliacao_Figuras:
    python 16_comparar_todas.py
    python 16_comparar_todas.py --referencia fotogrametria
    python 16_comparar_todas.py --saida D:\outra\pasta
"""
import os
import sys
import csv
import argparse
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP

PASTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(PASTA_SCRIPT)                     # 01_Construcoes

# ============================================================ CONFIGURACAO
# (letra, descricao curta, pasta com os CSV, regime de treino)
FASES = [
    ("A", "RGB+NIR",      "1_4bandas_NIR/2_Avaliacao",      "20 epocas fixas"),
    ("B", "RGB+NIR+MDS",  "2_5bandas_MDS/2_Avaliacao",      "20 epocas fixas"),
    ("C", "RGB+NIR+nDSM", "3_5bandas_nDSM/2_Avaliacao",     "20 epocas fixas"),
    ("D", "RGB",          "4_3bandas_RGB/2_Avaliacao",      "ate 50 epocas, paragem antecipada"),
    ("E", "RGB+nDSM",     "5_4bandas_RGB_nDSM/2_Avaliacao", "ate 50 epocas, paragem antecipada"),
]
# Modelos comparados entre fases: (inicio do nome da pasta do modelo, nome a mostrar)
MODELOS = [
    ("unet_resnet50_b",     "U-Net ResNet-50"),
    ("unet_resnet152_b",    "U-Net ResNet-152"),
    ("deeplab_resnet101_b", "DeepLabV3 ResNet-101"),
    ("samlora_vit_l_b",     "SAMLoRA ViT-L"),
]
# Diferencas entre fases: (rotulo, fase 1, fase 2) -> fase 1 - fase 2
DIFERENCAS = [
    ("nDSM com NIR (C - A)",       "C", "A"),
    ("nDSM sem NIR (E - D)",       "E", "D"),
    ("NIR sem nDSM (A - D)",       "A", "D"),
    ("NIR com nDSM (C - E)",       "C", "E"),
    ("MDS (B - A)",                "B", "A"),
    ("nDSM em vez do NIR (E - A)", "E", "A"),
]
# Metricas: (chave, ficheiro, coluna, produto/etapa, legenda, casas decimais, maior_e_melhor)
METRICAS = [
    ("F1px",  "pixel",  "F1",                    "classificacao", "F1 ao pixel (classificacao)", 3, True),
    ("kappa", "pixel",  "kappa",                 "classificacao", "kappa (classificacao)", 3, True),
    ("F1pg",  "pixel",  "F1",                    "poligonos_reg", "F1 ao pixel (poligonos regularizados)", 3, True),
    ("P",     "objeto", "precision",             "regularizado",  "precisao por objeto", 3, True),
    ("R",     "objeto", "recall",                "regularizado",  "sensibilidade por objeto", 3, True),
    ("F1obj", "objeto", "F1",                    "regularizado",  "F1 por objeto", 3, True),
    ("cob",   "objeto", "cobertura50",           "regularizado",  "cobertura >= 50 %", 3, True),
    ("fus",   "objeto", "fusoes",                "regularizado",  "fusoes", 0, False),
    ("IoUob", "objeto", "IoU_medio",             "regularizado",  "IoU medio dos detetados", 3, True),
    ("desl",  "objeto", "desloc_centroide_m",    "regularizado",  "deslocamento do centroide (m)", 2, False),
    ("dcont", "objeto", "dist_contorno_media_m", "regularizado",  "distancia media entre contornos (m)", 2, False),
]
ORTOS = [("126-I-3", "urbana"), ("126-II-3", "mista"), ("126-IV-1", "dispersa")]
CLASSES_AREA = [("0-25", "< 25"), ("25-50", "25-50"), ("50-100", "50-100"), ("100-200", "100-200"), ("200-inf", "> 200")]
MODELO_DETALHE = "unet_resnet50_b"        # modelo das tabelas por ortofoto e por area
# Modelos que a paragem antecipada cortou cedo (marcados no grafico e nas tabelas com *)
CORTADOS = {("D", "unet_resnet152_b"), ("D", "deeplab_resnet101_b"),
            ("E", "deeplab_resnet101_b"), ("E", "samlora_vit_l_b")}
# ============================================================


def ler_csv(pasta, tipo, referencia):
    f = os.path.join(RAIZ, pasta, f"metricas_{tipo}.csv")
    if not os.path.exists(f):
        return []
    with open(f, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh, delimiter=";") if r["referencia"] == referencia]


def escolher(linhas, pref, **filtros):
    """Ultima linha (modelo mais recente por nome) cujo modelo comeca por pref e que cumpre os filtros."""
    c = [r for r in linhas if r["modelo"].startswith(pref) and all(r.get(k) == v for k, v in filtros.items())]
    return sorted(c, key=lambda r: r["modelo"])[-1] if c else None


def arred(v, casas):
    """Arredondamento a meio para cima (0,5045 -> 0,505), igual ao dos README, sem os erros do float."""
    q = Decimal(1).scaleb(-casas)
    return float(Decimal(repr(round(float(v), 10))).quantize(q, rounding=ROUND_HALF_UP))


def fmt(v, casas, sinal=False):
    if v is None:
        return "-"
    v = arred(v, casas)
    return f"{v:+.{casas}f}" if sinal else f"{v:.{casas}f}"


def tabela(cab, linhas, alinhar_esq=1):
    """Tabela de texto com colunas alinhadas (as primeiras alinhar_esq a esquerda)."""
    larg = [max(len(str(x)) for x in col) for col in zip(cab, *linhas)]
    def linha(vals):
        return "  ".join(str(v).ljust(w) if i < alinhar_esq else str(v).rjust(w)
                         for i, (v, w) in enumerate(zip(vals, larg)))
    return [linha(cab), "-" * len(linha(cab))] + [linha(l) for l in linhas]


def main():
    ap = argparse.ArgumentParser(description="Comparacao de todas as fases das construcoes")
    ap.add_argument("--referencia", default="edicao", choices=["edicao", "fotogrametria"])
    ap.add_argument("--saida", default=os.path.join(PASTA_SCRIPT, "comparacao_fases"))
    a = ap.parse_args()
    ref, saida = a.referencia, a.saida
    os.makedirs(saida, exist_ok=True)

    # ------------------------------------------------------------ leitura
    dados = {}          # (fase, pref) -> {metrica: valor, "_modelo": nome}
    brutos = {}         # fase -> {"pixel": [...], "objeto": [...], "por_area": [...]}
    for fase, _, pasta, _ in FASES:
        brutos[fase] = {t: ler_csv(pasta, t, ref) for t in ("pixel", "objeto", "por_area")}
        if not brutos[fase]["objeto"]:
            print(f"AVISO: sem resultados da fase {fase} em {os.path.join(RAIZ, pasta)}")
        for pref, _ in MODELOS:
            d = {}
            for chave, fich, col, prod, _, _, _ in METRICAS:
                filtro = {"orto": "TOTAL", ("produto" if fich == "pixel" else "etapa"): prod}
                r = escolher(brutos[fase][fich], pref, **filtro)
                if r:
                    d[chave] = float(r[col])
                    d["_modelo"] = r["modelo"]
            if d:
                dados[(fase, pref)] = d

    def v(fase, pref, chave):
        return dados.get((fase, pref), {}).get(chave)

    letras = [f[0] for f in FASES]
    txt = [f"COMPARACAO DE TODAS AS FASES - edificios, folha 126",
           f"Data: {datetime.now():%Y-%m-%d %H:%M} | referencia: {ref} | total das 3 ortos de teste | "
           f"poligonos regularizados", ""]
    txt.append("Fases:")
    for fase, desc, pasta, regime in FASES:
        txt.append(f"  {fase}  {desc:13s} {regime:36s} {pasta}")
    txt.append("")

    # ------------------------------------------------------------ 1. F1 por objeto
    txt.append("1. F1 POR OBJETO (modelo x fase)")
    txt += tabela(["modelo"] + [f"{l} {d}" for l, d, _, _ in FASES],
                  [[nome] + [fmt(v(l, pref, "F1obj"), 3) + ("*" if (l, pref) in CORTADOS else "")
                             for l in letras] for pref, nome in MODELOS])
    txt.append("* modelo cortado cedo pela paragem antecipada")
    txt.append("")

    # ------------------------------------------------------------ 2. todas as metricas
    txt.append("2. TODAS AS METRICAS")
    chaves = [m[0] for m in METRICAS]
    linhas_csv = [["modelo", "fase", "bandas", "pasta_modelo"] + chaves]
    for pref, nome in MODELOS:
        lin = []
        for fase, desc, _, _ in FASES:
            if (fase, pref) not in dados:
                continue
            vals = [v(fase, pref, k) for k in chaves]
            lin.append([nome, fase] + [fmt(x, m[5]) for x, m in zip(vals, METRICAS)])
            linhas_csv.append([nome, fase, desc, dados[(fase, pref)].get("_modelo", "")] +
                              ["" if x is None else x for x in vals])
        txt += tabela(["modelo", "fase"] + chaves, lin, alinhar_esq=2)
        txt.append("")

    # ------------------------------------------------------------ 3. diferencas
    txt.append("3. DIFERENCAS ENTRE FASES (fase 1 - fase 2)")
    txt.append("   Nas metricas com (-) melhor = menor (fusoes, desl, dcont), um valor negativo e uma melhoria.")
    linhas_dif = [["modelo", "comparacao"] + chaves]
    for pref, nome in MODELOS:
        lin = []
        for rot, f1, f2 in DIFERENCAS:
            if (f1, pref) not in dados or (f2, pref) not in dados:
                continue
            difs = [None if v(f1, pref, k) is None or v(f2, pref, k) is None else v(f1, pref, k) - v(f2, pref, k)
                    for k in chaves]
            lin.append([nome, rot] + [fmt(d, m[5], sinal=True) for d, m in zip(difs, METRICAS)])
            linhas_dif.append([nome, rot] + ["" if d is None else round(d, 4) for d in difs])
        if lin:
            txt += tabela(["modelo", "comparacao"] + [k + ("(-)" if not m[6] else "") for k, m in zip(chaves, METRICAS)],
                          lin, alinhar_esq=2)
            txt.append("")

    # ------------------------------------------------------------ 4. por ortofoto
    nome_det = dict(MODELOS)[MODELO_DETALHE]
    txt.append(f"4. F1 POR OBJETO POR ORTOFOTO ({nome_det})")
    lin = []
    for orto, tipo in ORTOS:
        row = [f"{orto} ({tipo})"]
        for fase in letras:
            r = escolher(brutos[fase]["objeto"], MODELO_DETALHE, orto=orto, etapa="regularizado")
            row.append(fmt(float(r["F1"]), 3) if r else "-")
        lin.append(row)
    txt += tabela(["ortofoto"] + letras, lin)
    txt.append("")

    # ------------------------------------------------------------ 5. por classe de area
    txt.append(f"5. DETECAO POR CLASSE DE AREA (IoU >= 0,5, %, {nome_det})")
    lin = []
    for classe, rot in CLASSES_AREA:
        row, n = [f"{rot} m2"], "-"
        for fase in letras:
            r = escolher(brutos[fase]["por_area"], MODELO_DETALHE, orto="TOTAL", classe_area_m2=classe)
            row.append(fmt(float(r["taxa_detecao"]) * 100, 1) if r else "-")
            if r:
                n = r["n_ref"]
        lin.append([row[0], n] + row[1:])
    txt += tabela(["area", "n"] + letras, lin)
    txt.append("")

    # ------------------------------------------------------------ 6. classificacao geral
    txt.append("6. CLASSIFICACAO DE TODOS OS MODELOS AVALIADOS (por F1 por objeto)")
    todos = []
    for fase, desc, _, _ in FASES:
        for r in brutos[fase]["objeto"]:
            if r["orto"] == "TOTAL" and r["etapa"] == "regularizado":
                px = escolher(brutos[fase]["pixel"], r["modelo"], orto="TOTAL", produto="classificacao")
                todos.append((float(r["F1"]), fase, desc, r["modelo"], float(px["F1"]) if px else None))
    todos.sort(reverse=True)
    txt += tabela(["#", "fase", "bandas", "modelo", "F1obj", "F1px"],
                  [[i + 1, f, d, m, fmt(f1, 3), fmt(p, 3)] for i, (f1, f, d, m, p) in enumerate(todos)],
                  alinhar_esq=4)
    txt.append("")
    txt.append("Legenda: " + "; ".join(f"{k} = {m[4]}" for k, m in zip(chaves, METRICAS)) + ".")
    txt.append("Nota: as fases D e E usaram paragem antecipada; cada configuracao tem um so treino, por isso")
    txt.append("diferencas de cerca de 0,02 nao sao conclusivas.")

    # ------------------------------------------------------------ gravar
    suf = "" if ref == "edicao" else f"_{ref}"
    texto = "\n".join(txt)
    print(texto)
    with open(os.path.join(saida, f"comparacao_fases{suf}.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    with open(os.path.join(saida, f"comparacao_fases{suf}.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter=";").writerows(linhas_csv)
    with open(os.path.join(saida, f"comparacao_diferencas{suf}.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter=";").writerows(linhas_dif)
    grafico(dados, os.path.join(saida, f"comparacao_f1_objeto{suf}.png"), ref)
    print(f"\nGravado em {saida}")


def grafico(dados, ficheiro, ref):
    """Barras do F1 por objeto: um grupo por modelo, uma barra por fase. Barras tracejadas = modelos
    cortados cedo pela paragem antecipada."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
        from matplotlib.patches import Patch
    except ImportError:
        print("(sem matplotlib: grafico nao gerado)")
        return
    virg = lambda x, casas: f"{arred(x, casas):.{casas}f}".replace(".", ",")
    cores = {"A": "#9AA5B1", "C": "#1F5FA8", "D": "#D9C7A7", "B": "#8C6D46", "E": "#2E9E4A"}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    n = len(FASES)
    w = 0.8 / n
    for j, (fase, desc, _, _) in enumerate(FASES):
        for i, (pref, _) in enumerate(MODELOS):
            y = dados.get((fase, pref), {}).get("F1obj")
            if y is None:
                continue
            x = i + (j - (n - 1) / 2) * w
            cortado = (fase, pref) in CORTADOS
            ax.bar(x, y, w, color=cores.get(fase), edgecolor="white",
                   hatch="///" if cortado else None)
            ax.text(x, y + 0.008, virg(y, 3) + ("*" if cortado else ""), ha="center", va="bottom",
                    fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(MODELOS)))
    ax.set_xticklabels([nome for _, nome in MODELOS])
    ax.set_ylabel("F1 por objeto")
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: virg(x, 1)))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    leg = [Patch(color=cores.get(f), label=f"{f} – {d}") for f, d, _, _ in FASES]
    leg.append(Patch(facecolor="white", edgecolor="#555", hatch="///", label="* cortado pela paragem antecipada"))
    ax.legend(handles=leg, ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    rot = {"edicao": "edição", "fotogrametria": "fotogrametria"}.get(ref, ref)
    ax.set_title(f"F1 por objeto (polígonos regularizados, referência: {rot})", fontsize=10)
    fig.tight_layout()
    fig.savefig(ficheiro, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
