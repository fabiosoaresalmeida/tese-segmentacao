# -*- coding: utf-8 -*-
r"""
47_ilustracoes_RViaria.py - Ilustrações do texto da tese (métricas e rede viária)
que não são geradas pelo 45_figuras_RViaria.py.

Três grupos, cada um independente:
  A. ESQUEMAS (só matplotlib e numpy; correm em qualquer Python)
     fig_1_1_matriz_confusao.png     matriz de confusão e mapa de erros
     fig_1_2_tolerancia.png          princípio das métricas por píxel com tolerância
     fig_1_3_completeness.png        cálculo da completeness e da correctness
     fig_1_4_objetos.png             emparelhamento de objetos e métricas geométricas
     fig_2_3_fluxograma.png          cadeia de processamento (40a a 46)
     fig_2_8_espelho.png             espelhamento das margens e padding da inferência
  B. GRÁFICOS a partir dos CSV de resultados (1_4bandas_NIR/2_Avaliacao do repositório)
     fig_2_10_sensibilidade.png      métricas dos eixos em função da tolerância
     fig_2_15_completeness_classes.png  completeness por tipo de via
  C. MAPAS com os dados (precisam do arcpy: ArcGIS Pro 3.6)
     fig_2_1_alinhamento.png         eixos antes e depois da transformação de datum
     fig_2_2_tipos_via.png           um recorte por tipo de via
     fig_2_4_ortos_treino_teste.png  grelha das ortofotos de treino e de teste
     fig_2_5_etiquetas.png           construção das etiquetas de treino
     fig_2_6_chips.png               chips de treino do MTRE (512) e da U-Net (256)
     fig_2_7_perdas.png              perda de treino e de validação por época

A numeração segue o documento "Rede_viaria_metricas_tese.docx".

Executar no Python Command Prompt do ArcGIS Pro (arcgispro-py3):
    python 47_ilustracoes_RViaria.py            (todas as figuras)
    python 47_ilustracoes_RViaria.py 2.4 2.6    (só as figuras 2.4 e 2.6; também aceita 2_4)
Sem arcpy, os grupos A e B correm na mesma e o grupo C é saltado.
"""
import os
import sys
import re
import csv
import glob
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, PathPatch, FancyBboxPatch, Patch
from matplotlib.path import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

try:
    import arcpy
except ImportError:
    arcpy = None

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
PASTA_FIGURAS = r"D:\DL\Avaliacao\126_RViaria_figuras\v2"
# Grupo B: CSV da avaliação (as corridas oficiais). Procurados por esta ordem; a pasta
# PASTA_AVAL do 44 e do 46 é onde os CSV são gravados originalmente.
PASTAS_RESULTADOS = [r"D:\DL\Avaliacao\126_RViaria",
                     os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "1_4bandas_NIR", "2_Avaliacao")]
CORRIDA = "20261103_101943"
CORRIDA_UNIAO = "20261103_150702"
# Grupo C: dados
ORTO = r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif"
SHP = r"D:\Users\Cap_Almeida\Projeto\126\126_RedeViaria\SHP"
EIXOS_ORIGINAIS = r"D:\Users\Cap_Almeida\Projeto\M888_SHP\126_2018_4\l_vias.shp"   # Datum Lisboa
EIXOS = os.path.join(SHP, "l_vias_IGeoE.shp")                                    # projetados (40a)
FOLHAS_ORTOS = os.path.join(SHP, "folhas_ortos.shp")                             # 40a
AREA_TREINO = os.path.join(SHP, "area_treino.shp")                               # 40b
ETIQUETAS = os.path.join(SHP, "etiquetas_vias.shp")                              # 41
ETIQUETAS_BIN = os.path.join(SHP, "etiquetas_rede_viaria_binario.shp")           # 41b
TRAINING = r"D:\Users\Cap_Almeida\Projeto\126\126_RedeViaria\Training"
# O chip do MTRE (512 px) é reconstruído a partir da orto e de ETIQUETAS_BIN no local do chip da U-Net
CHIPS_UNET = os.path.join(TRAINING, "rede_viaria_chip256_unet_binario")
# Pastas dos modelos: o registo do treino está em <pasta>_registo\mensagens.txt
MODELOS_TREINO = {
    "MTRE (rede viária)": r"D:\DL\Modelos\126_RViaria\mtre_rede_viaria_resnet50_b8_lrauto_treino_20261016_1137",
    "U-Net (rede viária)": r"D:\DL\Modelos\126_RViaria_Resnet50\unet_resnet50_rede_binario_b8_binario_lrlim_treino_20261102_1429",
}
CAMPO_SOURCE = "source"
TESTE = ["126-I-2", "126-III-4", "126-IV-1"]

# Centros dos recortes (coordenadas no sistema das ortos). None = escolha automática.
CENTRO_ALINHAMENTO = None     # fig 2.1: (x, y) de uma estrada bem visível
CENTRO_ETIQUETAS = None       # fig 2.5: (x, y) com autoestrada e caminhos, na área de treino
LADO_ALINHAMENTO = 120.0      # metros
LADO_TIPOS = 60.0
LADO_ETIQUETAS = 200.0
# Transformação usada no "antes" da fig 2.1 (None = sem transformação de datum,
# como acontecia quando os eixos eram usados sem projeção)
TRANSFORMACAO_ANTES = None

FIGURAS = None   # None = todas; ou lista, por exemplo ["1_1", "2_10"] (os argumentos da linha de comandos têm prioridade)
DPI = 300

# Cores: as das figuras do 45 (referência amarela, previsão magenta, VP/FP/FN)
COR_REF, COR_PREV = "#f2c200", "#d23cc8"
COR_VP, COR_FP, COR_FN, COR_FUNDO = "#2ca02c", "#d62728", "#1f77b4", "#e6e6e6"
# Paleta categórica (validada para daltonismo): modelos e métricas
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
TIPOS = ["Auto_estrada", "Estrada_larga", "Estrada_estreita", "Arruamento", "Acesso_auto",
         "Caminho_carreteiro", "Caminho_a_pe_posto", "Caminho_de_ferro_via_larga_unica"]
NOME_TIPO = {"Auto_estrada": "Autoestrada", "Estrada_larga": "Estrada larga",
             "Estrada_estreita": "Estrada estreita", "Arruamento": "Arruamento",
             "Acesso_auto": "Acesso auto", "Caminho_carreteiro": "Caminho carreteiro",
             "Caminho_a_pe_posto": "Caminho de pé posto",
             "Caminho_de_ferro_via_larga_unica": "Caminho de ferro"}
COR_TIPO = {"Auto_estrada": "#7a0177", "Estrada_larga": "#c51b8a", "Estrada_estreita": "#f768a1",
            "Arruamento": "#fbb4b9", "Acesso_auto": "#e6550d", "Caminho_carreteiro": "#fdae6b",
            "Caminho_a_pe_posto": "#ffe08a", "Caminho_de_ferro_via_larga_unica": "#000000"}
# ---------------------------------------------------------------------------

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def guardar(fig, nome):
    os.makedirs(PASTA_FIGURAS, exist_ok=True)
    caminho = os.path.join(PASTA_FIGURAS, nome)
    fig.savefig(caminho, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {caminho}")


def limpar_eixos(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def legenda_erros(ax, loc="lower center", ncol=3, extra=()):
    h = [Patch(color=COR_VP, label="Correto (VP)"), Patch(color=COR_FP, label="Falso positivo (FP)"),
         Patch(color=COR_FN, label="Omitido (FN)")] + list(extra)
    ax.legend(handles=h, loc=loc, ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.12))


def dist_mascara(mask):
    """Distância (em píxeis) de cada píxel ao píxel True mais próximo (força bruta, grelhas pequenas)."""
    yy, xx = np.nonzero(mask)
    gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    if not len(yy):
        return np.full(mask.shape, np.inf)
    d = np.sqrt((gy[..., None] - yy) ** 2 + (gx[..., None] - xx) ** 2)
    return d.min(axis=-1)


# ===========================================================================
# A. ESQUEMAS
# ===========================================================================
def faixa(shape, y0, largura, inclin=0.0, falha=None):
    """Máscara com uma faixa (via) de largura em píxeis, opcionalmente inclinada e com uma falha."""
    gy, gx = np.mgrid[0:shape[0], 0:shape[1]]
    centro = y0 + inclin * gx
    m = np.abs(gy - centro) <= (largura - 1) / 2
    if falha:
        m[:, falha[0]:falha[1]] = False
    return m


def mapa_erros(pred, ref):
    img = np.zeros(pred.shape + (3,))
    img[:] = matplotlib.colors.to_rgb(COR_FUNDO)
    for m, c in ((pred & ref, COR_VP), (pred & ~ref, COR_FP), (~pred & ref, COR_FN)):
        img[m] = matplotlib.colors.to_rgb(c)
    return img


def fig_1_1():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw={"width_ratios": [1.1, 1]})
    # matriz
    cel = [("VP", COR_VP, 1, 1), ("FP", COR_FP, 2, 1), ("FN", COR_FN, 1, 0), ("VN", COR_FUNDO, 2, 0)]
    for txt, cor, cx, cy in cel:
        a1.add_patch(Rectangle((cx, cy), 1, 1, facecolor=cor, edgecolor="white", lw=3))
        a1.text(cx + 0.5, cy + 0.5, txt, ha="center", va="center", fontsize=16, fontweight="bold",
                color="white" if txt != "VN" else "#333333")
    a1.text(1.5, 2.15, "Referência:\nclasse", ha="center", va="bottom")
    a1.text(2.5, 2.15, "Referência:\nfundo", ha="center", va="bottom")
    a1.text(0.95, 1.5, "Previsão:\nclasse", ha="right", va="center")
    a1.text(0.95, 0.5, "Previsão:\nfundo", ha="right", va="center")
    a1.set_xlim(-0.2, 3.1); a1.set_ylim(-0.2, 2.8); a1.set_aspect("equal"); limpar_eixos(a1)
    a1.set_title("(a) Matriz de confusão")
    # mapa de erros sintético: referência estreita, previsão deslocada e mais larga com uma falha
    sh = (40, 60)
    ref = faixa(sh, 18, 3, 0.15) | faixa(sh, 6, 3, -0.05, (0, 30))
    pred = faixa(sh, 19, 5, 0.15, (38, 46)) | faixa(sh, 30, 3, 0.0, (0, 40))
    a2.imshow(mapa_erros(pred, ref), interpolation="nearest")
    limpar_eixos(a2); a2.set_title("(b) Mapa de erros por píxel")
    legenda_erros(a2, extra=[Patch(color=COR_FUNDO, label="Fundo (VN)")], ncol=2)
    guardar(fig, "fig_1_1_matriz_confusao.png")


def fig_1_2():
    sh = (30, 45)
    ref = faixa(sh, 13, 3, 0.05)
    pred = faixa(sh, 16, 5, 0.05, (26, 31))
    tau = 3  # píxeis
    d_ref, d_pred = dist_mascara(ref), dist_mascara(pred)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    axs[0].imshow(mapa_erros(pred, ref), interpolation="nearest")
    axs[0].set_title("(a) Sem tolerância (τ = 0)")
    # com tolerância: previsão correta se d_ref <= tau; referência detetada se d_pred <= tau
    img = np.zeros(sh + (3,)); img[:] = matplotlib.colors.to_rgb(COR_FUNDO)
    anel = ((d_ref <= tau) & ~ref) | ((d_pred <= tau) & ~pred)
    img[anel & ~pred & ~ref] = matplotlib.colors.to_rgb("#cfe8cf")
    img[pred & (d_ref <= tau)] = matplotlib.colors.to_rgb(COR_VP)
    img[pred & (d_ref > tau)] = matplotlib.colors.to_rgb(COR_FP)
    img[ref & ~pred & (d_pred <= tau)] = matplotlib.colors.to_rgb(COR_VP)
    img[ref & ~pred & (d_pred > tau)] = matplotlib.colors.to_rgb(COR_FN)
    axs[1].imshow(img, interpolation="nearest")
    axs[1].set_title(f"(b) Com tolerância (τ = {tau} píxeis)")
    for ax in axs:
        limpar_eixos(ax)
        ax.contour(ref, levels=[0.5], colors=COR_REF, linewidths=1.5)
    fig.legend(handles=[Patch(color=COR_VP, label="Correto / detetado"), Patch(color=COR_FP, label="Falso positivo"),
                        Patch(color=COR_FN, label="Omitido"), Patch(color="#cfe8cf", label="Zona de tolerância"),
                        Line2D([], [], color=COR_REF, lw=1.5, label="Limite da referência")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    guardar(fig, "fig_1_2_tolerancia.png")


def _dist_polilinha(px, py, linha):
    """Distância de pontos (px, py) a uma polilinha (lista de (x, y))."""
    linha = np.asarray(linha, float)
    d = np.full(np.shape(px), np.inf)
    for (x1, y1), (x2, y2) in zip(linha[:-1], linha[1:]):
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.minimum(d, np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))
    return d


def _densificar(linha, passo=0.2):
    pts = []
    for (x1, y1), (x2, y2) in zip(linha[:-1], linha[1:]):
        n = max(int(np.hypot(x2 - x1, y2 - y1) / passo), 1)
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    pts.append(tuple(linha[-1]))
    return np.array(pts)


def _troços_dentro(pts, dentro, ax, cor_in, cor_out, lw=3):
    """Desenha a linha em troços contínuos, verdes dentro do buffer e da outra cor fora."""
    ini = 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or dentro[i] != dentro[ini]:
            fim = min(i + 1, len(pts))
            ax.plot(pts[ini:fim, 0], pts[ini:fim, 1], color=cor_in if dentro[ini] else cor_out,
                    lw=lw, solid_capstyle="butt")
            ini = i


def fig_1_3():
    tau = 3.0
    ref = [(0, 10), (20, 11), (40, 10), (60, 12), (80, 11), (100, 10)]
    ext = [(0, 11.5), (18, 12), (35, 11), (45, 17), (55, 18), (65, 13.5), (80, 12), (92, 11)]
    extra = [(30, 11.2), (40, 2), (52, 0)]       # troço extraído a mais
    gx, gy = np.meshgrid(np.linspace(-5, 105, 551), np.linspace(-6, 26, 161))
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.6))
    casos = [("(a) Completeness: referência dentro do buffer τ da extração",
              [ext, extra], [ref], COR_PREV, COR_VP, COR_FN),
             ("(b) Correctness: extração dentro do buffer τ da referência",
              [ref], [ext, extra], COR_REF, COR_VP, COR_FP)]
    for ax, (tit, base, medida, cor_buf, c_in, c_out) in zip(axs, casos):
        dmin = np.minimum.reduce([_dist_polilinha(gx, gy, l) for l in base])
        ax.contourf(gx, gy, dmin <= tau, levels=[0.5, 1.5], colors=[cor_buf], alpha=0.18)
        for l in base:
            ax.plot(*np.array(l).T, color=cor_buf, lw=1.2, ls="--")
        for l in medida:
            pts = _densificar(l)
            dentro = np.minimum.reduce([_dist_polilinha(pts[:, 0], pts[:, 1], b) for b in base]) <= tau
            _troços_dentro(pts, dentro, ax, c_in, c_out)
        ax.set_title(tit, loc="left"); ax.set_aspect("equal"); limpar_eixos(ax)
        ax.set_xlim(-5, 105); ax.set_ylim(-6, 24)
    axs[0].legend(handles=[Line2D([], [], color=COR_VP, lw=3, label="Referência encontrada"),
                           Line2D([], [], color=COR_FN, lw=3, label="Referência omitida"),
                           Line2D([], [], color=COR_PREV, ls="--", label="Eixo extraído e buffer τ")],
                  loc="upper right", frameon=False, fontsize=8)
    axs[1].legend(handles=[Line2D([], [], color=COR_VP, lw=3, label="Extração correta"),
                           Line2D([], [], color=COR_FP, lw=3, label="Extração sem correspondência"),
                           Line2D([], [], color=COR_REF, ls="--", label="Eixo de referência e buffer τ")],
                  loc="upper right", frameon=False, fontsize=8)
    guardar(fig, "fig_1_3_completeness.png")


def fig_1_4():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    # (a) par emparelhado
    ax = axs[0]
    R = np.array([(2, 2), (8, 2), (8, 7), (2, 7)]); Pp = np.array([(3, 1.2), (9, 1.2), (9, 6.4), (3, 6.4)])
    ax.add_patch(Polygon(R, fc="none", ec=COR_REF, lw=2))
    ax.add_patch(Polygon(Pp, fc="none", ec=COR_PREV, lw=2))
    ax.add_patch(Rectangle((3, 2), 5, 4.4, fc=COR_VP, alpha=0.35, ec="none"))
    inter = 5 * 4.4; uniao = 30 + 31.2 - inter
    cr, cp = R.mean(0), Pp.mean(0)
    ax.plot(*cr, "o", color=COR_REF, mec="black", ms=6); ax.plot(*cp, "o", color=COR_PREV, mec="black", ms=6)
    ax.annotate("", xy=cp, xytext=cr, arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text((cr[0] + cp[0]) / 2 + 0.3, (cr[1] + cp[1]) / 2 + 0.4, "D", fontsize=10, fontweight="bold")
    ax.text(5.5, -0.6, f"IoU = {inter:.0f} / {uniao:.0f} = {inter / uniao:.2f} ≥ 0,5  →  VP".replace(".", ","),
            ha="center", fontsize=8.5)
    ax.set_title("(a) Par emparelhado")
    # (b) fusão
    ax = axs[1]
    for x0 in (1.5, 6):
        ax.add_patch(Rectangle((x0, 2.5), 3.5, 3.5, fc="none", ec=COR_REF, lw=2))
    ax.add_patch(Rectangle((1.2, 2.2), 8.6, 4.2, fc=COR_PREV, alpha=0.25, ec=COR_PREV, lw=2))
    ax.text(5.5, -0.6, "1 polígono previsto cobre 2 edifícios  →  fusão", ha="center", fontsize=8.5)
    ax.set_title("(b) Fusão")
    # (c) omitido
    ax = axs[2]
    ax.add_patch(Rectangle((2, 2), 6, 5, fc="none", ec=COR_REF, lw=2))
    ax.add_patch(Rectangle((2.3, 2.2), 5.6, 4.7, fc=COR_PREV, alpha=0.25, ec=COR_PREV, lw=2))
    ax.add_patch(Rectangle((8.8, 6.5), 1.4, 1.2, fc=COR_FN, alpha=0.5, ec=COR_REF, lw=2))
    ax.annotate("edifício\npequeno\nnão\ndetetado", xy=(9.5, 6.5), xytext=(9.6, 3.0), fontsize=7.5,
                ha="center", arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(5.5, -0.6, "sem previsão com IoU ≥ 0,5  →  FN", ha="center", fontsize=8.5)
    ax.set_title("(c) Omissão")
    for ax in axs:
        ax.set_xlim(0, 11); ax.set_ylim(-1.2, 8.5); ax.set_aspect("equal"); limpar_eixos(ax)
    fig.legend(handles=[Line2D([], [], color=COR_REF, lw=2, label="Referência (R)"),
                        Line2D([], [], color=COR_PREV, lw=2, label="Previsão (P)"),
                        Patch(color=COR_VP, alpha=0.35, label="Interseção P ∩ R")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    guardar(fig, "fig_1_4_objetos.png")


def fig_2_3():
    fig, ax = plt.subplots(figsize=(8, 10))
    limpar_eixos(ax); ax.set_xlim(-0.8, 10); ax.set_ylim(1.3, 12.9)

    def caixa(x, y, w, h, titulo, sub, cor="#dce8f7"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc=cor, ec="#4a6fa5", lw=1.2))
        ax.text(x, y + 0.14, titulo, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x, y - 0.24, sub, ha="center", va="center", fontsize=7.5, color="#333333")

    def seta(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#4a6fa5"))

    caixa(5, 12.3, 6.4, 0.9, "40a  Projeção dos eixos e sondagem", "l_vias.shp (Datum Lisboa) → l_vias_IGeoE.shp; escolha das ortos de teste", "#eeeeee")
    caixa(5, 11.0, 6.4, 0.9, "40b  Áreas de treino e de teste", "area_treino.shp (13 ortos) · area_teste.shp (3 ortos)", "#eeeeee")
    caixa(5, 9.7, 6.4, 0.9, "41  Etiquetas de 3 classes", "buffer dos eixos com a largura de cada tipo de via → etiquetas_vias.shp", "#eeeeee")
    caixa(5, 8.4, 6.4, 0.9, "41b  Etiquetas binárias", "rede viária (1 + 2) · ferrovia (3)", "#eeeeee")
    caixa(2.6, 6.8, 4.2, 1.1, "MTRE/42 + MTRE/43", "chips 512 × 512 · MTRE (LinkNet, ResNet-50)\nrede viária e ferrovia")
    caixa(7.4, 6.8, 4.2, 1.1, "UNet/42 + UNet/43", "chips 256 × 256 · U-Net (ResNet-50)\nrede viária")
    caixa(5, 5.1, 6.4, 1.1, "44  Inferência e avaliação", "ortos espelhadas · vetorização bruto / pós-processado / centerline\nmétricas por píxel, com tolerância e sobre os eixos", "#fff1d6")
    caixa(2.6, 3.4, 4.2, 0.9, "45  Figuras", "comparação visual dos modelos", "#fff1d6")
    caixa(7.4, 3.4, 4.2, 0.9, "46  União MTRE + U-Net", "avaliada como no 44", "#fff1d6")
    caixa(5, 1.9, 6.4, 0.9, "Resultados", "CSV de métricas e figuras PNG", "#e3f2e1")
    for y1, y2 in ((11.85, 11.45), (10.55, 10.15), (9.25, 8.85)):
        seta(5, y1, 5, y2)
    seta(4.2, 7.95, 2.6, 7.35); seta(5.8, 7.95, 7.4, 7.35)
    seta(2.6, 6.25, 4.2, 5.65); seta(7.4, 6.25, 5.8, 5.65)
    seta(4.2, 4.55, 2.6, 3.85); seta(5.8, 4.55, 7.4, 3.85)
    seta(2.6, 2.95, 4.2, 2.35); seta(7.4, 2.95, 5.8, 2.35)
    ax.text(-0.5, 9.8, "preparação dos dados", fontsize=8, color="#666666", rotation=90, va="center")
    ax.text(-0.5, 4.2, "avaliação", fontsize=8, color="#666666", rotation=90, va="center")
    guardar(fig, "fig_2_3_fluxograma.png")


def fig_2_8():
    # imagem sintética com uma via; margem espelhada; grelha de blocos com padding
    n, m = 160, 24                       # tamanho da orto e da margem (píxeis)
    gy, gx = np.mgrid[0:n, 0:n]
    rng = np.random.default_rng(1)
    base = 0.55 + 0.08 * np.sin(gx / 9) * np.cos(gy / 13) + 0.05 * rng.standard_normal((n, n))
    via = np.abs(gy - (0.6 * gx + 30)) < 3
    img = np.dstack([base * 0.85, base, base * 0.7]); img[via] = (0.85, 0.83, 0.8)
    img = np.clip(img, 0, 1)
    esp = np.pad(img, ((m, m), (m, m), (0, 0)), mode="reflect")
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.imshow(esp, extent=(-m, n + m, n + m, -m))
    ax.add_patch(Rectangle((-m, -m), n + 2 * m, m, fc="white", alpha=0.5, ec="none", hatch="//"))
    ax.add_patch(Rectangle((-m, n), n + 2 * m, m, fc="white", alpha=0.5, ec="none", hatch="//"))
    ax.add_patch(Rectangle((-m, 0), m, n, fc="white", alpha=0.5, ec="none", hatch="//"))
    ax.add_patch(Rectangle((n, 0), m, n, fc="white", alpha=0.5, ec="none", hatch="//"))
    ax.add_patch(Rectangle((0, 0), n, n, fc="none", ec="black", lw=2))
    t, p = 64, 16                        # bloco e padding
    for x0 in range(-m, n + m, t - 2 * p):
        for y0 in range(-m, n + m, t - 2 * p):
            ax.add_patch(Rectangle((x0, y0), t, t, fc="none", ec="#1f77b4", lw=0.4, alpha=0.6))
    ax.add_patch(Rectangle((40, 40), t, t, fc="none", ec="#d62728", lw=1.8))
    ax.add_patch(Rectangle((40 + p, 40 + p), t - 2 * p, t - 2 * p, fc="#d62728", alpha=0.15, ec="#d62728", lw=1, ls="--"))
    ax.annotate("bloco de inferência\n(tamanho do chip)", xy=(40 + t, 45), xytext=(n + 6, 30), fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85), 
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("parte usada no resultado\n(bloco menos o padding)", xy=(40 + t / 2, 40 + t / 2),
                xytext=(n + 6, 95), fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85),  arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(n / 2, -m / 2, "margem espelhada (32 m)", ha="center", va="center", fontsize=8.5, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.text(n / 2, n / 2 + 45, "extensão original da ortofotografia\n(recorte final)", ha="center", fontsize=8.5,
            bbox=dict(fc="white", ec="none", alpha=0.8))
    ax.set_xlim(-m - 2, n + m + 2); ax.set_ylim(n + m + 2, -m - 2); limpar_eixos(ax)
    guardar(fig, "fig_2_8_espelho.png")


# ===========================================================================
# B. GRÁFICOS
# ===========================================================================
def ler_csv(nome):
    caminho = None
    for pasta in PASTAS_RESULTADOS:
        cand = glob.glob(os.path.join(pasta, nome)) + glob.glob(os.path.join(pasta, "**", nome), recursive=True)
        if cand:
            caminho = cand[0]
            break
    if caminho is None:
        raise FileNotFoundError(f"{nome} não encontrado em {PASTAS_RESULTADOS} (ajustar PASTAS_RESULTADOS)")
    print(f"  dados: {caminho}")
    with open(caminho, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def fig_2_10():
    linhas = ler_csv(f"metricas_eixos_{CORRIDA}.csv")
    tol = [2.0, 3.0, 5.0]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    metricas = [("completeness", "Completeness"), ("correctness", "Correctness"), ("quality", "Quality")]
    for (modelo, nome, estilo, marca) in (("mtre_rede_viaria", "MTRE", "-", "o"), ("unet_rede_viaria", "U-Net", "--", "s")):
        for cor, (campo, rot) in zip(CAT, metricas):
            v = [float(next(r[campo] for r in linhas if r["modelo"] == modelo and r["versao"] == "bruto"
                            and r["folha"] == "TOTAL" and float(r["tolerancia_m"]) == t)) for t in tol]
            ax.plot(tol, v, estilo, color=cor, lw=2, marker=marca, ms=6, label=f"{rot} – {nome}")
    ax.set_xticks(tol); ax.xaxis.set_major_formatter(VIRGULA); ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel("Tolerância τ (m)"); ax.set_ylabel("Valor da métrica"); ax.set_ylim(0, 1.02)
    ax.set_xlim(1.7, 5.7); ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    guardar(fig, "fig_2_10_sensibilidade.png")


def fig_2_15():
    cc = ler_csv(f"completeness_classes_{CORRIDA}.csv")
    ccu = ler_csv(f"uniao_completeness_classes_{CORRIDA_UNIAO}.csv")
    tipos = TIPOS[:-1]

    def valor(tab, modelo, tipo, campo="completeness"):
        r = next((r for r in tab if r["modelo"] == modelo and r["versao"] == "bruto" and r["folha"] == "TOTAL"
                  and float(r["tolerancia_m"]) == 3.0 and r["classe"] == tipo), None)
        return float(r[campo]) if r and r[campo] else 0.0

    series = [("MTRE", cc, "mtre_rede_viaria"), ("U-Net", cc, "unet_rede_viaria"), ("União MTRE + U-Net", ccu, "uniao_mtre_unet")]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(tipos)); w = 0.26
    for i, (cor, (rot, tab, mod)) in enumerate(zip(CAT, series)):
        v = [valor(tab, mod, t) for t in tipos]
        ax.bar(x + (i - 1) * (w + 0.015), v, w, color=cor, label=rot, edgecolor="white", lw=0.8)
    for xi, t in zip(x, tipos):
        ax.text(xi, 1.03, f"{valor(cc, 'mtre_rede_viaria', t, 'ref_km'):.1f} km".replace(".", ","),
                ha="center", fontsize=7.5, color="#555555")
    rotulos = {"Estrada_larga": "Estrada\nlarga", "Estrada_estreita": "Estrada\nestreita",
               "Caminho_carreteiro": "Caminho\ncarreteiro", "Caminho_a_pe_posto": "Caminho de\npé posto"}
    ax.set_xticks(x); ax.set_xticklabels([rotulos.get(t, NOME_TIPO[t]) for t in tipos], fontsize=8)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Completeness (τ = 3 m)"); ax.yaxis.set_major_formatter(VIRGULA)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.text(-0.6, 1.03, "Referência:", ha="right", fontsize=7.5, color="#555555")
    guardar(fig, "fig_2_15_completeness_classes.png")


# ===========================================================================
# C. MAPAS (arcpy)
# ===========================================================================
def janela(cx, cy, lado):
    return (cx - lado / 2, cy - lado / 2, cx + lado / 2, cy + lado / 2)


def ler_orto(jan):
    """Recorte RGB da orto (estiramento 2-98 % por banda) e extensão para o imshow."""
    xmin, ymin, xmax, ymax = jan
    cel = arcpy.Raster(ORTO).meanCellWidth
    nc, nl = int(round((xmax - xmin) / cel)), int(round((ymax - ymin) / cel))
    a = arcpy.RasterToNumPyArray(ORTO, arcpy.Point(xmin, ymin), nc, nl, nodata_to_value=0).astype(float)
    if a.ndim == 2:
        a = np.stack([a] * 3)
    rgb = np.moveaxis(a[:3], 0, -1)
    for b in range(3):
        lo, hi = np.percentile(rgb[..., b], (2, 98))
        rgb[..., b] = np.clip((rgb[..., b] - lo) / max(hi - lo, 1e-6), 0, 1)
    return rgb, (xmin, xmin + nc * cel, ymin, ymin + nl * cel)


def caixa_arcpy(jan, sr):
    xmin, ymin, xmax, ymax = jan
    return arcpy.Extent(xmin, ymin, xmax, ymax, spatial_reference=sr)


def partes(geom):
    """Lista de arrays (n, 2) de cada parte/anel; os anéis interiores vêm separados por None."""
    out = []
    for parte in geom:
        pts = []
        for p in parte:
            if p is None:
                if pts:
                    out.append(np.array(pts)); pts = []
            else:
                pts.append((p.X, p.Y))
        if pts:
            out.append(np.array(pts))
    return out


def ler_geometrias(fc, jan, campos=(), sr=None):
    """(geometria recortada pela janela, valores) das entidades que intersetam a janela."""
    sr = sr or arcpy.Describe(fc).spatialReference
    ext = caixa_arcpy(jan, sr)
    out = []
    with arcpy.da.SearchCursor(fc, ["SHAPE@"] + list(campos), spatial_reference=sr) as cur:
        for row in cur:
            g = row[0]
            if g is None or g.extent.disjoint(ext):
                continue
            try:
                g = g.clip(ext)
            except Exception:
                pass
            if g and g.pointCount:
                out.append((g, row[1:]))
    return out


def desenhar_linhas(ax, geoms, cor, lw=1.6, **kw):
    for g, _ in geoms:
        for p in partes(g):
            ax.plot(p[:, 0], p[:, 1], color=cor, lw=lw, solid_capstyle="round", **kw)


def desenhar_poligonos(ax, geoms, cor, alpha=0.6, ec="none"):
    for g, _ in geoms:
        verts, codes = [], []
        for anel in partes(g):
            verts += list(anel) + [anel[0]]
            codes += [Path.MOVETO] + [Path.LINETO] * (len(anel) - 1) + [Path.CLOSEPOLY]
        if verts:
            ax.add_patch(PathPatch(Path(verts, codes), fc=cor, ec=ec, alpha=alpha, lw=0.8))


def tipo_de(valor):
    v = os.path.splitext(os.path.basename(str(valor or "")))[0].lower().replace(" ", "_").replace("-", "_")
    for t in sorted(TIPOS, key=len, reverse=True):
        if t.lower() in v:
            return t
    return None


def extensao_orto():
    e = arcpy.Describe(ORTO).extent
    return e


def centro_de(tipo, dentro=None, maior=True):
    """Ponto médio do troço mais longo de um tipo de via (opcionalmente dentro de um polígono)."""
    e = extensao_orto()
    melhor = None
    with arcpy.da.SearchCursor(EIXOS, ["SHAPE@", CAMPO_SOURCE]) as cur:
        for g, v in cur:
            if g is None or tipo_de(v) != tipo:
                continue
            p = g.positionAlongLine(0.5, True).firstPoint
            if not (e.XMin + 100 < p.X < e.XMax - 100 and e.YMin + 100 < p.Y < e.YMax - 100):
                continue
            if dentro is not None and not dentro.contains(arcpy.PointGeometry(p, g.spatialReference)):
                continue
            if melhor is None or g.length > melhor[0]:
                melhor = (g.length, p.X, p.Y)
    return (melhor[1], melhor[2]) if melhor else None


def eixos_mapa(ax, jan):
    ax.set_xlim(jan[0], jan[2]); ax.set_ylim(jan[1], jan[3]); ax.set_aspect("equal"); limpar_eixos(ax)


def barra_escala(ax, jan, comp):
    x0, y0 = jan[0] + 0.05 * (jan[2] - jan[0]), jan[1] + 0.05 * (jan[3] - jan[1])
    ax.add_patch(Rectangle((x0, y0), comp, (jan[3] - jan[1]) * 0.012, fc="white", ec="black", lw=0.6))
    ax.text(x0 + comp / 2, y0 + (jan[3] - jan[1]) * 0.03, f"{comp:g} m", ha="center", fontsize=7,
            color="white", fontweight="bold")


def fig_2_1():
    sr = arcpy.Describe(ORTO).spatialReference
    centro = CENTRO_ALINHAMENTO or centro_de("Estrada_larga") or centro_de("Estrada_estreita")
    jan = janela(*centro, LADO_ALINHAMENTO)
    rgb, ext = ler_orto(jan)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
    # antes: eixos originais lidos no sistema da orto sem transformação de datum
    arcpy.env.geographicTransformations = TRANSFORMACAO_ANTES or ""
    antes = ler_geometrias(EIXOS_ORIGINAIS, jan, sr=sr)
    arcpy.env.geographicTransformations = ""
    depois = ler_geometrias(EIXOS, jan, sr=sr)
    for ax, geoms, tit in ((axs[0], antes, "(a) Eixos originais (Datum Lisboa, sem transformação)"),
                           (axs[1], depois, "(b) Eixos projetados (Lisbon_Lisbon_To_WGS_1984_2)")):
        ax.imshow(rgb, extent=ext)
        desenhar_linhas(ax, geoms, COR_REF, lw=1.8)
        eixos_mapa(ax, jan); barra_escala(ax, jan, 20); ax.set_title(tit, fontsize=8.5)
    guardar(fig, "fig_2_1_alinhamento.png")


def fig_2_2():
    sr = arcpy.Describe(ORTO).spatialReference
    fig, axs = plt.subplots(2, 4, figsize=(10, 5.4))
    for ax, t in zip(axs.flat, TIPOS):
        c = centro_de(t)
        if c is None:
            ax.text(0.5, 0.5, "sem exemplos", ha="center", transform=ax.transAxes); limpar_eixos(ax)
        else:
            jan = janela(*c, LADO_TIPOS)
            rgb, ext = ler_orto(jan)
            ax.imshow(rgb, extent=ext)
            desenhar_linhas(ax, [x for x in ler_geometrias(EIXOS, jan, [CAMPO_SOURCE], sr) if tipo_de(x[1][0]) == t],
                            COR_REF, lw=1.4)
            eixos_mapa(ax, jan); barra_escala(ax, jan, 10)
        ax.set_title(NOME_TIPO[t], fontsize=8.5)
    guardar(fig, "fig_2_2_tipos_via.png")


def seta_norte(ax, x=0.95, y=0.865, tam=0.045):
    """Seta do norte DENTRO do mapa (canto superior direito), com o N por cima da seta.
    x, y: centro da seta em fração do eixo; tam: meio comprimento da seta."""
    ax.annotate("", xy=(x, y + tam), xytext=(x, y - tam), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.8", color="black", lw=1.4),
                zorder=6)
    ax.text(x, y + tam + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=11, fontweight="bold", zorder=6, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))


def regua_escala(ax, comp_m=2000, n_seg=2, y_rel=-0.098, margem_rel=0.0):
    """Régua de escala gráfica FORA do mapa, por baixo do canto inferior direito
    (x em coordenadas do mapa, y em fração da altura do eixo)."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    x0, x1 = ax.get_xlim()
    xd = x1 - (x1 - x0) * margem_rel - comp_m      # alinhada à direita com o mapa
    alt = 0.008
    seg = comp_m / n_seg
    for k in range(n_seg):
        ax.add_patch(Rectangle((xd + k * seg, y_rel), seg, alt, transform=tr, clip_on=False,
                               fc="black" if k % 2 == 0 else "white", ec="black", lw=0.6))
    for k in range(n_seg + 1):
        ax.text(xd + k * seg, y_rel + alt + 0.004, f"{k * seg / 1000:g}", transform=tr,
                ha="center", va="bottom", fontsize=6)
    ax.text(xd + comp_m + seg * 0.12, y_rel + alt / 2, "km", transform=tr, ha="left", va="center", fontsize=6)


def valores_unicos(vals, tol=50.0):
    """Valores ordenados sem repetições (junta os que diferem menos de tol, ex.: sobreposição entre ortos)."""
    out = []
    for v in sorted(vals):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def fig_2_4():
    """Grelha das ortofotos (treino / teste) com a rede viária ao fundo.
    As coordenadas (m) só aparecem nos limites das ortofotos, sem linhas de grelha extra."""
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ortos, xs, ys = [], [], []
    with arcpy.da.SearchCursor(FOLHAS_ORTOS, ["FOLHA", "SHAPE@"]) as cur:
        for nome, g in cur:
            teste = nome in TESTE
            for anel in partes(g):
                ax.add_patch(Polygon(anel, closed=True, fc="#F2A93B" if teste else "#DCE8F5", ec="none",
                                     alpha=0.55 if teste else 0.6, zorder=1))
            ortos.append((nome, teste, g))
            xs += [g.extent.XMin, g.extent.XMax]; ys += [g.extent.YMin, g.extent.YMax]
    # rede viária ao fundo (LineCollection para ser rápido); autoestrada e ferrovia destacadas
    estilo = {"Auto_estrada": ("#7a0177", 1.6, "-", 2.6), "Caminho_de_ferro_via_larga_unica": ("black", 1.4, (0, (4, 2)), 2.7)}
    vias, especiais = [], []
    with arcpy.da.SearchCursor(EIXOS, ["SHAPE@", CAMPO_SOURCE]) as cur:
        for g, v in cur:
            if g is None:
                continue
            t = tipo_de(v)
            for p in partes(g):
                (especiais.append((t, p)) if t in estilo else vias.append(p))
    ax.add_collection(LineCollection(vias, colors="#6b6b6b", linewidths=0.3, zorder=2))
    for t, p in especiais:
        cor, lw, ls, z = estilo[t]
        ax.plot(p[:, 0], p[:, 1], color=cor, lw=lw, ls=ls, zorder=z)
    print(f"   {len(vias) + len(especiais)} troços de eixos desenhados")
    # contornos e nomes das ortofotos por cima
    for nome, teste, g in ortos:
        for anel in partes(g):
            ax.add_patch(Polygon(anel, closed=True, fc="none", ec="#B25E00" if teste else "#333333",
                                 lw=2.2 if teste else 0.9, zorder=3))
        c = g.centroid
        txt = ax.text(c.X, c.Y, nome, ha="center", va="center", fontsize=8, zorder=4,
                      fontweight="bold" if teste else "normal")
        txt.set_bbox(dict(fc="white", ec="none", alpha=0.7, pad=1.2))
    # coordenadas (m) apenas nos limites das ortofotos; sem linhas de grelha
    ax.set_xlim(min(xs), max(xs)); ax.set_ylim(min(ys), max(ys)); ax.set_aspect("equal")
    ax.set_xticks(valores_unicos(xs)); ax.set_yticks(valores_unicos(ys))
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(labelsize=7, length=3)
    plt.setp(ax.get_yticklabels(), rotation=90, va="center")
    xl, yl = ax.get_xticklabels(), ax.get_yticklabels()     # nos cantos, rótulos virados para dentro
    xl[0].set_ha("left"); xl[-1].set_ha("right")
    yl[0].set_va("bottom"); yl[-1].set_va("top")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.8); s.set_color("black")
    seta_norte(ax)
    regua_escala(ax, 2000)
    ax.legend(handles=[Patch(fc="#DCE8F5", ec="#333333", label="Ortofoto de treino (13)"),
                       Patch(fc="#F2A93B", ec="#B25E00", lw=2, label="Ortofoto de teste (3)"),
                       Line2D([], [], color="#6b6b6b", lw=0.8, label="Rede viária"),
                       Line2D([], [], color="#7a0177", lw=1.6, label="Autoestrada"),
                       Line2D([], [], color="black", lw=1.4, ls=(0, (4, 2)), label="Caminho de ferro")],
              loc="upper left", bbox_to_anchor=(0.0, -0.05), ncol=3, frameon=False, fontsize=9)
    guardar(fig, "fig_2_4_ortos_treino_teste.png")


def fig_2_5():
    sr = arcpy.Describe(ORTO).spatialReference
    area = None
    with arcpy.da.SearchCursor(AREA_TREINO, ["SHAPE@"]) as cur:
        for (g,) in cur:
            area = g if area is None else area.union(g)
    centro = CENTRO_ETIQUETAS or centro_de("Auto_estrada", dentro=area) or centro_de("Estrada_larga", dentro=area)
    jan = janela(*centro, LADO_ETIQUETAS)
    rgb, ext = ler_orto(jan)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
    eixos = ler_geometrias(EIXOS, jan, [CAMPO_SOURCE], sr)
    axs[0].imshow(rgb, extent=ext)
    presentes = []
    for t in TIPOS:
        sel = [x for x in eixos if tipo_de(x[1][0]) == t]
        if sel:
            desenhar_linhas(axs[0], sel, COR_TIPO[t], lw=1.6); presentes.append(t)
    axs[0].legend(handles=[Line2D([], [], color=COR_TIPO[t], lw=2, label=NOME_TIPO[t]) for t in presentes],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7)
    axs[0].set_title("(a) Eixos por tipo de via")
    axs[1].imshow(rgb, extent=ext, alpha=0.6)
    cores_cls = {1: "#c51b8a", 2: "#fdae6b", 3: "#000000"}
    et = ler_geometrias(ETIQUETAS, jan, ["Classvalue"], sr)
    for c, cor in cores_cls.items():
        desenhar_poligonos(axs[1], [x for x in et if x[1][0] == c], cor, alpha=0.75)
    axs[1].legend(handles=[Patch(color=cores_cls[1], label="1 – via pavimentada"),
                           Patch(color=cores_cls[2], label="2 – via não pavimentada"),
                           Patch(color=cores_cls[3], label="3 – ferrovia")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=7)
    axs[1].set_title("(b) Etiquetas de 3 classes")
    axs[2].add_patch(Rectangle((jan[0], jan[1]), jan[2] - jan[0], jan[3] - jan[1], fc="black"))
    desenhar_poligonos(axs[2], ler_geometrias(ETIQUETAS_BIN, jan, (), sr), "white", alpha=1)
    axs[2].set_title("(c) Etiqueta binária da rede viária")
    for ax in axs:
        eixos_mapa(ax, jan)
    barra_escala(axs[0], jan, 50)
    guardar(fig, "fig_2_5_etiquetas.png")


def mascara_etiqueta(lab):
    """Píxeis de via (valor 1) de um chip de etiqueta; NoData e outros valores = fundo."""
    a = arcpy.RasterToNumPyArray(lab, nodata_to_value=0)
    return np.squeeze(a) == 1


def pares_chips(pasta):
    """Pares (imagem, etiqueta) lidos do map.txt da exportação; sem map.txt, pelas pastas
    images e labels (qualquer extensão de imagem)."""
    if not os.path.isdir(pasta):
        existentes = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(TRAINING, "*", "map.txt")))
        raise RuntimeError(f"a pasta {pasta} não existe. Exportações encontradas em {TRAINING}:\n    "
                           + "\n    ".join(existentes))
    pares = []
    mapa = os.path.join(pasta, "map.txt")
    if os.path.exists(mapa):
        with open(mapa, encoding="utf-8", errors="ignore") as fh:
            for linha in fh:
                partes_l = linha.split()
                if len(partes_l) >= 2:
                    img, lab = (os.path.join(pasta, x.replace("\\", os.sep).replace("/", os.sep)) for x in partes_l[:2])
                    if os.path.exists(img) and os.path.exists(lab):
                        pares.append((img, lab))
    if not pares:
        for lab in sorted(glob.glob(os.path.join(pasta, "labels", "*.*"))):
            base = os.path.splitext(os.path.basename(lab))[0]
            img = glob.glob(os.path.join(pasta, "images", base + ".*"))
            if img and lab.lower().endswith((".tif", ".tiff", ".png", ".jpg")):
                pares.append((img[0], lab))
    if not pares:
        conteudo = sorted(os.listdir(pasta))[:15]
        raise RuntimeError(f"sem pares imagem/etiqueta em {pasta}; conteúdo: {conteudo}")
    print(f"  {len(pares)} chips em {pasta}")
    return pares


def escolher_chip(pasta, alvo=0.05, max_ler=400):
    """Chip cuja fração de via na etiqueta é a mais próxima do alvo (numa amostra de chips).
    As vias são estreitas: num chip típico ocupam poucos % dos píxeis."""
    pares = pares_chips(pasta)
    labels = [lab for _, lab in pares]
    passo = max(len(pares) // max_ler, 1)
    melhor, fracs = None, []
    for img, lab in pares[::passo]:
        f = float(mascara_etiqueta(lab).mean())
        fracs.append(f)
        if f > 0 and (melhor is None or abs(f - alvo) < abs(melhor[0] - alvo)):
            melhor = (f, img, lab)
    if melhor is None:
        valores = np.unique(arcpy.RasterToNumPyArray(labels[0]))
        raise RuntimeError(f"nenhuma etiqueta com valor 1 em {pasta}; valores no 1.º chip: {valores[:10]}")
    print(f"  {os.path.basename(melhor[2])}: {melhor[0]:.1%} de via "
          f"(mediana da amostra {np.median(fracs):.1%})")
    return melhor[1], melhor[2]


def ler_chip(img):
    a = arcpy.RasterToNumPyArray(img).astype(float)
    rgb = np.moveaxis(a[:3], 0, -1) if a.ndim == 3 else np.dstack([a] * 3)
    for b in range(3):
        lo, hi = np.percentile(rgb[..., b], (2, 98))
        rgb[..., b] = np.clip((rgb[..., b] - lo) / max(hi - lo, 1e-6), 0, 1)
    return rgb


def fig_2_6():
    """Chip da U-Net (da exportação) e, no MESMO local, a área de um chip do MTRE (512 px = 256 m).
    O chip do MTRE é reconstruído a partir da orto e das etiquetas binárias (o mesmo conteúdo
    que a exportação teria), porque essa exportação já não existe."""
    sr = arcpy.Describe(ORTO).spatialReference
    img_u, lab_u = escolher_chip(CHIPS_UNET)
    e = arcpy.Describe(img_u).extent
    cx, cy = (e.XMin + e.XMax) / 2, (e.YMin + e.YMax) / 2
    jan_m = janela(cx, cy, 256.0)                       # 512 píxeis x 0,5 m
    rgb_m, ext_m = ler_orto(jan_m)
    fig, axs = plt.subplots(2, 2, figsize=(9, 9.4), gridspec_kw={"height_ratios": [1, 1]})
    # linha 1: MTRE (256 m), com o contorno da área do chip da U-Net
    axs[0, 0].imshow(rgb_m, extent=ext_m)
    axs[0, 1].add_patch(Rectangle((jan_m[0], jan_m[1]), 256, 256, fc="black"))
    desenhar_poligonos(axs[0, 1], ler_geometrias(ETIQUETAS_BIN, jan_m, (), sr), "white", alpha=1)
    for ax in axs[0]:
        eixos_mapa(ax, jan_m)
        ax.add_patch(Rectangle((e.XMin, e.YMin), e.XMax - e.XMin, e.YMax - e.YMin, fc="none",
                               ec="#eb6834", lw=1.8, ls="--"))
    axs[0, 0].set_title("MTRE: chip 512 × 512 píxeis (256 × 256 m) – imagem", fontsize=8.5, loc="left")
    axs[0, 1].set_title("etiqueta (via a branco); tracejado: chip da U-Net", fontsize=8.5, loc="left")
    barra_escala(axs[0, 0], jan_m, 50)
    # linha 2: U-Net (128 m), da exportação, à mesma escala (ocupa 1/4 da área)
    for ax, dados, cmap in ((axs[1, 0], ler_chip(img_u), None), (axs[1, 1], mascara_etiqueta(lab_u), "gray")):
        ax.imshow(dados, cmap=cmap, extent=(e.XMin, e.XMax, e.YMin, e.YMax), interpolation="nearest")
        ax.set_xlim(cx - 128, cx + 128); ax.set_ylim(cy - 128, cy + 128); ax.set_aspect("equal"); limpar_eixos(ax)
        ax.add_patch(Rectangle((e.XMin, e.YMin), e.XMax - e.XMin, e.YMax - e.YMin, fc="none", ec="#eb6834", lw=1.8))
    axs[1, 0].set_title("U-Net: chip 256 × 256 píxeis (128 × 128 m) – imagem", fontsize=8.5, loc="left")
    axs[1, 1].set_title("etiqueta (via a branco)", fontsize=8.5, loc="left")
    fig.text(0.5, 0.02, "Os dois chips estão à mesma escala e centrados no mesmo ponto: o chip do MTRE cobre "
                        "4 vezes a área do da U-Net, com mais contexto para a continuidade das vias.",
             ha="center", fontsize=8.5)
    guardar(fig, "fig_2_6_chips.png")


def ler_perdas(pasta_modelo):
    """(épocas, perda de treino, perda de validação) a partir do mensagens.txt do registo."""
    cand = [os.path.join(pasta_modelo + "_registo", "mensagens.txt"), os.path.join(pasta_modelo, "mensagens.txt")]
    fich = next((c for c in cand if os.path.exists(c)), None)
    if not fich:
        raise FileNotFoundError(f"mensagens.txt não encontrado para {pasta_modelo}")
    ep, tr, va = [], [], []
    with open(fich, encoding="utf-8", errors="ignore") as fh:
        for linha in fh:
            m = re.match(r"^\s*(\d+)\s+(-?\d+\.\d+(?:e-?\d+)?)\s+(-?\d+\.\d+(?:e-?\d+)?)", linha)
            if m:
                e = int(m.group(1))
                if ep and e <= ep[-1]:     # nova tabela (ex.: modo teste anterior): recomeça
                    ep, tr, va = [], [], []
                ep.append(e); tr.append(float(m.group(2))); va.append(float(m.group(3)))
    if not ep:
        raise RuntimeError(f"sem tabela de épocas em {fich}")
    return np.array(ep), np.array(tr), np.array(va)


def fig_2_7():
    fig, axs = plt.subplots(1, len(MODELOS_TREINO), figsize=(5 * len(MODELOS_TREINO), 3.8), squeeze=False)
    for ax, (nome, pasta) in zip(axs[0], MODELOS_TREINO.items()):
        try:
            ep, tr, va = ler_perdas(pasta)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha="center", va="center", fontsize=7, wrap=True, transform=ax.transAxes)
            limpar_eixos(ax); ax.set_title(nome); continue
        ax.plot(ep, tr, "-", color=CAT[0], lw=2, marker="o", ms=4, label="Treino")
        ax.plot(ep, va, "--", color=CAT[1], lw=2, marker="s", ms=4, label="Validação")
        melhor = int(np.argmin(va))
        ax.axvline(ep[melhor], color="#999999", lw=0.8, ls=":")
        ax.annotate(f"mínimo da validação\n(época {ep[melhor]})", xy=(ep[melhor], va[melhor]),
                    xytext=(-20, 45), textcoords="offset points", fontsize=7.5, ha="right",
                    bbox=dict(fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="->", lw=0.7))
        ax.text(0.98, 0.95, f"{len(ep)} épocas\n(paragem antecipada)" if len(ep) < 50 else f"{len(ep)} épocas",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="#555555")
        ax.set_title(nome); ax.set_xlabel("Época"); ax.set_ylabel("Perda")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(VIRGULA); ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    guardar(fig, "fig_2_7_perdas.png")


# ===========================================================================
GRUPOS = [
    ("A", [("1_1", fig_1_1), ("1_2", fig_1_2), ("1_3", fig_1_3), ("1_4", fig_1_4), ("2_3", fig_2_3), ("2_8", fig_2_8)]),
    ("B", [("2_10", fig_2_10), ("2_15", fig_2_15)]),
    ("C", [("2_1", fig_2_1), ("2_2", fig_2_2), ("2_4", fig_2_4), ("2_5", fig_2_5), ("2_6", fig_2_6), ("2_7", fig_2_7)]),
]

if __name__ == "__main__":
    # argumentos da linha de comandos (ex.: 2.4 2.6) têm prioridade sobre FIGURAS
    if sys.argv[1:]:
        FIGURAS = [a.replace(".", "_") for a in sys.argv[1:]]
    if FIGURAS:
        validas = [fid for _, figs in GRUPOS for fid, _ in figs]
        for f in FIGURAS:
            if f not in validas:
                print(f"Figura {f.replace('_', '.')} não existe neste script "
                      f"(opções: {', '.join(v.replace('_', '.') for v in validas)})")
    print(f"Figuras em {PASTA_FIGURAS}")
    for grupo, figs in GRUPOS:
        if grupo == "C" and arcpy is None and (not FIGURAS or any(f in FIGURAS for f, _ in figs)):
            print("Grupo C saltado: arcpy não disponível (correr no Python do ArcGIS Pro)")
            continue
        for fid, fn in figs:
            if FIGURAS and fid not in FIGURAS:
                continue
            print(f"Figura {fid.replace('_', '.')}")
            try:
                fn()
            except Exception as e:
                print(f"  ERRO na figura {fid}: {e}")
                traceback.print_exc()
                plt.close("all")
    print("Concluído")