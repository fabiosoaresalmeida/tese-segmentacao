# -*- coding: utf-8 -*-
r"""
32_figuras_ocupacao.py  (ArcGIS Pro 3.6)

Gera as figuras do capítulo da ocupação do solo (Capitulo_Ocupacao_Solo.docx), com a
mesma numeração do capítulo. Cada figura é um PNG em PASTA_FIGURAS:

  fig01_enquadramento.png        ortomosaico com a grelha das 16 ortos e as 3 de teste
  fig02_orto_ndsm.png            ortofotografia e nDSM na mesma área
  fig03_cadeia.png               fluxograma da cadeia de processamento (esquema)
  fig04_rotulos.png              rótulos sobre a ortofotografia
  fig05_chips.png                exemplos de chips de treino (imagem e rótulo)
  fig06_contexto.png             recorte das ortos de teste com contexto (esquema)
  fig07_matriz_confusao.png      matriz de confusão e TP, FP, FN (esquema)
  fig08_f1_classes.png           F1 por classe dos 4 modelos (gráfico)
  fig09_modelos.png              classificações dos 4 modelos numa área de pomar e vinha
  fig10_ensemble_erros.png       referência, ensemble e mapa de erros
  fig11_concordancia.png         raster de concordância e exatidão por nível
  fig12_confusoes.png            4 exemplos de confusões típicas
  fig13_samlora_ignorar.png      previsões da classe Ignorar pelo SAMLoRA

As figuras 3, 6, 7, 8 e a parte (b) da 11 só usam matplotlib e os CSV da avaliação.
As restantes leem os rasters preparados pelo 30_avaliar_ocupacao.py e pelo
31_ensemble_ocupacao.py (ortos de teste com contexto, referência e máscara ao píxel,
classificações e concordância), por isso esses scripts têm de ter corrido antes.

Recortes (RECORTES): (orto, x do centro, y do centro, lado em m). Com x e y = None,
o recorte é escolhido automaticamente pelo critério de cada figura (ex.: a janela com
mais Pomar, Pomar e vinha e Vinha ao mesmo tempo). As coordenadas escolhidas são
escritas no ecrã, para se poderem fixar ou ajustar à mão. Com orto = None, procura
nas 3 ortos de teste.

Cores das classes (iguais em todas as figuras): CORES, na configuração.
Mapas de erros: verde = correto | vermelho = erro | cinzento = fora da avaliação.

Correr no Python Command Prompt do ArcGIS Pro, na pasta do script:
    python 32_figuras_ocupacao.py
    python 32_figuras_ocupacao.py 8 11      (só as figuras 8 e 11)
"""
import os
import sys
import csv
import glob
import traceback
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
from matplotlib.colors import ListedColormap, BoundaryNorm

# ============================================================
# CONFIGURACAO
# ============================================================
PASTA_AVAL      = r"D:\DL\Avaliacao\126_ocupacao"          # 4 bandas, sem TTA (+ ensemble)
PASTA_AVAL_NDSM = r"D:\DL\Avaliacao\126_ocupacao_nDSM"     # 5 bandas (para o nDSM da fig. 2)
PASTA_FIGURAS   = r"D:\DL\Avaliacao\126_ocupacao_figuras"

ORTOMOSAICO = r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif"
SEP = r"D:\Users\Cap_Almeida\Projeto\126\126_OcupacaoSolo\32_separacao_unet"
GRELHA = os.path.join(SEP, "ortos_grelha.shp")                # do 22_separar_treino_teste
CAMPO_NOME = "NOME"
CHIPS = r"D:\Users\Cap_Almeida\Projeto\126\126_OcupacaoSolo\33_Training_unet\chips_ocupacao_256_128"
PORTUGAL_SHP = None    # opcional: contorno de Portugal continental para o enquadramento da fig. 1

ORTOS_TESTE = ["126-I-3", "126-II-4", "126-IV-3"]
CELL = 0.5

# Modelos (pasta da classificação em PASTA_AVAL\classificacoes, nome, mapa das previsões)
MODELOS = [
    ("samlora_v1",       "SAMLoRA",   {0: 9}),
    ("deeplabv3_r50_v2", "DeepLabV3", {}),
    ("unet_r50_v2",      "U-Net",     {}),
    ("pspnet_r50_v2",    "PSPNet",    {}),
]
ENSEMBLE = ("ens_maioria_especialista", "Ensemble (maioria + especialista)")

# Recortes: figura -> (orto, x, y, lado em m); x = y = None -> automático
RECORTES = {
    2:  (None,       None, None, 500),
    4:  (None,       None, None, 600),
    9:  ("126-II-4", None, None, 500),
    10: (None,       None, None, 500),
    13: (None,       None, None, 300),
}
# Figura 12: (título, classe de referência, classe prevista, lado em m); None = limite generalizado
CONFUSOES = [
    ("(a) Pomar classificado como Pomar e vinha",           3, 2, 250),
    ("(b) Arvoredo esparso classificado como Mato denso",   5, 6, 250),
    ("(c) Sem representação classificado como Vinha",       9, 1, 250),
    ("(d) Limite da referência e limite visível na imagem", None, None, 250),
]
ORTO_CONCORDANCIA = "126-II-4"   # orto da fig. 11 (a)

BANDA_NDSM = 5        # banda do nDSM no mosaico de 5 bandas
NDSM_MAX_M = 40       # altura (m) correspondente ao valor 255; None se o nDSM estiver em metros
NDSM_VMAX_M = 20      # limite superior da escala de cores do nDSM (m)
AMOSTRA_CHIPS = 6000  # n.º máximo de rótulos lidos para escolher os chips da fig. 5
DPI = 300

CLASSES = {1: "Vinha", 2: "Pomar e vinha", 3: "Pomar", 4: "Arvoredo denso", 5: "Arvoredo esparso",
           6: "Mato denso", 7: "Água", 8: "Ignorar", 9: "Sem representação"}
CORES = {0: "#FFFFFF", 1: "#7B2D8E", 2: "#D9822B", 3: "#F2D21B", 4: "#1E6B34", 5: "#8FD18A",
         6: "#9C7A3C", 7: "#2E7DC9", 8: "#8C8C8C", 9: "#EDE6D3"}
COR_OK, COR_ERRO, COR_FORA = "#2CA02C", "#D62728", "#BFBFBF"
CORES_CONC = {1: "#D62728", 2: "#FF9F1C", 3: "#C5D86D", 4: "#2CA02C"}
CORES_MOD = {"SAMLoRA": "#4C72B0", "DeepLabV3": "#DD8452", "U-Net": "#55A868", "PSPNet": "#C44E52"}
# ============================================================

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.titlesize": 9,
                     "savefig.dpi": DPI, "savefig.bbox": "tight"})
_arcpy = None


def arcpy_():
    """O arcpy só é carregado nas figuras que leem rasters."""
    global _arcpy
    if _arcpy is None:
        print("a carregar o arcpy...", flush=True)
        import arcpy
        _arcpy = arcpy
    return _arcpy


def nome_seguro(txt):
    return txt.replace("-", "_").replace(" ", "_").replace(".", "_")


def gravar(fig, nome):
    os.makedirs(PASTA_FIGURAS, exist_ok=True)
    caminho = os.path.join(PASTA_FIGURAS, nome)
    fig.savefig(caminho, facecolor="white")
    plt.close(fig)
    print(f"   gravada: {caminho}")


# ------------------------------------------------------------------ leitura de rasters
class Grelha:
    """Orto de teste preparada pelo 30: grelha comum à orto, referência, máscara e classificações."""

    def __init__(self, orto, pasta=PASTA_AVAL):
        a = arcpy_()
        so = nome_seguro(orto)
        self.orto = orto
        self.tif = os.path.join(pasta, "ortos_teste", f"orto_{so}.tif")
        self.ref_tif = os.path.join(pasta, "ortos_teste", f"ref_{so}.tif")
        self.msk_tif = os.path.join(pasta, "ortos_teste", f"mascara_{so}.tif")
        for c in (self.tif, self.ref_tif, self.msk_tif):
            if not os.path.exists(c):
                raise FileNotFoundError(f"Falta {c} (correr antes o 30_avaliar_ocupacao.py)")
        r = a.Raster(self.tif)
        self.xmin, self.ymin = r.extent.XMin, r.extent.YMin
        self.nx, self.ny = r.width, r.height
        self.cs = r.meanCellWidth
        self.nb = r.bandCount
        self._cache = {}

    def ler(self, tif, nodata=0):
        """Raster inteiro na grelha da orto (linhas de cima para baixo)."""
        if tif not in self._cache:
            a = arcpy_()
            self._cache[tif] = a.RasterToNumPyArray(tif, a.Point(self.xmin, self.ymin),
                                                    self.nx, self.ny, nodata_to_value=nodata)
        return self._cache[tif]

    def ref(self):
        return self.ler(self.ref_tif, 0).astype(np.int16)

    def mascara(self):
        return self.ler(self.msk_tif, 0) == 1

    def valido(self):
        ref = self.ref()
        return self.mascara() & ~np.isin(ref, [0, 8])

    def classificacao(self, modelo, mapa=None, pasta=PASTA_AVAL):
        tif = os.path.join(pasta, "classificacoes", modelo, f"class_{nome_seguro(self.orto)}.tif")
        if not os.path.exists(tif):
            raise FileNotFoundError(f"Falta {tif}")
        p = self.ler(tif, 0).astype(np.int16)
        if mapa:
            p = p.copy()
            for de, para in mapa.items():
                p[p == de] = para
        return p

    def concordancia(self):
        tif = os.path.join(PASTA_AVAL, "classificacoes", "concordancia", f"conc_{nome_seguro(self.orto)}.tif")
        if not os.path.exists(tif):
            raise FileNotFoundError(f"Falta {tif} (correr antes o 31_ensemble_ocupacao.py)")
        return self.ler(tif, 0)

    def janela_px(self, x, y, lado):
        """Índices (linha, coluna) da janela de lado 'lado' m centrada em (x, y)."""
        n = int(round(lado / self.cs))
        c0 = int(round((x - self.xmin) / self.cs)) - n // 2
        l0 = int(round((self.ymin + self.ny * self.cs - y) / self.cs)) - n // 2
        c0 = min(max(c0, 0), self.nx - n)
        l0 = min(max(l0, 0), self.ny - n)
        return l0, c0, n

    def centro(self, l0, c0, n):
        return (self.xmin + (c0 + n / 2) * self.cs, self.ymin + (self.ny - l0 - n / 2) * self.cs)

    def rgb(self, l0, c0, n, tif=None, bandas=(0, 1, 2)):
        a = arcpy_()
        tif = tif or self.tif
        x = self.xmin + c0 * self.cs
        y = self.ymin + (self.ny - l0 - n) * self.cs
        arr = a.RasterToNumPyArray(tif, a.Point(x, y), n, n, nodata_to_value=0)
        if arr.ndim == 2:
            arr = arr[None]
        return realce(np.stack([arr[b] for b in bandas], axis=-1))


_GRELHAS = {}


def grelha(orto, pasta=PASTA_AVAL):
    """Grelha da orto, guardada para não ler os mesmos rasters várias vezes."""
    if (orto, pasta) not in _GRELHAS:
        _GRELHAS[(orto, pasta)] = Grelha(orto, pasta)
    return _GRELHAS[(orto, pasta)]


def realce(img, p=(2, 98)):
    img = img.astype(np.float32)
    out = np.zeros_like(img)
    for b in range(img.shape[-1]):
        v = img[..., b]
        lo, hi = np.percentile(v[v > 0], p) if np.any(v > 0) else (0, 255)
        out[..., b] = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def cinzento(rgb):
    g = rgb.mean(axis=-1)
    return np.stack([g, g, g], axis=-1)


def melhor_janela(score, aceitar, n, passo=None):
    """(l0, c0) da janela n x n com maior soma de 'score', só onde 'aceitar' é True em toda a janela."""
    passo = passo or max(n // 4, 1)
    def integral(a):
        s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
        s[1:, 1:] = np.cumsum(np.cumsum(a, 0), 1)
        return s
    S, A = integral(score.astype(np.float64)), integral(aceitar.astype(np.float64))
    melhor, pos = -1.0, None
    for l0 in range(0, score.shape[0] - n + 1, passo):
        for c0 in range(0, score.shape[1] - n + 1, passo):
            soma = lambda I: I[l0 + n, c0 + n] - I[l0, c0 + n] - I[l0 + n, c0] + I[l0, c0]
            if soma(A) < n * n * 0.98:
                continue
            v = soma(S)
            if v > melhor:
                melhor, pos = v, (l0, c0)
    return pos, melhor


def escolher(fig_n, criterio, ortos=None):
    """Recorte da figura: fixo em RECORTES ou automático (melhor 'criterio' nas ortos).
    criterio(grelha, n) -> (l0, c0, valor)."""
    orto, x, y, lado = RECORTES[fig_n]
    if orto is not None and x is not None:
        g = grelha(orto)
        return g, g.janela_px(x, y, lado)
    melhor = None
    for o in ([orto] if orto else (ortos or ORTOS_TESTE)):
        g = grelha(o)
        n = int(round(lado / g.cs))
        l0, c0, v = criterio(g, n)
        if l0 is not None and (melhor is None or v > melhor[0]):
            melhor = (v, g, (l0, c0, n))
    if melhor is None:
        raise RuntimeError(f"Figura {fig_n}: nenhum recorte encontrado")
    g, jan = melhor[1], melhor[2]
    cx, cy = g.centro(*jan)
    print(f"   figura {fig_n}: recorte automático em {g.orto}, centro ({cx:.0f}, {cy:.0f}), "
          f"lado {jan[2] * g.cs:.0f} m  -> RECORTES[{fig_n}] = (\"{g.orto}\", {cx:.0f}, {cy:.0f}, {jan[2] * g.cs:.0f})")
    return g, jan


def criterio_minimo(classes, ref_fn=None):
    """Janela onde todas as 'classes' estão presentes: maximiza a menor fração entre elas."""
    def crit(g, n):
        ref = g.ref() if ref_fn is None else ref_fn(g)
        msk = g.mascara()
        # aproximação: escolhe pela soma do mínimo local em blocos
        b = max(n // 4, 8)
        H, W = ref.shape[0] // b, ref.shape[1] // b
        fr = []
        for c in classes:
            m = (ref[:H * b, :W * b] == c).reshape(H, b, W, b).mean(axis=(1, 3))
            fr.append(m)
        # janela de k x k blocos
        k = max(n // b, 1)
        melhor, pos = -1, None
        mk = msk[:H * b, :W * b].reshape(H, b, W, b).mean(axis=(1, 3))
        for i in range(0, H - k + 1):
            for j in range(0, W - k + 1):
                if mk[i:i + k, j:j + k].mean() < 0.98:
                    continue
                v = min(f[i:i + k, j:j + k].mean() for f in fr)
                if v > melhor:
                    melhor, pos = v, (i * b, j * b)
        return (pos[0], pos[1], melhor) if pos else (None, None, -1)
    return crit


def criterio_diversidade(bonus=None):
    """Janela com mais classes presentes (cada classe conta até 10 % da janela)."""
    bonus = bonus or {}
    def crit(g, n):
        ref = g.ref()
        b = max(n // 4, 8)
        H, W = ref.shape[0] // b, ref.shape[1] // b
        fr = {c: (ref[:H * b, :W * b] == c).reshape(H, b, W, b).mean(axis=(1, 3)) for c in CLASSES}
        mk = g.mascara()[:H * b, :W * b].reshape(H, b, W, b).mean(axis=(1, 3))
        k = max(n // b, 1)
        melhor, pos = -1, None
        for i in range(0, H - k + 1):
            for j in range(0, W - k + 1):
                if mk[i:i + k, j:j + k].mean() < 0.98:
                    continue
                v = sum(min(f[i:i + k, j:j + k].mean(), 0.10) * (1 + bonus.get(c, 0)) for c, f in fr.items())
                if v > melhor:
                    melhor, pos = v, (i * b, j * b)
        return (pos[0], pos[1], melhor) if pos else (None, None, -1)
    return crit


# ------------------------------------------------------------------ desenho
def cmap_classes():
    vals = list(range(0, 10))
    return ListedColormap([CORES[v] for v in vals]), BoundaryNorm(np.arange(-0.5, 10.5, 1), 10)


def mostrar_classes(ax, arr, titulo, fundo=None, alfa=1.0):
    cm, nm = cmap_classes()
    if fundo is not None:
        ax.imshow(fundo, interpolation="nearest")
        ax.imshow(np.ma.masked_equal(arr, 0), cmap=cm, norm=nm, alpha=alfa, interpolation="nearest")
    else:
        ax.imshow(arr, cmap=cm, norm=nm, interpolation="nearest")
    eixo(ax, titulo)


def mapa_erros(ref, pred, valido):
    out = np.zeros(ref.shape + (3,), np.float32)
    cor = lambda h: np.array(matplotlib.colors.to_rgb(h), np.float32)
    out[:] = cor(COR_FORA)
    out[valido & (ref == pred)] = cor(COR_OK)
    out[valido & (ref != pred)] = cor(COR_ERRO)
    return out


def eixo(ax, titulo=""):
    ax.set_xticks([])
    ax.set_yticks([])
    if titulo:
        ax.set_title(titulo)


def escala_grafica(ax, ext, comp_m=4000, partes=4):
    """Escala gráfica por baixo do mapa (fora da imagem), em coordenadas do mapa."""
    xmin, xmax, ymin, ymax = ext
    H = ymax - ymin
    y0, h = ymin - 0.17 * H, 0.022 * H
    passo = comp_m / partes
    for k in range(partes):
        ax.add_patch(Rectangle((xmin + k * passo, y0), passo, h, fc="black" if k % 2 == 0 else "white",
                               ec="black", lw=0.6, clip_on=False))
    for k in range(partes + 1):
        ax.text(xmin + k * passo, y0 - 0.012 * H, f"{k * passo / 1000:g}".replace(".", ","),
                ha="center", va="top", fontsize=7)
    ax.text(xmin + comp_m + 0.015 * (xmax - xmin), y0 + h / 2, "km", ha="left", va="center", fontsize=7)


def seta_norte(ax, x=1.045, y=0.97, comp=0.16):
    """Seta do norte fora do mapa, à direita (coordenadas da figura do eixo)."""
    ax.annotate("", xy=(x, y), xytext=(x, y - comp), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.45", lw=1.6, color="black"),
                annotation_clip=False)
    ax.text(x, y + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=11,
            fontweight="bold", clip_on=False)


def legenda_classes(fig, classes=None, ncol=5, y=0.0):
    classes = classes or [1, 2, 3, 4, 5, 6, 7, 9, 8]
    h = [Patch(fc=CORES[c], ec="0.4", lw=0.4, label=CLASSES[c]) for c in classes]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


def legenda_erros(fig, y=0.0, ncol=3):
    h = [Patch(fc=COR_OK, label="Correto"), Patch(fc=COR_ERRO, label="Erro"),
         Patch(fc=COR_FORA, label="Fora da avaliação (Ignorar, sem polígono)")]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


# ------------------------------------------------------------------ CSV
def ler_csv(nome, pasta=PASTA_AVAL):
    caminho = os.path.join(pasta, nome)
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


# ============================================================ FIGURAS
def fig01():
    a = arcpy_()
    thumb = os.path.join("memory", "thumb_126")
    if a.Exists(thumb):
        a.management.Delete(thumb)
    a.management.Resample(ORTOMOSAICO, thumb, "16 16", "BILINEAR")
    r = a.Raster(thumb)
    img = a.RasterToNumPyArray(thumb, nodata_to_value=0)
    rgb = realce(np.stack([img[0], img[1], img[2]], -1))
    ext = (r.extent.XMin, r.extent.XMax, r.extent.YMin, r.extent.YMax)
    ncol = 2 if PORTUGAL_SHP else 1
    fig, axs = plt.subplots(1, ncol, figsize=(7.0 if ncol == 2 else 6.2, 4.2),
                            gridspec_kw={"width_ratios": [1, 3]} if ncol == 2 else None)
    axs = np.atleast_1d(axs)
    ax = axs[-1]
    ax.imshow(rgb, extent=ext)
    xs_div, ys_div = set(), set()
    with a.da.SearchCursor(GRELHA, ["SHAPE@", CAMPO_NOME]) as cur:
        for shp, nome in cur:
            e = shp.extent
            xs_div.update((round(e.XMin), round(e.XMax)))
            ys_div.update((round(e.YMin), round(e.YMax)))
            teste = nome in ORTOS_TESTE
            ax.add_patch(Rectangle((e.XMin, e.YMin), e.width, e.height, fill=False,
                                   ec="#FFD400" if teste else "white", lw=2.2 if teste else 0.7))
            ax.text((e.XMin + e.XMax) / 2, (e.YMin + e.YMax) / 2, nome, ha="center", va="center",
                    fontsize=7, color="black" if teste else "white", fontweight="bold" if teste else "normal",
                    bbox=dict(fc="#FFD400", ec="none", pad=1) if teste else None)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    # coordenadas (m) nas divisões das ortofotografias, sem títulos dos eixos
    fmt = lambda v: f"{v:,.0f}".replace(",", " ")
    ax.set_xticks(sorted(xs_div))
    ax.set_xticklabels([fmt(v) for v in sorted(xs_div)])
    ax.set_yticks(sorted(ys_div))
    ax.set_yticklabels([fmt(v) for v in sorted(ys_div)])
    ax.tick_params(labelsize=7, length=3)
    escala_grafica(ax, ext)
    seta_norte(ax)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec="#FFD400", lw=2, label="Ortofotografias de teste"),
                       Rectangle((0, 0), 1, 1, fill=False, ec="0.3", lw=0.8, label="Ortofotografias de treino")],
              loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    if PORTUGAL_SHP:
        axp = axs[0]
        with a.da.SearchCursor(PORTUGAL_SHP, ["SHAPE@"], spatial_reference=a.Describe(ORTOMOSAICO).spatialReference) as cur:
            for (shp,) in cur:
                for parte in shp:
                    pts = [(p.X, p.Y) for p in parte if p]
                    if pts:
                        xs, ys = zip(*pts)
                        axp.fill(xs, ys, fc="0.9", ec="0.4", lw=0.5)
        axp.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fc="#D62728", ec="#D62728"))
        axp.set_aspect("equal")
        eixo(axp, "")
    a.management.Delete(thumb)
    gravar(fig, "fig01_enquadramento.png")


def fig02():
    crit = criterio_minimo([1, 4, 6])
    g, (l0, c0, n) = escolher(2, crit)
    gn = grelha(g.orto, PASTA_AVAL_NDSM)
    if gn.nb < BANDA_NDSM:
        raise RuntimeError(f"{gn.tif} tem {gn.nb} bandas; falta a banda do nDSM")
    a = arcpy_()
    x = gn.xmin + c0 * gn.cs
    y = gn.ymin + (gn.ny - l0 - n) * gn.cs
    arr = a.RasterToNumPyArray(gn.tif, a.Point(x, y), n, n, nodata_to_value=0)
    rgb = realce(np.stack([arr[0], arr[1], arr[2]], -1))
    ndsm = arr[BANDA_NDSM - 1].astype(np.float32)
    if NDSM_MAX_M:
        ndsm = ndsm * NDSM_MAX_M / 255.0
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.7))
    axs[0].imshow(rgb)
    eixo(axs[0], "(a) Ortofotografia (2013)")
    im = axs[1].imshow(ndsm, cmap="viridis", vmin=0, vmax=NDSM_VMAX_M)
    eixo(axs[1], "(b) nDSM (2025)")
    fig.canvas.draw()
    pos = axs[1].get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.075, pos.width, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Altura acima do terreno (m)")
    cb.ax.tick_params(labelsize=7)
    gravar(fig, "fig02_orto_ndsm.png")


def caixa(ax, x, y, w, h, texto, cor="#DCE6F2", ec="#1F4E79", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=cor, ec=ec, lw=0.9))
    ax.text(x, y, texto, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            wrap=True)


def seta(ax, x0, y0, x1, y1, txt=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.25"))
    if txt:
        ax.text((x0 + x1) / 2 + 0.08, (y0 + y1) / 2, txt, fontsize=7, va="center", color="0.3")


def fig03():
    fig, ax = plt.subplots(figsize=(6.3, 8.6))
    ax.set_xlim(0, 10.25)
    ax.set_ylim(1.3, 13.8)
    ax.axis("off")
    E = "#F2F2F2"
    caixa(ax, 2.6, 13.2, 4.4, 0.9, "Edição cartográfica (2018)\na_vegetacao, a_hidro, a_constr, l_vias", E, "0.4")
    caixa(ax, 7.4, 13.2, 4.0, 0.9, "Ortomosaico de 4 bandas\nR, G, B, NIR (2013), 0,5 m", E, "0.4")
    caixa(ax, 4.6, 11.6, 7.4, 1.0, "21  Rótulos sem sobreposições\nIgnorar > Água > Vegetação; buffer das vias; classe 9", bold=False)
    caixa(ax, 4.6, 10.0, 7.4, 1.0, "22  Separação treino / teste\n3 ortos de teste; máscara das 13 ortos de treino")
    caixa(ax, 4.6, 8.4, 7.4, 1.0, "23–24  Chips 256 × 256 px, passo 128\nClassified Tiles; 30 892 chips; verificação")
    caixa(ax, 4.6, 6.8, 7.4, 1.0, "25  Treino\nU-Net, DeepLabV3, PSPNet (ResNet-50) e SAMLoRA (ViT-B)")
    caixa(ax, 4.6, 5.2, 7.4, 1.0, "30  Classificação das 3 ortos de teste (± TTA)\nmatriz de confusão e métricas")
    caixa(ax, 4.6, 3.6, 7.4, 1.0, "31  Ensemble e concordância\nmaioria, ponderado, especialista")
    caixa(ax, 4.6, 2.0, 7.4, 0.9, "Ocupação do solo + camada de confiança", "#E2EFDA", "#375623", bold=True)
    for (x0, y0) in ((2.6, 12.75), (7.4, 12.75)):
        seta(ax, x0, y0, 4.4 if x0 < 5 else 4.8, 12.1)
    for y in (11.1, 9.5, 7.9, 6.3, 4.7, 3.1):
        seta(ax, 4.6, y, 4.6, y - 0.5)
    # ramo do nDSM
    caixa(ax, 9.4, 9.4, 1.45, 1.8, "nDSM\nMDS − MDT\n(DGT, 2025)\n→ 5 bandas", "#FFF2CC", "#BF8F00", fs=6.8)
    seta(ax, 9.0, 8.55, 8.3, 8.4)
    seta(ax, 9.2, 8.55, 8.3, 6.8)
    seta(ax, 9.4, 8.55, 8.3, 5.2)
    gravar(fig, "fig03_cadeia.png")


def fig04():
    crit = criterio_diversidade(bonus={7: 2, 8: 1})
    g, (l0, c0, n) = escolher(4, crit)
    rgb = g.rgb(l0, c0, n)
    ref = g.ref()[l0:l0 + n, c0:c0 + n]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9))
    axs[0].imshow(rgb)
    eixo(axs[0], "(a) Ortofotografia")
    mostrar_classes(axs[1], ref, "(b) Rótulos sobre a ortofotografia", fundo=rgb, alfa=0.55)
    legenda_classes(fig, y=-0.04)
    gravar(fig, "fig04_rotulos.png")


def fig05():
    from PIL import Image
    lab = sorted(glob.glob(os.path.join(CHIPS, "labels", "*.tif")))
    if not lab:
        raise FileNotFoundError(f"Sem rótulos em {CHIPS}\\labels")
    passo = max(len(lab) // AMOSTRA_CHIPS, 1)
    alvos = {1: None, 3: None, 5: None, 8: None}
    print(f"   a ler {len(lab[::passo])} de {len(lab)} rótulos para escolher os exemplos...")
    for f in lab[::passo]:
        arr = np.array(Image.open(f))
        if arr.ndim > 2:
            arr = arr[..., 0]
        fr = {c: np.mean(arr == c) for c in range(10)}
        ncl = sum(v > 0.03 for c, v in fr.items() if c in CLASSES)
        for c in alvos:
            # a classe-alvo dominante, mas com pelo menos 3 classes no chip
            v = fr[c] if c != 8 else min(fr[8], 0.25) + fr[9]
            if ncl >= 3 and (alvos[c] is None or v > alvos[c][0]):
                alvos[c] = (v, f)
    escolhidos = [(c, v[1]) for c, v in alvos.items() if v]
    a = arcpy_()
    fig, axs = plt.subplots(2, len(escolhidos), figsize=(1.75 * len(escolhidos), 3.8))
    titulos = {1: "Vinha", 3: "Pomar", 5: "Arvoredo esparso", 8: "Vias e sem repr."}
    for j, (c, f) in enumerate(escolhidos):
        img_f = os.path.join(CHIPS, "images", os.path.basename(f))
        img = a.RasterToNumPyArray(img_f, nodata_to_value=0)
        axs[0, j].imshow(realce(np.stack([img[0], img[1], img[2]], -1)))
        eixo(axs[0, j], titulos[c])
        arr = np.array(Image.open(f))
        if arr.ndim > 2:
            arr = arr[..., 0]
        mostrar_classes(axs[1, j], arr, "")
    for k, txt in enumerate(("Imagem", "Rótulo")):
        axs[k, 0].text(-0.08, 0.5, txt, transform=axs[k, 0].transAxes, ha="right", va="center", fontsize=8)
    legenda_classes(fig, ncol=5, y=-0.06)
    gravar(fig, "fig05_chips.png")


def fig06():
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.set_xlim(-1.2, 10.2)
    ax.set_ylim(-1.2, 7.6)
    ax.axis("off")
    ax.add_patch(Rectangle((1, 1), 8, 5, fc="#DCE6F2", ec="#1F4E79", lw=1.4, zorder=1))
    ax.text(5, 3.5, "Ortofotografia de teste\n4000 × 2500 m\n(avaliada)", ha="center", va="center", fontsize=9)
    ax.add_patch(Rectangle((0, 0), 10, 7, fill=False, ec="0.3", lw=1.0, ls="--"))
    ax.add_patch(Rectangle((0, 0), 1, 7, fc="#FCE4D6", ec="none", alpha=0.9))
    ax.annotate("contexto espelhado\n(fora da folha)", xy=(0.5, 1.6), xytext=(2.4, 1.6), fontsize=7,
                ha="left", va="center", arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.text(5, 6.5, "contexto de 256 m tirado das ortofotografias vizinhas", ha="center", va="center", fontsize=8)
    ax.annotate("", xy=(9, 6.0), xytext=(10, 6.0), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(9.5, 5.65, "256 m", ha="center", fontsize=7)
    ax.plot([0, 0], [-0.4, 7.4], color="#C00000", lw=2)
    ax.text(0.1, 7.35, "limite da folha 126", color="#C00000", fontsize=8, ha="left")
    ax.text(5.5, -0.75, "classificação com padding de 64 px; métricas só dentro da ortofotografia",
            ha="center", fontsize=8)
    gravar(fig, "fig06_contexto.png")


def fig07():
    K = 4
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.set_xlim(-2.4, K + 1.3)
    ax.set_ylim(-1.5, K + 1.1)
    ax.invert_yaxis()
    ax.axis("off")
    i_sel = 1
    for i in range(K):
        for j in range(K):
            cor = "#C6EFCE" if i == j else "white"
            if i == i_sel and j != i_sel:
                cor = "#F8CBAD"
            if j == i_sel and i != i_sel:
                cor = "#BDD7EE"
            if i == j == i_sel:
                cor = "#70AD47"
            ax.add_patch(Rectangle((j, i), 1, 1, fc=cor, ec="0.4", lw=0.8))
            ax.text(j + 0.5, i + 0.5, f"$n_{{{i + 1}{j + 1}}}$", ha="center", va="center", fontsize=10)
        ax.text(-0.15, i + 0.5, f"{i + 1}", ha="right", va="center")
        ax.text(K + 0.55, i + 0.5, f"$n_{{{i + 1}+}}$", ha="center", va="center", fontsize=10)
    for j in range(K):
        ax.text(j + 0.5, -0.15, f"{j + 1}", ha="center", va="bottom")
        ax.text(j + 0.5, K + 0.45, f"$n_{{+{j + 1}}}$", ha="center", va="center", fontsize=10)
    ax.text(K / 2, -0.75, "Classe prevista (j)", ha="center", fontsize=9, fontweight="bold")
    ax.text(-0.45, K / 2, "Classe de\nreferência (i)", va="center", ha="right", fontsize=9, fontweight="bold")
    ax.text(K + 0.55, -0.15, "Total", ha="center", va="bottom", fontsize=8)
    ax.text(K + 0.55, K + 0.45, "$N$", ha="center", va="center", fontsize=10)
    h = [Patch(fc="#70AD47", ec="0.4", label=f"TP da classe {i_sel + 1} ($n_{{{i_sel + 1}{i_sel + 1}}}$)"),
         Patch(fc="#F8CBAD", ec="0.4", label=f"FN da classe {i_sel + 1} (omissões, linha {i_sel + 1})"),
         Patch(fc="#BDD7EE", ec="0.4", label=f"FP da classe {i_sel + 1} (comissões, coluna {i_sel + 1})"),
         Patch(fc="#C6EFCE", ec="0.4", label="Diagonal: píxeis corretos")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.06), fontsize=8)
    gravar(fig, "fig07_matriz_confusao.png")


def fig08():
    linhas = ler_csv("metricas_classe.csv")
    ordem = [1, 9, 4, 2, 6, 7, 5, 3]                       # por área decrescente no teste
    nomes = {r["classe"]: r["nome"] for r in linhas}
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.8 / len(MODELOS)
    for k, (m, rot, _) in enumerate(MODELOS):
        f1 = {int(r["classe"]): float(r["F1"]) for r in linhas
              if r["modelo"] == m and r["agrupamento"] == "completa" and r["orto"] == "TOTAL"}
        xs = np.arange(len(ordem)) + (k - (len(MODELOS) - 1) / 2) * w
        ax.bar(xs, [f1.get(c, 0) for c in ordem], w, label=rot, color=CORES_MOD.get(rot), ec="white", lw=0.3)
    sup = {int(r["classe"]): int(r["suporte_px"]) for r in linhas
           if r["modelo"] == MODELOS[0][0] and r["agrupamento"] == "completa" and r["orto"] == "TOTAL"}
    tot = sum(sup.values())
    ax.set_xticks(np.arange(len(ordem)))
    ax.set_xticklabels([CLASSES[c].replace(" ", "\n", 1) + f"\n({100 * sup[c] / tot:.1f} %)".replace(".", ",")
                        for c in ordem], fontsize=8)
    ax.text(-0.01, 1.02, "F1", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_xlabel("Classe (% da área de referência no teste)")
    gravar(fig, "fig08_f1_classes.png")


def fig09():
    crit = criterio_minimo([1, 2, 3])
    g, (l0, c0, n) = escolher(9, crit)
    rgb = g.rgb(l0, c0, n)
    ref = g.ref()[l0:l0 + n, c0:c0 + n]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.0))
    axs = axs.ravel()
    axs[0].imshow(rgb)
    eixo(axs[0], "Ortofotografia")
    mostrar_classes(axs[1], ref, "Referência")
    for k, (m, rot, mapa) in enumerate(MODELOS):
        p = g.classificacao(m, mapa)[l0:l0 + n, c0:c0 + n]
        mostrar_classes(axs[2 + k], p, rot)
    legenda_classes(fig, y=-0.03)
    gravar(fig, "fig09_modelos.png")


def fig10():
    crit = criterio_diversidade()
    g, (l0, c0, n) = escolher(10, crit)
    rgb = g.rgb(l0, c0, n)
    ref = g.ref()[l0:l0 + n, c0:c0 + n]
    val = g.valido()[l0:l0 + n, c0:c0 + n]
    ens = g.classificacao(ENSEMBLE[0])[l0:l0 + n, c0:c0 + n]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    mostrar_classes(axs[0], ref, "(a) Referência")
    mostrar_classes(axs[1], ens, "(b) Ensemble")
    axs[2].imshow(cinzento(rgb))
    axs[2].imshow(mapa_erros(ref, ens, val), alpha=0.65, interpolation="nearest")
    eixo(axs[2], f"(c) Erros (exatidão {100 * np.mean(ref[val] == ens[val]):.0f} %)".replace(".", ","))
    legenda_classes(fig, y=-0.10)
    legenda_erros(fig, y=-0.18)
    gravar(fig, "fig10_ensemble_erros.png")


def fig11():
    linhas = [r for r in ler_csv("concordancia_ensemble.csv") if r["orto"] == "TOTAL"]
    linhas.sort(key=lambda r: int(r["n_modelos_concordam"]))
    fig = plt.figure(figsize=(7.2, 3.6))
    Y_TIT = 0.95                                            # títulos (a) e (b) à mesma altura
    ax_b = fig.add_axes([0.63, 0.20, 0.29, 0.60])
    niv = [int(r["n_modelos_concordam"]) for r in linhas]
    pct = [float(r["pct_pixeis"]) for r in linhas]
    oa = [float(r["OA_ens_maioria"]) for r in linhas]
    ax_b.bar(niv, pct, color=[CORES_CONC[v] for v in niv], ec="0.3", lw=0.4)
    ax_b.set_xlabel("Modelos de acordo")
    ax_b.set_xticks(niv)
    ax_b.set_ylim(0, 100)
    ax2 = ax_b.twinx()
    ax2.plot(niv, oa, "o-", color="black", lw=1, ms=4)
    for x, v in zip(niv, oa):
        ax2.text(x, v + 0.05, f"{v:.2f}".replace(".", ","), ha="center", fontsize=7)
    ax2.set_ylim(0, 1.1)
    # unidades dos eixos na horizontal, por cima de cada eixo
    ax_b.text(0.0, 1.03, "% dos píxeis\n(barras)", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7)
    ax_b.text(1.0, 1.03, "Exatidão global\n(linha)", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7)
    fig.text(0.775, Y_TIT, "(b) Total das 3 ortofotografias", ha="center", va="top", fontsize=9)
    ax_a = fig.add_axes([0.02, 0.17, 0.52, 0.66])
    try:
        g = grelha(ORTO_CONCORDANCIA)
        conc = g.concordancia()
        msk = g.mascara()
        f = max(conc.shape[1] // 1400, 1)                   # reduz para a figura
        conc, msk = conc[::f, ::f], msk[::f, ::f]
        cm = ListedColormap(["white"] + [CORES_CONC[v] for v in (1, 2, 3, 4)])
        ax_a.imshow(np.where(msk, conc, 0), cmap=cm, vmin=-0.5, vmax=4.5, interpolation="nearest")
        eixo(ax_a)
        fig.text(0.28, Y_TIT, f"(a) Concordância na {g.orto}", ha="center", va="top", fontsize=9)
    except Exception as e:
        print(f"   figura 11 (a) não gerada: {e}")
        ax_a.axis("off")
    h = [Patch(fc=CORES_CONC[v], ec="0.4", label=f"{v} de 4") for v in (1, 2, 3, 4)]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.28, 0.0),
               title="Modelos de acordo", fontsize=7, title_fontsize=7)
    gravar(fig, "fig11_concordancia.png")


def fig12():
    paineis = []
    for titulo, cr, cp, lado in CONFUSOES:
        melhor = None
        for o in ORTOS_TESTE:
            g = grelha(o)
            n = int(round(lado / g.cs))
            ref, val = g.ref(), g.valido()
            ens = g.classificacao(ENSEMBLE[0])
            if cr is None:
                # erros junto aos limites da referência
                lim = np.zeros(ref.shape, bool)
                lim[:, 1:] |= ref[:, 1:] != ref[:, :-1]
                lim[1:, :] |= ref[1:, :] != ref[:-1, :]
                from scipy.ndimage import binary_dilation
                score = binary_dilation(lim, iterations=6) & val & (ref != ens)
            else:
                score = val & (ref == cr) & (ens == cp)
            pos, v = melhor_janela(score, g.mascara(), n)
            if pos and (melhor is None or v > melhor[0]):
                melhor = (v, g, pos, n)
        if melhor is None:
            print(f"   figura 12: sem exemplo para '{titulo}'")
            continue
        v, g, (l0, c0), n = melhor
        cx, cy = g.centro(l0, c0, n)
        print(f"   figura 12 {titulo[:3]}: {g.orto}, centro ({cx:.0f}, {cy:.0f})")
        paineis.append((titulo, g, l0, c0, n))
    fig, axs = plt.subplots(len(paineis), 3, figsize=(6.6, 2.45 * len(paineis)),
                            gridspec_kw={"hspace": 0.38, "wspace": 0.05})
    axs = np.atleast_2d(axs)
    for k, (titulo, g, l0, c0, n) in enumerate(paineis):
        rgb = g.rgb(l0, c0, n)
        ref = g.ref()[l0:l0 + n, c0:c0 + n]
        ens = g.classificacao(ENSEMBLE[0])[l0:l0 + n, c0:c0 + n]
        axs[k, 0].imshow(rgb)
        eixo(axs[k, 0], "Ortofotografia")
        axs[k, 0].annotate(titulo, xy=(0, 1.16), xycoords="axes fraction", fontsize=8.5, fontweight="bold")
        mostrar_classes(axs[k, 1], ref, "Referência")
        mostrar_classes(axs[k, 2], ens, "Ensemble")
    legenda_classes(fig, y=-0.02)
    gravar(fig, "fig12_confusoes.png")


def fig13():
    sam = MODELOS[0]

    def crit(g, n):
        p = g.classificacao(sam[0], sam[2])
        pos, v = melhor_janela(g.valido() & (p == 8), g.mascara(), n)
        return (pos[0], pos[1], v) if pos else (None, None, -1)
    g, (l0, c0, n) = escolher(13, crit)
    rgb = g.rgb(l0, c0, n)
    ref = g.ref()[l0:l0 + n, c0:c0 + n]
    p = g.classificacao(sam[0], sam[2])[l0:l0 + n, c0:c0 + n]
    val = g.valido()[l0:l0 + n, c0:c0 + n]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    axs[0].imshow(rgb)
    eixo(axs[0], "(a) Ortofotografia")
    mostrar_classes(axs[1], ref, "(b) Referência")
    axs[2].imshow(cinzento(rgb))
    sobre = np.zeros(p.shape + (4,), np.float32)
    sobre[(ref == 8)] = (*matplotlib.colors.to_rgb(CORES[8]), 0.75)
    sobre[val & (p == 8)] = (*matplotlib.colors.to_rgb("#E00000"), 0.9)
    axs[2].imshow(sobre, interpolation="nearest")
    eixo(axs[2], "(c) SAMLoRA: previsões de Ignorar")
    fig.legend(handles=[Patch(fc=CORES[8], label="Ignorar na referência (vias e construções)"),
                        Patch(fc="#E00000", label="Píxeis avaliados previstos como Ignorar pelo SAMLoRA")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    gravar(fig, "fig13_samlora_ignorar.png")


FIGURAS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08,
           9: fig09, 10: fig10, 11: fig11, 12: fig12, 13: fig13}


def main():
    pedidas = [int(a) for a in sys.argv[1:] if a.isdigit()] or sorted(FIGURAS)
    print(f"Figuras pedidas: {pedidas} | saída: {PASTA_FIGURAS}")
    falhas = []
    for k in pedidas:
        print(f"Figura {k}...", flush=True)
        try:
            FIGURAS[k]()
        except Exception as e:
            falhas.append(k)
            print(f"   ERRO na figura {k}: {e}")
            traceback.print_exc()
    print("Terminado." + (f" Figuras com erro: {falhas}" if falhas else " Todas as figuras geradas."))


if __name__ == "__main__":
    main()