# -*- coding: utf-8 -*-
"""
02_Verifica_ortomosaico.py

Verificação do ortomosaico de uma folha da série M888.

Parte 1 - Confirma as propriedades do mosaico (dimensões, número de bandas,
          tipo de píxel, resolução, extensão e sistema de referência).
          Se os tiles não tiverem sistema (ex.: folha 289), o sistema do mosaico
          é o atribuído no 01 e aparece como AVISO, não como FALHA.
          Os valores esperados são calculados AUTOMATICAMENTE a partir dos
          próprios tiles: a extensão esperada é a união das extensões dos tiles.
Parte 2 - Calcula, sobre o mosaico COMPLETO, as estatísticas da banda 4
          (valores distintos, média, correlação com R, G e B) e a distribuição
          do NDVI (percentis 5/50/95 e fração > limiar).

A folha é detetada pelo nome da pasta dos tiles (ex.: "113_Ortofotos" -> 113)
e o mosaico é procurado em <pasta_projeto>\\<folha>\\<subpasta_saida>\\<folha>.tif,
a mesma regra usada pelo 01_Cria_ortomosaico.py.

O mosaico é processado em blocos para não esgotar a memória.
Píxeis com as 4 bandas a 0 são tratados como NoData e excluídos.

Configuração: alterar apenas o bloco CONFIG abaixo.
Correr com o Python do ArcGIS Pro:  python 02_Verifica_ortomosaico.py
"""
import os
import re

import numpy as np
import arcpy

# ======================================================================
#  CONFIGURAÇÃO — alterar só aqui (use r"..." nos caminhos)
#  Deve coincidir com a configuração do 01_Cria_ortomosaico.py
# ======================================================================
CONFIG = {
    # pasta com os tiles da folha (o número da folha é lido do nome desta pasta)
    "pasta_tifs": r"D:\Users\Cap_Almeida\Projeto\M888_Ortos\289_Ortofotos",

    # pasta do projeto; o mosaico está em <pasta_projeto>\<folha>\<subpasta_saida>\<folha>.tif
    "pasta_projeto": r"D:\Users\Cap_Almeida\Projeto",
    "subpasta_saida": "Ortomosaico",

    # número da folha: None = detetar automaticamente pelo nome da pasta dos tiles
    "folha": None,

    # caminho do mosaico: None = construir pela regra acima
    "mosaico": None,
}

# ------------------------------------------------------------ parâmetros
BLOCO = 2000         # lado de cada bloco, em píxeis
LIMIAR_NDVI = 0.3
N_BINS = 2000        # histograma do NDVI entre -1 e 1 (passo 0,001)
BANDA_R = 1          # banda do vermelho (1 = primeira)
BANDA_NIR = 4        # banda do infravermelho próximo


# ======================================================================
def estado(cond):
    return "OK" if cond else "FALHA"


def detetar_folha(pasta_tifs):
    """Número da folha a partir do nome da pasta: '113_Ortofotos' -> '113'."""
    nome = os.path.basename(os.path.normpath(pasta_tifs))
    m = re.match(r"^(\d+)", nome)
    if not m:
        raise SystemExit(f"Não consegui detetar o número da folha no nome da pasta '{nome}'. "
                         "Indique-o em CONFIG['folha'].")
    return m.group(1)


def sistema_desconhecido(sr):
    return sr is None or sr.name in ("", "Unknown") or getattr(sr, "type", "") == "Unknown"


def params_sr(sr):
    """Parâmetros que definem o sistema de referência (ignora nome e tolerâncias).
    Sistema não definido (Unknown) -> ("Unknown",)."""
    if sistema_desconhecido(sr):
        return ("Unknown",)
    return (sr.GCS.datumName if sr.GCS else None, sr.projectionName,
            round(sr.centralMeridian, 6), round(sr.latitudeOfOrigin, 6),
            round(sr.falseEasting, 3), round(sr.falseNorthing, 3),
            round(sr.scaleFactor, 8), sr.linearUnitName)


def esperado_dos_tiles(pasta_tifs):
    """Valores esperados do mosaico, calculados a partir dos tiles."""
    tifs = sorted(os.path.join(pasta_tifs, f) for f in os.listdir(pasta_tifs)
                  if f.lower().endswith(".tif"))
    if not tifs:
        raise SystemExit(f"Nenhum .tif encontrado em {pasta_tifs}")
    r0 = arcpy.Raster(tifs[0])
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    for f in tifs:
        e = arcpy.Raster(f).extent
        xmin, ymin = min(xmin, e.XMin), min(ymin, e.YMin)
        xmax, ymax = max(xmax, e.XMax), max(ymax, e.YMax)
    cel = r0.meanCellWidth
    return {
        "n_tiles": len(tifs),
        "bandas": r0.bandCount,
        "tipo": r0.pixelType,
        "celula": cel,
        "extensao": (xmin, ymin, xmax, ymax),
        "largura": int(round((xmax - xmin) / cel)),
        "altura": int(round((ymax - ymin) / cel)),
        "sr": r0.spatialReference,
    }


def percentil_hist(hist, bordas, p):
    acum = np.cumsum(hist)
    i = int(np.searchsorted(acum, p / 100.0 * acum[-1]))
    i = min(i, len(hist) - 1)
    return (bordas[i] + bordas[i + 1]) / 2


# ======================================================================
def parte1(mosaico, esp):
    r = arcpy.Raster(mosaico)
    e = r.extent
    extensao = (e.XMin, e.YMin, e.XMax, e.YMax)
    tol = esp["celula"] / 2

    print("=" * 60)
    print("PARTE 1 - PROPRIEDADES DO MOSAICO")
    print("=" * 60)
    print(f"(valores esperados calculados a partir de {esp['n_tiles']} tiles)")
    print(f"Dimensões: {r.width} x {r.height} píxeis "
          f"(esperado {esp['largura']} x {esp['altura']}) "
          f"[{estado(r.width == esp['largura'] and r.height == esp['altura'])}]")
    print(f"Bandas: {r.bandCount} (esperado {esp['bandas']}) "
          f"[{estado(r.bandCount == esp['bandas'])}]")
    print(f"Tipo de píxel: {r.pixelType} (esperado {esp['tipo']}) "
          f"[{estado(r.pixelType == esp['tipo'])}]")
    print(f"Resolução: {r.meanCellWidth} x {r.meanCellHeight} m "
          f"[{estado(abs(r.meanCellWidth - esp['celula']) < 1e-9 and abs(r.meanCellHeight - esp['celula']) < 1e-9)}]")
    print(f"Extensão: {extensao}")
    print(f"  esperada: {esp['extensao']} "
          f"[{estado(all(abs(a - b) < tol for a, b in zip(extensao, esp['extensao'])))}]")
    if sistema_desconhecido(esp["sr"]) and not sistema_desconhecido(r.spatialReference):
        # ex.: folha 289 - tiles sem sistema; o 01 atribuiu-o ao mosaico
        # (CONFIG["sistema_se_desconhecido"]), por isso não há com que comparar
        print(f"Sistema de referência: {r.spatialReference.name} "
              f"[AVISO: os tiles não têm sistema; foi atribuído ao mosaico no 01]")
    else:
        print(f"Sistema de referência: {r.spatialReference.name} "
              f"[{estado(params_sr(r.spatialReference) == params_sr(esp['sr']))}]")
    print(f"Área: {(e.XMax - e.XMin) / 1000:.1f} x {(e.YMax - e.YMin) / 1000:.1f} km "
          f"= {(e.XMax - e.XMin) * (e.YMax - e.YMin) / 1e6:.1f} km²")
    return r


def parte2(mosaico, r):
    print()
    print("=" * 60)
    print("PARTE 2 - BANDA 4 E NDVI (mosaico completo, por blocos)")
    print("=" * 60)
    if r.bandCount < max(BANDA_R, BANDA_NIR):
        print(f"O mosaico tem {r.bandCount} bandas: sem banda NIR, Parte 2 ignorada.")
        return

    e = r.extent
    cell = r.meanCellWidth
    n_linhas, n_colunas = r.height, r.width
    iR, iN = BANDA_R - 1, BANDA_NIR - 1
    outras = [i for i in range(3) if i != iN]          # bandas comparadas com a NIR

    contagem_b4 = np.zeros(256, dtype=np.int64)
    n_validos = n_nodata = 0
    soma = np.zeros(r.bandCount, dtype=np.float64)
    soma_q = np.zeros(r.bandCount, dtype=np.float64)
    soma_cruz = np.zeros(r.bandCount, dtype=np.float64)
    hist_ndvi = np.zeros(N_BINS, dtype=np.int64)
    bins = np.linspace(-1.0, 1.0, N_BINS + 1)
    n_ndvi = n_acima = 0

    total = ((n_linhas + BLOCO - 1) // BLOCO) * ((n_colunas + BLOCO - 1) // BLOCO)
    atual = 0
    for lin0 in range(0, n_linhas, BLOCO):
        nl = min(BLOCO, n_linhas - lin0)
        for col0 in range(0, n_colunas, BLOCO):
            nc = min(BLOCO, n_colunas - col0)
            atual += 1
            x = e.XMin + col0 * cell                     # canto inferior esquerdo
            y = e.YMax - (lin0 + nl) * cell
            arr = arcpy.RasterToNumPyArray(mosaico, arcpy.Point(x, y), nc, nl,
                                           nodata_to_value=0)
            valido = np.any(arr != 0, axis=0)
            n_nodata += int((~valido).sum())
            if not valido.any():
                continue
            b = arr[:, valido].astype(np.float64)
            n_validos += b.shape[1]
            if arr.dtype == np.uint8:
                contagem_b4 += np.bincount(arr[iN][valido], minlength=256)
            soma += b.sum(axis=1)
            soma_q += (b * b).sum(axis=1)
            soma_cruz += (b * b[iN]).sum(axis=1)

            red, nir = b[iR], b[iN]
            den = nir + red
            ok = den > 0
            ndvi = (nir[ok] - red[ok]) / den[ok]
            hist_ndvi += np.histogram(ndvi, bins=bins)[0]
            n_ndvi += ndvi.size
            n_acima += int((ndvi > LIMIAR_NDVI).sum())
        print(f"  processados {atual}/{total} blocos")

    if n_validos == 0 or n_ndvi == 0:
        print("Sem píxeis válidos.")
        return
    media = soma / n_validos
    var = soma_q / n_validos - media ** 2
    cov = soma_cruz / n_validos - media * media[iN]
    corr = cov / np.sqrt(var * var[iN])
    p5, p50, p95 = (percentil_hist(hist_ndvi, bins, p) for p in (5, 50, 95))
    nomes = {0: "R", 1: "G", 2: "B"}

    print()
    print(f"Píxeis válidos: {n_validos:,}   NoData (todas as bandas a 0): {n_nodata:,} "
          f"({n_nodata / (n_validos + n_nodata) * 100:.3f} %)")
    print()
    print(f"Banda {BANDA_NIR}")
    if arr.dtype == np.uint8:
        print(f"  Valores distintos: {int((contagem_b4 > 0).sum())}")
    print(f"  Média: {media[iN]:.1f}")
    for i in outras:
        print(f"  Correlação com {nomes[i]}: {corr[i]:.3f}")
    print()
    print(f"NDVI (banda {BANDA_R} = vermelho, banda {BANDA_NIR} = NIR)")
    print(f"  Percentis 5 / 50 / 95: {p5:.2f} / {p50:.2f} / {p95:.2f}")
    print(f"  Fração de píxeis com NDVI > {LIMIAR_NDVI}: {n_acima / n_ndvi * 100:.1f} %")
    print(f"  (píxeis com R + NIR = 0 excluídos: {n_validos - n_ndvi:,})")


def main():
    cfg = CONFIG
    if not os.path.isdir(cfg["pasta_tifs"]):
        raise SystemExit(f"A pasta dos tiles não existe: {cfg['pasta_tifs']}")
    folha = str(cfg["folha"]) if cfg["folha"] else detetar_folha(cfg["pasta_tifs"])
    mosaico = cfg["mosaico"] or os.path.join(cfg["pasta_projeto"], folha,
                                             cfg["subpasta_saida"], f"{folha}.tif")
    print(f"Folha: {folha}")
    print(f"Mosaico: {mosaico}\n")
    if not arcpy.Exists(mosaico):
        raise SystemExit(f"O mosaico não existe: {mosaico}\n"
                         "Corra primeiro o 01_Cria_ortomosaico.py com a mesma configuração.")
    esp = esperado_dos_tiles(cfg["pasta_tifs"])
    r = parte1(mosaico, esp)
    parte2(mosaico, r)


if __name__ == "__main__":
    main()