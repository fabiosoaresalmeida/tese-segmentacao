#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
01b_Prepara_ortomosaico_178_05m.py

SCRIPT ESPECÍFICO DA FOLHA 178 (Viseu, ortofotos de 2018).

Porque existe: ao contrário das outras folhas (126, 113, 235), as ortofotos da
178 vêm com 1 m de resolução e com 5 m de margem para fora da folha (cada tile
sobrepõe-se 10 m ao vizinho). O 01_Cria_ortomosaico.py junta-as tal como vêm,
o que dá um mosaico de 1 m com 16 010 x 10 010 píxeis e extensão
215 995-232 005 / 409 995-420 005. O sistema de coordenadas também vem sem nome
("unnamed"), embora os parâmetros sejam os do WGS84 Militares IGeoE da 126.

Os modelos foram treinados com píxeis de 0,5 m (folha 126), por isso este script
prepara um ortomosaico da 178 na mesma escala e na mesma grelha das outras folhas:
  1. Recorta o mosaico de 1 m aos limites exatos da folha 178
     (X 216 000-232 000, Y 410 000-420 000).
  2. Reamostra para 0,5 m (bilinear por defeito). Não acrescenta detalhe: põe os
     objetos com o mesmo número de píxeis que tinham nos treinos.
  3. Dá ao sistema de coordenadas o nome do da 126, só se os parâmetros forem
     exatamente iguais (não há reprojeção). Se forem diferentes, imprime as
     diferenças e mantém o sistema da 178.
  4. Verifica: grelha 32 000 x 20 000 px a 0,5 m, extensão, bandas, tipo de píxel,
     sistema, e compara com o mosaico de 1 m em janelas aleatórias (média de 2 x 2
     píxeis de 0,5 m contra o píxel de 1 m).

Entrada:  178\Ortomosaico\178.tif       (01_Cria_ortomosaico.py, 3 bandas RGB, 1 m)
Saída:    178\Ortomosaico\178_05m.tif   (3 bandas RGB, 0,5 m, recortado à folha)
A seguir: 04c_Adiciona_nDSM_DGT.py com "orto" = 178_05m.tif.

Não serve para outras folhas sem rever os limites e a resolução no CONFIG.

Configuração: alterar apenas o bloco CONFIG abaixo.
Correr com o Python do ArcGIS Pro:  python 01b_Prepara_ortomosaico_178_05m.py
"""
import os
import random

import arcpy
import numpy as np

# ======================================================================
#  CONFIGURAÇÃO — alterar só aqui (use r"..." nos caminhos)
# ======================================================================
CONFIG = {
    # mosaico de 1 m criado pelo 01_Cria_ortomosaico.py
    "orto_1m": r"D:\Users\Cap_Almeida\Projeto\178\Ortomosaico\178.tif",

    # ortomosaico de saída (0,5 m, recortado à folha)
    "saida": r"D:\Users\Cap_Almeida\Projeto\178\Ortomosaico\178_05m.tif",

    # limites da folha 178 no sistema WGS84 Militares IGeoE (XMin, YMin, XMax, YMax)
    "limites_folha": (216000.0, 410000.0, 232000.0, 420000.0),

    # célula de saída (m) - a dos treinos (folha 126)
    "celula": 0.5,

    # método de reamostragem: "BILINEAR" (suave) ou "CUBIC" (mais nítido)
    "metodo": "BILINEAR",

    # ortomosaico da 126, só para copiar o nome do sistema de coordenadas
    # (None = manter o sistema tal como está)
    "sr_referencia": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif",

    # janelas aleatórias para comparar com o mosaico de 1 m
    "n_janelas_verificacao": 20,

    # apagar o recorte intermédio de 1 m no fim (só se a verificação der OK)
    "apagar_intermedios": True,

    "substituir": True,
}


def params_sr(sr):
    """Parâmetros que definem o sistema de referência (ignora o nome)."""
    return (sr.GCS.datumName if sr.GCS else None, sr.projectionName,
            round(sr.centralMeridian, 6), round(sr.latitudeOfOrigin, 6),
            round(sr.falseEasting, 3), round(sr.falseNorthing, 3),
            round(sr.scaleFactor, 8), sr.linearUnitName)


def comparar_janelas(orto_1m, saida, limites, n, celula_1m):
    """Compara a saída (0,5 m) com o mosaico de 1 m em janelas aleatórias de 200 m.
    Em cada janela, a média de cada bloco de 2 x 2 píxeis de 0,5 m é comparada com o
    píxel de 1 m na mesma posição e também deslocado 1 píxel em cada direção.
    Se não houver desvio de posição, a diferença mínima está sempre no deslocamento (0, 0).
    Devolve (diferença média, n.º de janelas alinhadas, n.º de janelas)."""
    x0, y0, x1, y1 = limites
    lado_m = 200
    fator = int(round(celula_1m / CONFIG["celula"]))
    n1, n05 = int(lado_m / celula_1m), int(lado_m / CONFIG["celula"])
    random.seed(1)
    difs, alinhadas, usadas = [], 0, 0
    for _ in range(n):
        xi = x0 + random.randint(0, int((x1 - x0 - lado_m) / celula_1m)) * celula_1m
        yi = y0 + random.randint(0, int((y1 - y0 - lado_m) / celula_1m)) * celula_1m
        canto = arcpy.Point(xi, yi)
        a = arcpy.RasterToNumPyArray(orto_1m, canto, n1, n1).astype(np.float64)
        b = arcpy.RasterToNumPyArray(saida, canto, n05, n05).astype(np.float64)
        if a.ndim == 2:
            a, b = a[None], b[None]
        bb, h, w = b.shape
        b2 = b.reshape(bb, h // fator, fator, w // fator, fator).mean(axis=(2, 4))
        if a.std() < 1:                      # janela uniforme (ex.: água): não informa
            continue
        usadas += 1
        ref = b2[:, 2:-2, 2:-2]
        resultados = {}
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                resultados[(dy, dx)] = np.abs(
                    ref - a[:, 2 + dy:n1 - 2 + dy, 2 + dx:n1 - 2 + dx]).mean()
        difs.append(resultados[(0, 0)])
        if min(resultados, key=resultados.get) == (0, 0):
            alinhadas += 1
    return (float(np.mean(difs)) if difs else float("nan")), alinhadas, usadas


def main():
    cfg = CONFIG
    orto = cfg["orto_1m"]
    saida = cfg["saida"]
    x0, y0, x1, y1 = cfg["limites_folha"]
    cel = float(cfg["celula"])

    if not arcpy.Exists(orto):
        raise SystemExit(f"O mosaico de 1 m não existe: {orto}")
    arcpy.env.overwriteOutput = bool(cfg["substituir"])
    arcpy.env.parallelProcessingFactor = "100%"
    pasta = os.path.dirname(saida)
    os.makedirs(pasta, exist_ok=True)

    r = arcpy.Raster(orto)
    e = r.extent
    sr = r.spatialReference
    print(f"Mosaico de entrada: {orto}")
    print(f"  {r.bandCount} bandas, {r.pixelType}, célula {r.meanCellWidth} m, "
          f"{r.width} x {r.height} px, sistema '{sr.name}'")
    print(f"  extensão {e.XMin:.0f} {e.YMin:.0f} {e.XMax:.0f} {e.YMax:.0f}")

    if r.pixelType != "U8":
        raise SystemExit("Esperava 8 bits (U8).")
    if not (e.XMin <= x0 and e.YMin <= y0 and e.XMax >= x1 and e.YMax >= y1):
        raise SystemExit("O mosaico não cobre os limites da folha indicados no CONFIG.")
    # os limites têm de cair em linhas da grelha de 1 m, para o recorte não reamostrar
    c1 = r.meanCellWidth
    for v, o in ((x0, e.XMin), (x1, e.XMin), (y0, e.YMin), (y1, e.YMin)):
        if abs(((v - o) / c1) - round((v - o) / c1)) > 1e-6:
            raise SystemExit("Os limites da folha não coincidem com a grelha do mosaico.")

    # sistema de referência: mesmo sistema da 126, só com outro nome?
    sr_final = sr
    if cfg["sr_referencia"]:
        if not arcpy.Exists(cfg["sr_referencia"]):
            print(f"  AVISO: não encontrei {cfg['sr_referencia']} - o sistema fica com o nome atual.")
        else:
            sr_ref = arcpy.Describe(cfg["sr_referencia"]).spatialReference
            if params_sr(sr_ref) != params_sr(sr):
                # Não pára: mostra as diferenças e mantém o sistema da própria 178.
                # (Visto na 178: o "unnamed" tem o ponto central da Melriça com todas as
                # casas decimais, o 90032629 da 126 tem-no arredondado a 5 casas.)
                print(f"  O sistema da 178 NÃO tem exatamente os parâmetros do da 126:")
                nomes = ("datum", "projeção", "meridiano central", "latitude de origem",
                         "falso E", "falso N", "fator de escala", "unidade")
                for nome, a_, b_ in zip(nomes, params_sr(sr), params_sr(sr_ref)):
                    marca = "" if a_ == b_ else "   <- diferente"
                    print(f"    {nome:<19} 178: {a_!s:<22} 126: {b_!s:<22}{marca}")
                print("  -> o sistema da 178 fica como está (não se copia o nome da 126).")
            else:
                sr_final = sr_ref
                print(f"  sistema com os mesmos parâmetros da 126 -> vai ficar com o nome '{sr_ref.name}'")

    recorte = os.path.join(pasta, "178_1m_recorte_tmp.tif")
    limites_txt = f"{x0} {y0} {x1} {y1}"

    # 1. recorte aos limites da folha (sem reamostrar: os limites estão na grelha de 1 m)
    print(f"\n1. A recortar aos limites da folha ({limites_txt})...")
    arcpy.management.Clip(orto, limites_txt, recorte, "#", "#", "NONE", "NO_MAINTAIN_EXTENT")

    # 2. reamostragem para 0,5 m, na grelha que começa nos limites da folha
    print(f"2. A reamostrar para {cel} m ({cfg['metodo']})...")
    with arcpy.EnvManager(extent=limites_txt, snapRaster=None, cellSize=cel):
        arcpy.management.Resample(recorte, saida, f"{cel} {cel}", cfg["metodo"])

    # 3. nome do sistema de coordenadas
    if sr_final is not sr:
        print(f"3. A dar ao sistema o nome '{sr_final.name}'...")
        arcpy.management.DefineProjection(saida, sr_final)
    else:
        print("3. Sistema de coordenadas mantido.")

    # 4. verificação
    b = arcpy.Raster(saida)
    eb = b.extent
    ok = lambda c: "OK" if c else "FALHA"
    nx, ny = int(round((x1 - x0) / cel)), int(round((y1 - y0) / cel))
    c_ext = all(abs(a_ - b_) < 1e-6 for a_, b_ in
                zip((eb.XMin, eb.YMin, eb.XMax, eb.YMax), (x0, y0, x1, y1)))
    c_dim = b.width == nx and b.height == ny
    c_cel = abs(b.meanCellWidth - cel) < 1e-9 and abs(b.meanCellHeight - cel) < 1e-9
    c_band = b.bandCount == r.bandCount
    c_tipo = b.pixelType == "U8"
    c_sr = params_sr(b.spatialReference) == params_sr(sr)
    print("\n" + "=" * 60 + "\nVERIFICAÇÃO\n" + "=" * 60)
    print(f"Saída: {saida}")
    print(f"Extensão: {eb.XMin:.1f} {eb.YMin:.1f} {eb.XMax:.1f} {eb.YMax:.1f} [{ok(c_ext)}]")
    print(f"Dimensões: {b.width} x {b.height} px (esperado {nx} x {ny}) [{ok(c_dim)}]")
    print(f"Célula: {b.meanCellWidth} x {b.meanCellHeight} m [{ok(c_cel)}]")
    print(f"Bandas: {b.bandCount} (esperado {r.bandCount}) [{ok(c_band)}]")
    print(f"Tipo de píxel: {b.pixelType} [{ok(c_tipo)}]")
    print(f"Sistema: '{b.spatialReference.name}' (parâmetros iguais aos de entrada) [{ok(c_sr)}]")

    media, alinhadas, usadas = comparar_janelas(orto, saida, (x0, y0, x1, y1),
                                                 int(cfg["n_janelas_verificacao"]), c1)
    c_val = usadas > 0 and alinhadas == usadas
    print(f"Comparação com o mosaico de 1 m: {alinhadas}/{usadas} janelas de 200 m sem desvio "
          f"de posição [{ok(c_val)}]; diferença média {media:.2f} ND")
    print("  (alguns ND de diferença são normais: a interpolação suaviza as arestas)")

    tudo_ok = all((c_ext, c_dim, c_cel, c_band, c_tipo, c_sr, c_val))
    if cfg["apagar_intermedios"] and tudo_ok:
        arcpy.management.Delete(recorte)
        print(f"\nApagado o intermédio: {os.path.basename(recorte)}")
    elif not tudo_ok:
        print(f"\nVerificação com FALHA: o intermédio fica para análise ({recorte}).")

    print(f"\nConcluído: {saida}")
    print('A seguir: 04c_Adiciona_nDSM_DGT.py com "orto" = este ficheiro.')


if __name__ == "__main__":
    main()
