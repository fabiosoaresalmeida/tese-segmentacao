#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
04c_Adiciona_nDSM_DGT.py

Calcula o nDSM (MDS - MDT, LiDAR DGT 2025, 50 cm) para a área do ortomosaico de
uma folha M888 e acrescenta-o como ÚLTIMA banda do ortomosaico (01_Cria_ortomosaico.py).
Serve para qualquer folha e qualquer número de bandas do ortomosaico:
  - ortomosaico RGBI (4 bandas) -> R, G, B, NIR, nDSM  (como a fase C da 126)
  - ortomosaico RGB  (3 bandas) -> R, G, B, nDSM       (como a fase E da 126)

Segue a MESMA codificação usada na folha 126 (126_nDSM_5bandas_v2.tif / 126_RGB_nDSM.tif), para os
modelos da fase nDSM poderem ser aplicados sem diferenças de escala:
  - nDSM em metros limitado a [0, 40] m;
  - reamostragem bilinear para a grelha exata do ortomosaico (0,5 m);
  - ND = round(nDSM / 40 x 255), 8 bits sem sinal;
  - NoData tratado como na 126 (CopyRaster com nodata_value="").

Entradas da DGT (tal como saem do descarregamento):
  OUTPUT_FOLDER\MDS-50cm.vrt  + pasta MDS-50cm\ com os tifs (em ETRS89/PT-TM06)
  OUTPUT_FOLDER\MDT-50cm.vrt  + pasta MDT-50cm\ com os tifs
O MDS e o MDT passam das margens do ortomosaico: o script só usa a área do
ortomosaico (+ margem), não processa os 374 tifs inteiros.
Se o ArcGIS não conseguir ler o .vrt, usa os tifs da pasta que tocam na área.

Passos:
  0. Se o ortomosaico tiver 4 bandas, confirma que a 4.ª é infravermelho próximo
     (e não um canal alfa ou uma banda repetida), numa amostra de janelas.
  1. Área de trabalho = extensão do ortomosaico, passada para ETRS89, + margem.
  2. nDSM = MDS - MDT nessa área (em ETRS89, float, metros).
  3. Reprojeção para o sistema do ortomosaico, seja ele qual for (ex.: WGS84
     Militares IGeoE nas folhas 126/113, Datum Lisboa / Portuguese National Grid
     na 235). A transformação é a do CONFIG se servir para esse par de sistemas;
     senão, a primeira da lista que o ArcGIS propõe (a de defeito).
  4. Limite [0, 40] m, realinhamento bilinear à grelha do ortomosaico, 0-255.
  5. Bandas do ortomosaico + nDSM -> ficheiro final (3+1 ou 4+1 bandas).
  6. Verificação.
  7. Apaga os ficheiros intermédios (se CONFIG["apagar_intermedios"] = True).

Configuração: alterar apenas o bloco CONFIG abaixo.
Correr com o Python do ArcGIS Pro:  python 04c_Adiciona_nDSM_DGT.py
"""
import glob
import os
import random

import numpy as np

import arcpy
from arcpy.sa import Raster, Int, Con

# ======================================================================
#  CONFIGURAÇÃO — alterar só aqui (use r"..." nos caminhos)
# ======================================================================
CONFIG = {
    # ortomosaico criado pelo 01_Cria_ortomosaico.py (3 bandas RGB ou 4 bandas RGBI)
    "orto": r"D:\Users\Cap_Almeida\Projeto\235\Ortomosaico\235.tif",

    # pasta de descarregamento da DGT (com MDS-50cm.vrt, MDT-50cm.vrt e as pastas)
    "pasta_dgt": r"D:\Users\Cap_Almeida\Projeto\Cartograma\235_ortos_dgt",
    "mds": "MDS-50cm",      # nome do .vrt / da pasta do MDS
    "mdt": "MDT-50cm",      # nome do .vrt / da pasta do MDT

    # sistema dos dados da DGT (ETRS89 / PT-TM06 = EPSG 3763)
    "epsg_dgt": 3763,
    # transformação ETRS89 -> sistema do ortomosaico.
    # "ETRS_1989_To_WGS_1984" é a usada nas folhas em WGS84 Militares IGeoE (126, 113).
    # Se não servir para o sistema do ortomosaico (ex.: Datum Lisboa), o script usa
    # a primeira da lista do ArcGIS e imprime a lista; para forçar outra (ex.: uma
    # NTv2), escreva aqui o nome exato. None = usar sempre a primeira da lista.
    "transformacao": "ETRS_1989_To_WGS_1984",

    # margem (m) à volta do ortomosaico ao recortar o MDS/MDT (evita bordos sem dados)
    "margem": 100.0,

    # pasta de trabalho para os ficheiros intermédios e o resultado final
    "pasta_saida": r"D:\Users\Cap_Almeida\Projeto\235\Ortomosaico\nDSM",
    # nome do ficheiro final. None = automático, a partir do nome do ortomosaico:
    #   3 bandas -> <folha>_RGB_nDSM.tif      (ex.: 235_RGB_nDSM.tif)
    #   4 bandas -> <folha>_RGBNIR_nDSM.tif   (ex.: 113_RGBNIR_nDSM.tif)
    # Para forçar um nome, escreva-o aqui (ex.: "113_nDSM_5bandas.tif").
    "nome_saida": None,

    # limite de altura (m) — tem de ser igual ao da 126 (40 m)
    "cap_altura": 40.0,

    # pontos de amostra para a verificação final (X, Y no sistema do ortomosaico)
    "pontos_verificacao": {
        # "telhado": (224300.0, 465300.0),
        # "estrada": (...),
        # "campo":   (...),
    },

    "substituir": True,

    # apagar os tifs intermédios no fim (nDSM em metros, reprojetado, limitado,
    # alinhado, 8 bits e, se usados, os mosaicos MDS/MDT da área).
    # Só apaga depois de o ficheiro final estar criado e verificado.
    "apagar_intermedios": True,

    # confirmação automática da 4.ª banda (só se o ortomosaico tiver 4 bandas):
    # pára se a 4.ª banda parecer um canal alfa ou uma cópia de R, G ou B.
    "verificar_banda4": True,
    "n_janelas_amostra": 30,     # janelas aleatórias de 512 x 512 px
}


def params_sr(sr):
    """Parâmetros que definem o sistema de referência (ignora o nome)."""
    return (sr.GCS.datumName if sr.GCS else None, sr.projectionName,
            round(sr.centralMeridian, 6), round(sr.latitudeOfOrigin, 6),
            round(sr.falseEasting, 3), round(sr.falseNorthing, 3),
            round(sr.scaleFactor, 8), sr.linearUnitName)


def verificar_banda4(orto, r_orto, n_janelas):
    """Confirma, numa amostra de janelas, que a 4.ª banda é NIR (como no 02_Verifica).
    Pára se parecer canal alfa ou banda repetida; avisa se o NDVI for pouco plausível."""
    print("A confirmar que a 4.ª banda é infravermelho próximo (amostra)...")
    e, cel = r_orto.extent, r_orto.meanCellWidth
    lado = 512
    ncols, nrows = r_orto.width, r_orto.height
    random.seed(1)
    blocos = []
    for _ in range(n_janelas):
        c0 = random.randint(0, max(0, ncols - lado))
        l0 = random.randint(0, max(0, nrows - lado))
        canto = arcpy.Point(e.XMin + c0 * cel, e.YMax - (l0 + lado) * cel)
        a = arcpy.RasterToNumPyArray(orto, canto, min(lado, ncols), min(lado, nrows))
        a = a.reshape(a.shape[0], -1)[:4].astype(np.float64)
        validos = a.sum(axis=0) > 0              # 4 bandas a 0 = sem informação
        if validos.any():
            blocos.append(a[:, validos])
    if not blocos:
        raise SystemExit("A amostra só tem píxeis sem informação - verifique o ortomosaico.")
    a = np.concatenate(blocos, axis=1)
    r, g, b, n = a
    distintos = np.unique(n).size
    corr = [float(np.corrcoef(n, x)[0, 1]) if x.std() > 0 and n.std() > 0 else float("nan")
            for x in (r, g, b)]
    ndvi = (n - r) / np.maximum(n + r, 1)
    p5, p50, p95 = np.percentile(ndvi, [5, 50, 95])
    acima = float((ndvi > 0.3).mean() * 100)

    print(f"  píxeis amostrados: {a.shape[1]:,}")
    print(f"  banda 4: {distintos} valores distintos, média {n.mean():.1f}")
    print(f"  correlação com R / G / B: {corr[0]:.3f} / {corr[1]:.3f} / {corr[2]:.3f}")
    print(f"  NDVI p5 / p50 / p95: {p5:.2f} / {p50:.2f} / {p95:.2f}; acima de 0,3: {acima:.1f} %")
    print("  (referência 126: 256 valores, correlação 0,63-0,71, NDVI p50 0,22, 36,7 % acima de 0,3)")

    if distintos <= 3:
        raise SystemExit("A 4.ª banda tem só {} valores ({}): parece um canal ALFA (máscara), "
                         "não NIR. Use só as 3 bandas RGB.".format(distintos, np.unique(n)[:3]))
    if max([abs(c) for c in corr if c == c] or [0]) > 0.98:
        raise SystemExit("A 4.ª banda é praticamente igual a R, G ou B: parece uma banda repetida, "
                         "não NIR. Use só as 3 bandas RGB.")
    if p95 < 0.2:
        print("  AVISO: NDVI muito baixo para uma banda NIR (pouca vegetação ou banda estranha). "
              "Confirme visualmente antes de usar.")
    else:
        print("  -> 4.ª banda compatível com infravermelho próximo [OK]")
    print()


def transformacao_funciona(sr_origem, sr_destino, transf):
    """True se projectAs aceitar a transformação para este par de sistemas."""
    try:
        p = arcpy.PointGeometry(arcpy.Point(0, 0), sr_origem).projectAs(sr_destino, transf)
        return p is not None and p.firstPoint is not None
    except Exception:
        return False


def escolher_transformacao(sr_dgt, sr_orto, pedida):
    """Transformação ETRS89 -> sistema do ortomosaico: a pedida, se for válida para
    este par de sistemas; senão a primeira da lista do ArcGIS."""
    if sr_dgt.GCS.datumName == sr_orto.GCS.datumName:
        print("Mesmo datum (ETRS89) -> sem transformação.")
        return ""
    lista = list(arcpy.ListTransformations(sr_dgt, sr_orto))
    print(f"Transformações ETRS89 -> {sr_orto.GCS.datumName} disponíveis:")
    for i, t in enumerate(lista[:15]):
        print(f"  {i}: {t}")
    if len(lista) > 15:
        print(f"  ... (+{len(lista) - 15})")
    if pedida and pedida in lista:
        escolhida = pedida
    elif pedida and not lista and transformacao_funciona(sr_dgt, sr_orto, pedida):
        # Às vezes o ListTransformations devolve uma lista vazia (visto na folha 442),
        # embora a transformação exista: testa-a num ponto e usa-a.
        print(f"  (lista vazia, mas '{pedida}' funciona para este par de sistemas)")
        escolhida = pedida
    else:
        if pedida:
            print(f"  '{pedida}' não serve para este sistema -> a usar a primeira da lista.")
        escolhida = lista[0] if lista else ""
    print(f"Transformação usada: {escolhida or '(nenhuma)'}\n")
    return escolhida


def resumo(f, rotulo):
    """Imprime a extensão e o mínimo/máximo de um raster intermédio (diagnóstico)."""
    try:
        arcpy.management.CalculateStatistics(f)
        r = arcpy.Raster(f)
        e = r.extent
        print(f"    [{rotulo}] X {e.XMin:.0f}-{e.XMax:.0f} | Y {e.YMin:.0f}-{e.YMax:.0f} | "
              f"mín {r.minimum} | máx {r.maximum} | {r.width}x{r.height} px")
    except Exception as ex:
        print(f"    [{rotulo}] sem estatísticas ({ex})")


def tem_valores(f):
    """True se o raster tiver pelo menos um píxel com valor."""
    try:
        arcpy.management.CalculateStatistics(f)
        return arcpy.Raster(f).maximum is not None
    except Exception:
        return False


def reprojetar_por_pontos(origem, saida, sr_origem, sr_destino, transf, celula, pasta, n=11):
    """Reprojeta com Warp (polinómio de 2.ª ordem), usando uma grelha n x n de pontos de
    controlo transformados com projectAs (a mesma transformação). Numa folha de
    16 x 10 km o polinómio reproduz a transformação ao centímetro; o erro é impresso."""
    e = arcpy.Describe(origem).extent
    src, dst = [], []
    for i in range(n):
        for j in range(n):
            x = e.XMin + (e.XMax - e.XMin) * i / (n - 1)
            y = e.YMin + (e.YMax - e.YMin) * j / (n - 1)
            g = arcpy.PointGeometry(arcpy.Point(x, y), sr_origem)
            q = (g.projectAs(sr_destino, transf) if transf else g.projectAs(sr_destino)).firstPoint
            src.append((x, y))
            dst.append((q.X, q.Y))

    # erro do polinómio de 2.ª ordem nos próprios pontos (para reportar)
    a = np.array(src, dtype=np.float64)
    b = np.array(dst, dtype=np.float64)
    xm, ym = a[:, 0].mean(), a[:, 1].mean()
    u, v = a[:, 0] - xm, a[:, 1] - ym
    A = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = np.hypot(*(A @ coef - b).T)
    print(f"    {n * n} pontos de controlo; erro do polinómio: médio {res.mean() * 100:.2f} cm, "
          f"máximo {res.max() * 100:.2f} cm")

    pts_src = ";".join(f"'{x} {y}'" for x, y in src)
    pts_dst = ";".join(f"'{x} {y}'" for x, y in dst)
    tmp = os.path.join(pasta, "nDSM_m_warp.tif")
    with arcpy.EnvManager(cellSize=celula, outputCoordinateSystem=None, snapRaster=None, extent=None):
        arcpy.management.Warp(origem, pts_src, pts_dst, tmp, "POLYORDER2", "BILINEAR")
    arcpy.management.DefineProjection(tmp, sr_destino)
    if arcpy.Exists(saida):
        arcpy.management.Delete(saida)
    arcpy.management.Rename(tmp, saida)


def verificar_cobertura(fontes, area, pasta_dgt):
    """Pára se o MDS/MDT não cobrir a área do ortomosaico (ex.: pasta_dgt de outra folha)."""
    for nome, f in fontes.items():
        e = arcpy.Describe(f).extent
        ix = min(e.XMax, area.XMax) - max(e.XMin, area.XMin)
        iy = min(e.YMax, area.YMax) - max(e.YMin, area.YMin)
        frac = max(0.0, ix) * max(0.0, iy) / ((area.XMax - area.XMin) * (area.YMax - area.YMin))
        print(f"  {nome}: X {e.XMin:.0f}-{e.XMax:.0f} | Y {e.YMin:.0f}-{e.YMax:.0f} "
              f"-> cobre {frac * 100:.1f} % da área")
        if frac == 0:
            raise SystemExit(
                f"\nO {nome} não cobre a área do ortomosaico. Confirme se 'pasta_dgt' aponta "
                f"para os dados desta folha:\n  {pasta_dgt}")
        if frac < 0.99:
            print(f"  AVISO: o {nome} só cobre parte da área; o nDSM fica a 0 no resto.")


def area_em_etrs(orto, sr_dgt, transformacao, margem):
    """Extensão do ortomosaico passada para o sistema da DGT, com margem."""
    e = arcpy.Describe(orto).extent
    sr_orto = arcpy.Describe(orto).spatialReference
    poly = arcpy.Polygon(arcpy.Array([arcpy.Point(e.XMin, e.YMin), arcpy.Point(e.XMin, e.YMax),
                                      arcpy.Point(e.XMax, e.YMax), arcpy.Point(e.XMax, e.YMin)]),
                         sr_orto)
    p = (poly.projectAs(sr_dgt, transformacao) if transformacao else poly.projectAs(sr_dgt)).extent
    return arcpy.Extent(p.XMin - margem, p.YMin - margem, p.XMax + margem, p.YMax + margem)


def fonte_dgt(pasta_dgt, nome, area, sr_dgt, pasta_saida):
    """Devolve um raster legível do MDS/MDT: o .vrt, ou um mosaico dos tifs que tocam na área."""
    vrt = os.path.join(pasta_dgt, nome + ".vrt")
    if arcpy.Exists(vrt):
        try:
            r = arcpy.Raster(vrt)
            _ = r.meanCellWidth
            print(f"  {nome}: a usar {vrt}")
            return vrt
        except Exception as ex:
            print(f"  {nome}: o ArcGIS não leu o .vrt ({ex}) -> a usar os tifs da pasta")

    tifs = glob.glob(os.path.join(pasta_dgt, nome, "*.tif"))
    if not tifs:
        raise SystemExit(f"Não há tifs em {os.path.join(pasta_dgt, nome)}")
    usados = []
    for t in tifs:
        e = arcpy.Describe(t).extent
        if not (e.XMax < area.XMin or e.XMin > area.XMax or e.YMax < area.YMin or e.YMin > area.YMax):
            usados.append(t)
    if not usados:
        raise SystemExit(f"Nenhum tif de {nome} toca na área do ortomosaico - confirme o sistema.")
    print(f"  {nome}: a juntar {len(usados)} de {len(tifs)} tifs...")
    nome_mosaico = f"{nome.replace('-', '_')}_area.tif"
    with arcpy.EnvManager(extent=area):
        arcpy.management.MosaicToNewRaster(usados, pasta_saida, nome_mosaico, sr_dgt,
                                           "32_BIT_FLOAT", None, 1, "FIRST")
    return os.path.join(pasta_saida, nome_mosaico)


def main():
    cfg = CONFIG
    orto = cfg["orto"]
    cap = float(cfg["cap_altura"])
    pasta = cfg["pasta_saida"]

    if not arcpy.Exists(orto):
        raise SystemExit(f"O ortomosaico não existe: {orto}")

    arcpy.CheckOutExtension("Spatial")
    arcpy.env.overwriteOutput = bool(cfg["substituir"])
    arcpy.env.parallelProcessingFactor = "100%"
    os.makedirs(pasta, exist_ok=True)

    r_orto = arcpy.Raster(orto)
    if r_orto.pixelType != "U8":
        raise SystemExit(f"O ortomosaico não é de 8 bits ({r_orto.pixelType}); "
                         "a 126 era 8 bits - confirme antes de continuar.")
    sr = r_orto.spatialReference
    sr_dgt = arcpy.SpatialReference(cfg["epsg_dgt"])
    print(f"Ortomosaico: {orto}")
    print(f"  {r_orto.bandCount} bandas, {r_orto.pixelType}, célula {r_orto.meanCellWidth} m, "
          f"sistema {sr.name}\n")

    # 0. confirmação da 4.ª banda (NIR)
    if r_orto.bandCount == 4 and cfg["verificar_banda4"]:
        verificar_banda4(orto, r_orto, int(cfg["n_janelas_amostra"]))
    elif r_orto.bandCount not in (3, 4):
        raise SystemExit(f"Ortomosaico com {r_orto.bandCount} bandas: esperava 3 (RGB) ou 4 (RGBI).")

    # 1. transformação e área de trabalho em ETRS89
    transf = escolher_transformacao(sr_dgt, sr, cfg["transformacao"])
    area = area_em_etrs(orto, sr_dgt, transf, cfg["margem"])
    print(f"Área de trabalho (ETRS89): {area.XMin:.0f} {area.YMin:.0f} {area.XMax:.0f} {area.YMax:.0f}")

    mds = fonte_dgt(cfg["pasta_dgt"], cfg["mds"], area, sr_dgt, pasta)
    mdt = fonte_dgt(cfg["pasta_dgt"], cfg["mdt"], area, sr_dgt, pasta)
    verificar_cobertura({"MDS": mds, "MDT": mdt}, area, cfg["pasta_dgt"])
    # mosaicos criados pelo script (só se o .vrt não foi lido) - nunca os dados da DGT
    mosaicos = [f for f in (mds, mdt) if os.path.dirname(f) == pasta]
    for nome, f in (("MDS", mds), ("MDT", mdt)):
        s = arcpy.Describe(f).spatialReference
        if params_sr(s) != params_sr(sr_dgt):
            raise SystemExit(f"O {nome} não está em ETRS89/PT-TM06 ({s.name}); ajuste 'epsg_dgt'.")

    ndsm_etrs = os.path.join(pasta, "nDSM_m_ETRS89.tif")
    projetado = os.path.join(pasta, "nDSM_m_projetado.tif")
    limitado = os.path.join(pasta, "nDSM_m_limitado.tif")
    alinhado = os.path.join(pasta, "nDSM_m_alinhado.tif")
    nd8 = os.path.join(pasta, "nDSM_8bits.tif")
    nome_saida = cfg["nome_saida"]
    if not nome_saida:
        folha = os.path.splitext(os.path.basename(orto))[0]
        sufixo = {3: "RGB", 4: "RGBNIR"}[r_orto.bandCount]
        nome_saida = f"{folha}_{sufixo}_nDSM.tif"
    saida = os.path.join(pasta, nome_saida)
    print(f"Ficheiro final: {nome_saida}")

    # 2. nDSM = MDS - MDT, só na área do ortomosaico (grelha da DGT)
    print("\nA calcular nDSM = MDS - MDT na área do ortomosaico...")
    with arcpy.EnvManager(extent=area, snapRaster=mdt, cellSize=mdt, outputCoordinateSystem=sr_dgt):
        (Raster(mds) - Raster(mdt)).save(ndsm_etrs)
    resumo(ndsm_etrs, "nDSM ETRS89")

    # 3. reprojeção para o sistema do ortomosaico
    print(f"A reprojetar para {sr.name} ({transf or 'sem transformação'})...")
    with arcpy.EnvManager(snapRaster=orto):
        arcpy.management.ProjectRaster(ndsm_etrs, projetado, sr, "BILINEAR",
                                       r_orto.meanCellWidth, transf)
    resumo(projetado, "reprojetado")
    if not tem_valores(projetado):
        # O Project Raster pode devolver um raster vazio com transformações compostas
        # (ex.: Datum Lisboa com meridiano de Lisboa). Alternativa: Warp com pontos
        # de controlo calculados com a mesma transformação (projectAs funciona).
        print("  O Project Raster devolveu um raster vazio -> a reprojetar por pontos de controlo (Warp)...")
        reprojetar_por_pontos(ndsm_etrs, projetado, sr_dgt, sr, transf, r_orto.meanCellWidth, pasta)
        resumo(projetado, "reprojetado (Warp)")
        if not tem_valores(projetado):
            raise SystemExit("A reprojeção continua vazia - os intermédios ficam para análise.")

    # 4. limite [0, cap], grelha do ortomosaico, 0-255 (igual à 126)
    print(f"A limitar a [0, {cap:g}] m...")
    r0 = Raster(projetado)
    Con(r0 > cap, cap, Con(r0 < 0, 0, r0)).save(limitado)
    resumo(limitado, "limitado")

    with arcpy.EnvManager(snapRaster=orto, extent=orto, cellSize=orto, outputCoordinateSystem=sr):
        print("A realinhar à grelha do ortomosaico (bilinear)...")
        celula = f"{r_orto.meanCellWidth} {r_orto.meanCellHeight}"
        arcpy.management.Resample(limitado, alinhado, celula, "BILINEAR")
        resumo(alinhado, "alinhado")

        print("A converter para 0-255...")
        r = Raster(alinhado)
        nd = Int(Con(r > cap, cap, Con(r < 0, 0, r)) / cap * 255 + 0.5)
        arcpy.management.CopyRaster(nd, nd8, pixel_type="8_BIT_UNSIGNED",
                                    nodata_value="", scale_pixel_value="NONE")
        resumo(nd8, "8 bits")

        # 5. bandas do ortomosaico + nDSM
        print("A juntar as bandas do ortomosaico com o nDSM...")
        arcpy.management.CompositeBands([orto, nd8], saida)

    # 6. verificação
    b = arcpy.Raster(saida)
    e, eo = b.extent, r_orto.extent
    ok = lambda c: "OK" if c else "FALHA"
    alinhada = (abs(e.XMin - eo.XMin) < 1e-6 and abs(e.YMax - eo.YMax) < 1e-6 and
                b.width == r_orto.width and b.height == r_orto.height)
    print("\n" + "=" * 60 + "\nVERIFICAÇÃO\n" + "=" * 60)
    print(f"Saída: {saida}")
    print(f"Grelha: {e.XMin:.1f} {e.YMin:.1f} {e.XMax:.1f} {e.YMax:.1f}, "
          f"{b.width} x {b.height} px, célula {b.meanCellWidth} m")
    print(f"Bandas: {b.bandCount} (esperado {r_orto.bandCount + 1}) "
          f"[{ok(b.bandCount == r_orto.bandCount + 1)}]")
    print(f"Tipo de píxel: {b.pixelType} [{ok(b.pixelType == 'U8')}]")
    print(f"Sistema: {b.spatialReference.name} [{ok(params_sr(b.spatialReference) == params_sr(sr))}]")
    print(f"Grelha alinhada com o ortomosaico: [{ok(alinhada)}]")
    ndsm_ok = False
    try:
        tmp = os.path.join(pasta, "tmp_banda_nDSM.tif")
        arcpy.sa.ExtractBand(saida, [b.bandCount]).save(tmp)
        arcpy.management.CalculateStatistics(tmp)
        banda = arcpy.Raster(tmp)
        print(f"Banda nDSM (banda {b.bandCount}): mín={banda.minimum}, máx={banda.maximum}, "
              f"média={banda.mean:.2f} (~{banda.mean * cap / 255:.1f} m; 126: 16,2 / 113: 26,5)")
        ndsm_ok = bool(banda.maximum) and banda.maximum > 0
        if not ndsm_ok:
            print("  FALHA: a banda do nDSM está toda a 0 - o MDS/MDT não cobre a área "
                  "ou a reprojeção falhou. Os intermédios ficam para análise.")
        del banda
        arcpy.management.Delete(tmp)
    except Exception as ex:
        print(f"(não foi possível ler as estatísticas da banda nDSM: {ex})")

    pontos = cfg["pontos_verificacao"]
    if pontos:
        print(f"\nAmostra (banda {b.bandCount} = nDSM):")
        for nome, (x, y) in pontos.items():
            v = arcpy.management.GetCellValue(saida, f"{x} {y}", str(b.bandCount)).getOutput(0)
            if v not in ("NoData", ""):
                print(f"  {nome:<10} ({x}, {y}): DN={v} -> {float(v) * cap / 255:.2f} m")
            else:
                print(f"  {nome:<10} ({x}, {y}): NoData")

    if cfg["apagar_intermedios"]:
        if b.bandCount == r_orto.bandCount + 1 and alinhada and ndsm_ok:
            print("\nA apagar os ficheiros intermédios...")
            for f in [ndsm_etrs, projetado, limitado, alinhado, nd8] + mosaicos:
                if arcpy.Exists(f):
                    try:
                        arcpy.management.Delete(f)
                        print(f"  apagado: {os.path.basename(f)}")
                    except Exception as ex:
                        print(f"  não foi possível apagar {os.path.basename(f)}: {ex}")
        else:
            print("\nVerificação com FALHA: os intermédios ficam para análise.")

    print(f"\nConcluído: {saida}")


if __name__ == "__main__":
    main()
