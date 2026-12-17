#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_Adiciona_MDS.py

Acrescenta o MDS (modelo digital de superfície, em altitude absoluta, descarregado
da DGT) como 5.ª banda, em 8 bits, do ortomosaico de uma folha M888 criado pelo
01_Cria_ortomosaico.py. Serve a comparação "RGBI + MDS" contra "RGBI + nDSM".

Funcionamento:
  1. Lê o ortomosaico (RGBI, 8 bits) e o MDS de origem (em metros).
  2. Confirma que o MDS está no mesmo sistema de coordenadas do ortomosaico.
     Se os parâmetros forem diferentes, reprojeta-o (CONFIG["reprojetar_se_necessario"])
     ou pára com uma mensagem. O ficheiro de origem nunca é alterado.
  3. Realinha o MDS à grelha exata do ortomosaico (snap raster, extensão, célula),
     com reamostragem bilinear (variável contínua).
  4. Converte a altitude para 8 bits por escala linear entre VMIN e VMAX:
         DN = 0                                   onde o MDS não tem dados (NoData)
         DN = 1 + round((MDS - VMIN)/(VMAX - VMIN) x 254)   nos restantes píxeis
     O valor 0 fica reservado para "sem dados", como no ortomosaico (4 bandas a 0
     = sem informação), para que a falta de dados não seja lida como a altitude
     mínima. Valores fora de [VMIN, VMAX] ficam saturados.
  5. Junta as bandas do ortomosaico com o MDS em 8 bits (CompositeBands).
  6. Grava a escala usada num ficheiro de texto (para citar na tese) e verifica:
     grelha, bandas, tipo de píxel, sistema de referência, que as bandas 1 a 4
     ficaram iguais às do ortomosaico (amostra aleatória) e alguns valores da banda 5.

A resolução vertical é (VMAX - VMIN)/254 metros por nível. É impressa no fim e
deve ser reportada: com altitudes que variam centenas de metros, cada nível
vale vários metros, bastante mais do que a altura de um edifício.

Configuração: alterar apenas o bloco CONFIG abaixo.
Correr com o Python do ArcGIS Pro:  python 04_Adiciona_MDS.py
"""
import os
import random

import arcpy
from arcpy.sa import Raster, Int, Con, IsNull

# ======================================================================
#  CONFIGURAÇÃO — alterar só aqui (use r"..." nos caminhos)
# ======================================================================
CONFIG = {
    # ortomosaico criado pelo 01_Cria_ortomosaico.py (4 bandas RGBI, 8 bits)
    "orto": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif",

    # MDS descarregado da DGT (em metros, altitude absoluta). Pode ser um .vrt que
    # junta vários .tif: os .tif têm de estar nos caminhos que o .vrt refere.
    "mds_origem": r"D:\Users\Cap_Almeida\DGT\126\MDS-50cm.vrt",
    # banda do MDS, se for um ficheiro multibanda (None = ficheiro de 1 banda)
    "mds_banda": None,

    # pasta de trabalho (intermédios e resultado) e nome do ficheiro final
    "pasta_saida": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126_mds",
    "nome_saida": "126_MDS.tif",

    # limites da escala, em metros. None = mínimo e máximo do MDS alinhado.
    # Se houver picos isolados (gruas, erros), fixe aqui valores razoáveis:
    # os píxeis fora do intervalo ficam saturados.
    "vmin": None,
    "vmax": None,

    # se o MDS estiver noutro sistema de coordenadas: reprojetar (True) ou parar (False)
    "reprojetar_se_necessario": True,
    # transformação geográfica para a reprojeção (nome ArcGIS); None = escolhe a
    # primeira disponível entre os dois datums (é impressa; confirme-a)
    "transformacao": None,

    # verificação: nº de pontos aleatórios para confirmar as bandas 1 a 4,
    # e pontos de amostra para ler o MDS (X, Y no sistema do ortomosaico)
    "n_pontos_verificacao": 20,
    "pontos_amostra": {
        # "telhado": (224300.0, 465300.0),
        # "estrada": (224000.0, 465000.0),
    },

    "apagar_intermedios": False,
    "substituir": True,
}


def params_sr(sr):
    """Parâmetros que definem o sistema de referência (ignora o nome)."""
    return (sr.GCS.datumName if sr.GCS else None, sr.projectionName,
            round(sr.centralMeridian, 6), round(sr.latitudeOfOrigin, 6),
            round(sr.falseEasting, 3), round(sr.falseNorthing, 3),
            round(sr.scaleFactor, 8), sr.linearUnitName)


def valores_ponto(raster, x, y):
    """Valores de todas as bandas num ponto, como lista de texto."""
    saida = arcpy.management.GetCellValue(raster, f"{x} {y}").getOutput(0)
    return saida.split()


def main():
    cfg = CONFIG
    orto = cfg["orto"]
    mds_origem = cfg["mds_origem"]
    if cfg["mds_banda"]:
        mds_origem = os.path.join(mds_origem, f"Band_{cfg['mds_banda']}")

    if not arcpy.Exists(orto):
        raise SystemExit(f"O ortomosaico não existe: {orto}")
    if not arcpy.Exists(mds_origem):
        raise SystemExit(f"O MDS de origem não existe: {mds_origem}")

    arcpy.CheckOutExtension("Spatial")
    arcpy.env.overwriteOutput = bool(cfg["substituir"])
    pasta = cfg["pasta_saida"]
    os.makedirs(pasta, exist_ok=True)

    r_orto = arcpy.Raster(orto)
    if r_orto.pixelType != "U8":
        raise SystemExit(f"Este script junta o MDS em 8 bits e o ortomosaico tem tipo de píxel "
                         f"{r_orto.pixelType}. Para outros tipos é preciso adaptar a conversão.")
    sr = r_orto.spatialReference
    celula = r_orto.meanCellWidth

    print(f"Ortomosaico: {orto}")
    print(f"  {r_orto.bandCount} bandas, {r_orto.pixelType}, célula {celula} m, "
          f"sistema {sr.name}")
    print(f"MDS de origem: {mds_origem}")

    # --- 1. sistema de coordenadas do MDS --------------------------------
    sr_mds = arcpy.Describe(mds_origem).spatialReference
    print(f"  sistema do MDS: {sr_mds.name}\n")
    if sr_mds.name in ("", "Unknown"):
        raise SystemExit("O MDS não tem sistema de coordenadas definido. Defina-o primeiro "
                         "(Define Projection) e corra este script de novo.")

    entrada = mds_origem
    precisa_nome = False
    reprojetar = False
    transf = ""
    reprojetado = os.path.join(pasta, "MDS_reprojetado.tif")
    if params_sr(sr_mds) == params_sr(sr):
        precisa_nome = sr_mds.name != sr.name      # mesmo sistema, nome diferente
    elif cfg["reprojetar_se_necessario"]:
        reprojetar = True
        transf = cfg["transformacao"]
        if transf is None:
            lista = arcpy.ListTransformations(sr_mds, sr)
            transf = lista[0] if lista else ""
            if lista:
                print(f"Transformação geográfica usada: '{transf}' "
                      f"(1.ª de {len(lista)} disponíveis) - confirme que é a adequada.")
            else:
                print("Sem transformação geográfica disponível entre os dois datums; "
                      "a reprojetar sem transformação.")
    else:
        raise SystemExit(f"O MDS está noutro sistema ('{sr_mds.name}' vs '{sr.name}'). "
                         "Reprojete-o primeiro (Project Raster) ou ponha "
                         "CONFIG['reprojetar_se_necessario'] = True.")

    alinhado = os.path.join(pasta, "MDS_m_alinhado.tif")
    mds8 = os.path.join(pasta, "MDS_8bits.tif")
    saida = os.path.join(pasta, cfg["nome_saida"])
    escala_txt = os.path.splitext(saida)[0] + "_escala.txt"

    with arcpy.EnvManager(snapRaster=orto, extent=orto, cellSize=orto,
                          outputCoordinateSystem=sr, compression="LZW"):
        # --- 2. reprojeção (se preciso) e alinhamento à grelha do ortomosaico ---
        # Com a extensão do ambiente = ortomosaico, só se processa a zona da folha,
        # mesmo que o MDS de origem seja um .vrt com centenas de ficheiros.
        if reprojetar:
            print(f"A reprojetar o MDS ('{sr_mds.name}' -> '{sr.name}'), só a zona do ortomosaico...")
            arcpy.management.ProjectRaster(mds_origem, reprojetado, sr, "BILINEAR",
                                           celula, transf)
            entrada = reprojetado
        print("A realinhar o MDS à grelha do ortomosaico (bilinear)...")
        arcpy.management.Resample(entrada, alinhado, str(celula), "BILINEAR")
        if precisa_nome:
            print("Nomes diferentes mas mesmo sistema -> a corrigir o nome no MDS alinhado.")
            arcpy.management.DefineProjection(alinhado, sr)

        # --- 3. escala --------------------------------------------------
        arcpy.management.CalculateStatistics(alinhado)
        mn = float(arcpy.management.GetRasterProperties(alinhado, "MINIMUM").getOutput(0))
        mx = float(arcpy.management.GetRasterProperties(alinhado, "MAXIMUM").getOutput(0))
        vmin = mn if cfg["vmin"] is None else float(cfg["vmin"])
        vmax = mx if cfg["vmax"] is None else float(cfg["vmax"])
        if vmax <= vmin:
            raise SystemExit(f"Escala inválida: vmin={vmin} vmax={vmax}")
        passo = (vmax - vmin) / 254.0
        print(f"MDS alinhado: mín {mn:.2f} m, máx {mx:.2f} m")
        print(f"Escala usada: {vmin:.2f} a {vmax:.2f} m -> {passo:.2f} m por nível (DN 1-255; 0 = sem dados)")

        # --- 4. conversão para 8 bits ------------------------------------
        r = Raster(alinhado)
        r = Con(r > vmax, vmax, Con(r < vmin, vmin, r))
        nd = Con(IsNull(r), 0, Int((r - vmin) / (vmax - vmin) * 254 + 1.5))
        arcpy.management.CopyRaster(nd, mds8, pixel_type="8_BIT_UNSIGNED",
                                    nodata_value="", scale_pixel_value="NONE")

        # --- 5. composição ----------------------------------------------
        print("A juntar as bandas do ortomosaico com o MDS em 8 bits...")
        arcpy.management.CompositeBands([orto, mds8], saida)

    with open(escala_txt, "w", encoding="utf-8") as f:
        f.write(f"MDS em 8 bits como banda {r_orto.bandCount + 1} de {os.path.basename(saida)}\n")
        f.write(f"Origem: {cfg['mds_origem']}\n")
        f.write(f"VMIN = {vmin:.3f} m | VMAX = {vmax:.3f} m | passo = {passo:.4f} m por nível\n")
        f.write("DN = 1 + round((MDS - VMIN)/(VMAX - VMIN) x 254); DN = 0 = sem dados\n")
        f.write("Conversão inversa: MDS = VMIN + (DN - 1) x passo\n")

    # --- 6. verificação ------------------------------------------------
    b = arcpy.Raster(saida)
    e, eo = b.extent, r_orto.extent
    banda_mds = b.bandCount
    print()
    print("=" * 60)
    print("VERIFICAÇÃO")
    print("=" * 60)
    print(f"Saída: {saida}")
    print(f"Grelha: {e.XMin:.1f} {e.YMin:.1f} {e.XMax:.1f} {e.YMax:.1f}, "
          f"célula {b.meanCellWidth} x {b.meanCellHeight} m")
    print(f"Bandas: {b.bandCount} (esperado {r_orto.bandCount + 1}) "
          f"[{'OK' if b.bandCount == r_orto.bandCount + 1 else 'FALHA'}]")
    print(f"Tipo de píxel: {b.pixelType} (esperado U8) [{'OK' if b.pixelType == 'U8' else 'FALHA'}]")
    print(f"Sistema: {b.spatialReference.name} "
          f"[{'OK' if params_sr(b.spatialReference) == params_sr(sr) else 'FALHA'}]")
    alinhada = (abs(e.XMin - eo.XMin) < 1e-6 and abs(e.YMax - eo.YMax) < 1e-6
                and abs(e.XMax - eo.XMax) < 1e-6 and abs(e.YMin - eo.YMin) < 1e-6
                and abs(b.meanCellWidth - celula) < 1e-9)
    print(f"Grelha igual à do ortomosaico: [{'OK' if alinhada else 'FALHA'}]")

    # bandas 1 a 4 iguais às do ortomosaico, em pontos aleatórios
    random.seed(1)
    n_alvo = cfg["n_pontos_verificacao"]
    n_ok = n_dif = tentativas = 0
    while n_ok + n_dif < n_alvo and tentativas < n_alvo * 20:
        tentativas += 1
        x = random.uniform(eo.XMin, eo.XMax)
        y = random.uniform(eo.YMin, eo.YMax)
        vo = valores_ponto(orto, x, y)
        if not vo or "NoData" in vo:
            continue
        vs = valores_ponto(saida, x, y)[:r_orto.bandCount]
        if vo == vs:
            n_ok += 1
        else:
            n_dif += 1
            print(f"  DIFERENTE em ({x:.1f}, {y:.1f}): orto={vo} | saída={vs}")
    print(f"Bandas 1-{r_orto.bandCount} iguais ao ortomosaico: {n_ok} de {n_ok + n_dif} pontos "
          f"[{'OK' if n_dif == 0 and n_ok > 0 else 'FALHA'}]")

    pontos = cfg["pontos_amostra"]
    if pontos:
        print(f"\nAmostra (banda {banda_mds} = MDS):")
        for nome, (x, y) in pontos.items():
            v = valores_ponto(saida, x, y)
            if len(v) >= banda_mds and v[banda_mds - 1] != "NoData":
                dn = int(float(v[banda_mds - 1]))
                alt = "sem dados" if dn == 0 else f"{vmin + (dn - 1) * passo:.1f} m"
                print(f"  {nome:<12} ({x}, {y}): DN={dn} -> {alt}")
            else:
                print(f"  {nome:<12} ({x}, {y}): NoData")
    else:
        print("\n(sem 'pontos_amostra' no CONFIG: acrescente um telhado, uma estrada e um "
              "campo para conferir valores concretos)")

    print(f"\nResolução vertical do MDS em 8 bits: {passo:.2f} m por nível "
          f"(escala {vmin:.1f} a {vmax:.1f} m). Registada em {escala_txt}")

    if cfg["apagar_intermedios"]:
        for f in (alinhado, mds8, reprojetado):
            if arcpy.Exists(f):
                arcpy.management.Delete(f)

    print(f"\nConcluído: {saida}")


if __name__ == "__main__":
    main()
