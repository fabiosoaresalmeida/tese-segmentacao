# -*- coding: utf-8 -*-
r"""
07_exportar_chips_MDS.py  (ArcGIS Pro 3.6) - FASE B (4 bandas + MDS)

1. Verifica o ortomosaico com o MDS (126_MDS.tif, criado pelo 00_Ortomosaico\04_Adiciona_MDS.py):
   5 bandas de 8 bits e a mesma grelha, pixel e sistema de coordenadas do ortomosaico de 4 bandas.
2. Exporta os chips de treino com o 07_exportar_chips.py ORIGINAL, mudando so o ortomosaico e
   a pasta de saida: edificios de treino, mascara, zona de teste, campo de classe, 256 px,
   passo 128, 0,5 m - iguais as fases A e C.

Se os chips ja existirem, sao reutilizados e verificados (5 bandas).

Correr no Python Command Prompt do ArcGIS Pro, na pasta 01_Construcoes\2_5bandas_MDS:
    python 07_exportar_chips_MDS.py
"""
import glob
import traceback

print("a carregar o arcpy...", flush=True)
import arcpy

import comum_MDS as C


def verificar_orto(f, n_bandas):
    r = arcpy.Raster(f)
    ok = r.bandCount == n_bandas and r.pixelType == "U8"
    print(f"   {f}: {r.bandCount} bandas | {r.pixelType} | {r.width} x {r.height} | pixel {r.meanCellWidth} | "
          f"{r.spatialReference.name} -> {'OK' if ok else 'VERIFICAR'}", flush=True)
    if not ok:
        raise RuntimeError(f"{f}: esperadas {n_bandas} bandas de 8 bits")
    return r


def verificar_ortos():
    """O ortomosaico com o MDS tem de ter a mesma grelha que o de 4 bandas."""
    if not arcpy.Exists(C.ORTO_MDS):
        raise FileNotFoundError(f"{C.ORTO_MDS} (correr o 00_Ortomosaico\\04_Adiciona_MDS.py)")
    if not arcpy.Exists(C.ORTO_4BANDAS):
        raise FileNotFoundError(C.ORTO_4BANDAS)
    a = verificar_orto(C.ORTO_4BANDAS, 4)
    b = verificar_orto(C.ORTO_MDS, 5)
    ea, eb = a.extent, b.extent
    mesma = (all(abs(x - y) < 1e-6 for x, y in
                 zip((ea.XMin, ea.YMin, ea.XMax, ea.YMax), (eb.XMin, eb.YMin, eb.XMax, eb.YMax)))
             and abs(a.meanCellWidth - b.meanCellWidth) < 1e-9
             and a.spatialReference.name == b.spatialReference.name)
    print(f"   mesma grelha, pixel e sistema que o de 4 bandas -> {'OK' if mesma else 'DIFERENTE'}", flush=True)
    if not mesma:
        raise RuntimeError("O ortomosaico com o MDS nao tem a mesma grelha que o de 4 bandas")


def chips_existem():
    rel = C.os.path.join(C.CHIPS_MDS, "exportacao_relatorio.txt")
    imgs = sorted(glob.glob(C.os.path.join(C.CHIPS_MDS, "images", "*.tif")))   # so .tif (nao .tfw/.aux.xml)
    if C.os.path.exists(rel) and imgs:
        print(f"Chips MDS ja exportados: {C.CHIPS_MDS} ({len(imgs)} imagens)")
        nb = arcpy.Raster(imgs[0]).bandCount
        if nb != 5:
            raise RuntimeError(f"Os chips em {C.CHIPS_MDS} tem {nb} bandas (esperadas 5)")
        print(f"   {C.os.path.basename(imgs[0])}: {nb} bandas -> OK")
        return True
    return False


def main():
    arcpy.env.overwriteOutput = True
    print("Verificacao dos ortomosaicos:")
    verificar_ortos()
    if chips_existem():
        return
    m = C.carregar("07_exportar_chips.py")
    m.ORTOMOSAICO = C.ORTO_MDS
    m.PASTA_SAIDA = C.CHIPS_MDS
    m.SCRIPT_TREINO = None
    m.APAGAR_SE_EXISTIR = True          # apaga uma exportacao incompleta anterior
    m.FATOR_PARALELO = C.FATOR_PARALELO
    m.arcpy.env.parallelProcessingFactor = C.FATOR_PARALELO   # o 07 aplica-o ao ser importado
    print(f"Exportacao MDS | ortomosaico {m.ORTOMOSAICO} | edificios {m.EDIFICIOS} | "
          f"{m.TILE} px, passo {m.STRIDE} | saida {m.PASTA_SAIDA}", flush=True)
    rel = m.Relatorio()
    try:
        m.main(rel)
    except Exception:
        rel()
        rel("ERRO - execucao interrompida")
        rel(traceback.format_exc())
        destino = m.PASTA_SAIDA if C.os.path.isdir(m.PASTA_SAIDA) else C.os.path.dirname(m.PASTA_SAIDA)
        rel.gravar(C.os.path.join(destino, "exportacao_relatorio_ERRO.txt"))
        raise


if __name__ == "__main__":
    main()
