# -*- coding: utf-8 -*-
r"""
07_exportar_chips_RGB_nDSM.py  (ArcGIS Pro 3.6) - FASE E (R, G, B + nDSM)

1. Verifica o ortomosaico RGB + nDSM (126_RGB_nDSM.tif, criado pelo
   00_Ortomosaico\04b_Adiciona_nDSM_RGB.py): 4 bandas de 8 bits e a mesma grelha, pixel e
   sistema de coordenadas do ortomosaico RGB; mostra o minimo, maximo e media da banda 4
   (nDSM: 0 no terreno, ate 255 = 40 m).
2. Exporta os chips de treino com o 07_exportar_chips.py ORIGINAL, mudando so o ortomosaico e
   a pasta de saida: edificios de treino, mascara, zona de teste, campo de classe, 256 px,
   passo 128, 0,5 m - iguais as outras fases (devem sair 16 508 chips).

Se os chips ja existirem, sao reutilizados e verificados (4 bandas).

Correr no Python Command Prompt do ArcGIS Pro, na pasta 01_Construcoes\5_4bandas_RGB_nDSM:
    python 07_exportar_chips_RGB_nDSM.py
"""
import os
import glob
import traceback

print("a carregar o arcpy...", flush=True)
import arcpy

import comum_RGB_nDSM as C


def verificar_orto(f, n_bandas):
    r = arcpy.Raster(f)
    ok = r.bandCount == n_bandas and r.pixelType == "U8"
    print(f"   {f}: {r.bandCount} bandas | {r.pixelType} | {r.width} x {r.height} | pixel {r.meanCellWidth} | "
          f"{r.spatialReference.name} -> {'OK' if ok else 'VERIFICAR'}", flush=True)
    if not ok:
        raise RuntimeError(f"{f}: esperadas {n_bandas} bandas de 8 bits")
    return r


def verificar_ortos():
    """O ortomosaico RGB + nDSM tem de ter a mesma grelha que o RGB."""
    if not arcpy.Exists(C.ORTO_RGB_NDSM):
        raise FileNotFoundError(f"{C.ORTO_RGB_NDSM} (correr o 00_Ortomosaico\\04b_Adiciona_nDSM_RGB.py)")
    if not arcpy.Exists(C.ORTO_RGB):
        raise FileNotFoundError(C.ORTO_RGB)
    a = verificar_orto(C.ORTO_RGB, 3)
    b = verificar_orto(C.ORTO_RGB_NDSM, 4)
    ea, eb = a.extent, b.extent
    mesma = (all(abs(x - y) < 1e-6 for x, y in
                 zip((ea.XMin, ea.YMin, ea.XMax, ea.YMax), (eb.XMin, eb.YMin, eb.XMax, eb.YMax)))
             and abs(a.meanCellWidth - b.meanCellWidth) < 1e-9
             and a.spatialReference.name == b.spatialReference.name)
    print(f"   mesma grelha, pixel e sistema que o RGB -> {'OK' if mesma else 'DIFERENTE'}", flush=True)
    if not mesma:
        raise RuntimeError("O ortomosaico RGB + nDSM nao tem a mesma grelha que o RGB")
    # estatisticas da banda do nDSM (calculadas se faltarem)
    banda4 = os.path.join(C.ORTO_RGB_NDSM, "Band_4")
    try:
        arcpy.management.CalculateStatistics(C.ORTO_RGB_NDSM)
        st = {k: arcpy.management.GetRasterProperties(banda4, k).getOutput(0) for k in ("MINIMUM", "MAXIMUM", "MEAN")}
        print(f"   banda 4 (nDSM): min {st['MINIMUM']} | max {st['MAXIMUM']} | media {float(st['MEAN']):.1f} "
              f"(esperado: min 0, media baixa; 255 = 40 m)", flush=True)
    except Exception as e:                      # so informativo
        print(f"   (estatisticas da banda 4 nao calculadas: {e})")


def chips_existem():
    rel = os.path.join(C.CHIPS_RGB_NDSM, "exportacao_relatorio.txt")
    imgs = sorted(glob.glob(os.path.join(C.CHIPS_RGB_NDSM, "images", "*.tif")))   # so .tif (nao .tfw/.aux.xml)
    if os.path.exists(rel) and imgs:
        print(f"Chips RGB + nDSM ja exportados: {C.CHIPS_RGB_NDSM} ({len(imgs)} imagens)")
        nb = arcpy.Raster(imgs[0]).bandCount
        if nb != 4:
            raise RuntimeError(f"Os chips em {C.CHIPS_RGB_NDSM} tem {nb} bandas (esperadas 4)")
        print(f"   {os.path.basename(imgs[0])}: {nb} bandas -> OK")
        return True
    return False


def main():
    arcpy.env.overwriteOutput = True
    print("Verificacao dos ortomosaicos:")
    verificar_ortos()
    if chips_existem():
        return
    m = C.carregar("07_exportar_chips.py")
    m.ORTOMOSAICO = C.ORTO_RGB_NDSM
    m.PASTA_SAIDA = C.CHIPS_RGB_NDSM
    m.SCRIPT_TREINO = None
    m.APAGAR_SE_EXISTIR = True          # apaga uma exportacao incompleta anterior
    m.FATOR_PARALELO = C.FATOR_PARALELO
    m.arcpy.env.parallelProcessingFactor = C.FATOR_PARALELO   # o 07 aplica-o ao ser importado
    print(f"Exportacao RGB + nDSM | ortomosaico {m.ORTOMOSAICO} | edificios {m.EDIFICIOS} | "
          f"{m.TILE} px, passo {m.STRIDE} | saida {m.PASTA_SAIDA}", flush=True)
    rel = m.Relatorio()
    try:
        m.main(rel)
    except Exception:
        rel()
        rel("ERRO - execucao interrompida")
        rel(traceback.format_exc())
        destino = m.PASTA_SAIDA if os.path.isdir(m.PASTA_SAIDA) else os.path.dirname(m.PASTA_SAIDA)
        rel.gravar(os.path.join(destino, "exportacao_relatorio_ERRO.txt"))
        raise
    n = len(glob.glob(os.path.join(C.CHIPS_RGB_NDSM, "images", "*.tif")))
    print(f"Chips exportados: {n} (nas outras fases: 16 508)")


if __name__ == "__main__":
    main()
