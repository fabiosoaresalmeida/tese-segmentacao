# -*- coding: utf-8 -*-
r"""
1_verificar_orto_rgb_ndsm.py - confirma o ortomosaico RGB + nDSM da 126 antes de exportar
os chips:

  126_RGB_nDSM.tif = bandas 1-3 do 126 RGB + banda 5 (nDSM em 8 bits) do 126_nDSM_5bandas_v2.tif

O ficheiro foi feito pelo 00_Ortomosaico\04b_Adiciona_nDSM_RGB.py; este script NAO o cria,
so o verifica:
  - 4 bandas de 8 bits;
  - mesmo pixel, sistema, extensao e grelha do 126 RGB;
  - numa amostra central de 500 x 500 px: bandas 1-3 iguais as do 126 RGB e banda 4 igual
    a banda 5 do ficheiro de 5 bandas;
  - a banda 4 (nDSM) nao e constante na amostra (nDSM vazio ou mal copiado).

Correr no Python Command Prompt do ArcGIS Pro:
    python 1_verificar_orto_rgb_ndsm.py
"""
print("a carregar o arcpy...", flush=True)
import arcpy
import numpy as np

import comum_todas_rgb_ndsm as C


def descrever(nome, r):
    print(f"   {nome:<12}: {r.bandCount} bandas | {r.pixelType} | {r.width} x {r.height} | "
          f"pixel {r.meanCellWidth} | {r.spatialReference.name}")


def main():
    for f in (C.ORTO_RGB_NDSM, C.ORTO_126_RGB, C.ORTO_5BANDAS):
        if not arcpy.Exists(f):
            raise FileNotFoundError(f"Nao existe: {f}"
                                    + (" (criar com o 00_Ortomosaico\\04b_Adiciona_nDSM_RGB.py)"
                                       if f == C.ORTO_RGB_NDSM else ""))
    rn, rgb, r5 = arcpy.Raster(C.ORTO_RGB_NDSM), arcpy.Raster(C.ORTO_126_RGB), arcpy.Raster(C.ORTO_5BANDAS)
    descrever("RGB + nDSM", rn)
    descrever("RGB", rgb)
    descrever("5 bandas", r5)

    erros = []
    if rn.bandCount != C.N_BANDAS:
        erros.append(f"tem {rn.bandCount} bandas (esperadas {C.N_BANDAS})")
    if rn.pixelType != "U8":
        erros.append(f"pixel {rn.pixelType} (esperado U8)")
    if abs(rn.meanCellWidth - rgb.meanCellWidth) > 1e-6:
        erros.append("pixel diferente do 126 RGB")
    if rn.spatialReference.name != rgb.spatialReference.name:
        erros.append("sistema de coordenadas diferente do 126 RGB")
    if (rn.width, rn.height) != (rgb.width, rgb.height) or \
            abs(rn.extent.XMin - rgb.extent.XMin) > 0.01 or abs(rn.extent.YMin - rgb.extent.YMin) > 0.01:
        erros.append("extensao ou grelha diferente do 126 RGB")

    if not erros:
        n = 500
        x = rgb.extent.XMin + (rgb.width // 2 - n // 2) * rgb.meanCellWidth
        y = rgb.extent.YMin + (rgb.height // 2 - n // 2) * rgb.meanCellHeight
        p = arcpy.Point(x, y)
        an = arcpy.RasterToNumPyArray(C.ORTO_RGB_NDSM, p, n, n)
        a3 = arcpy.RasterToNumPyArray(C.ORTO_126_RGB, p, n, n)
        a5 = arcpy.RasterToNumPyArray(C.ORTO_5BANDAS, p, n, n)
        if not np.array_equal(an[:3], a3):
            erros.append("as bandas 1-3 nao sao iguais as do 126 RGB na amostra central")
        else:
            print("   amostra central 500 x 500: bandas 1-3 iguais as do 126 RGB")
        if not np.array_equal(an[3], a5[C.BANDA_NDSM_5B - 1]):
            erros.append(f"a banda 4 nao e igual a banda {C.BANDA_NDSM_5B} do ficheiro de 5 bandas")
        else:
            print(f"   amostra central 500 x 500: banda 4 igual a banda {C.BANDA_NDSM_5B} do ficheiro de 5 bandas")
        b4 = an[3]
        print(f"   nDSM na amostra: min {int(b4.min())} | max {int(b4.max())} | media {b4.mean():.1f} | "
              f"{100 * np.mean(b4 > 0):.1f} % dos pixeis acima de 0 (0,157 m por nivel)")
        if b4.min() == b4.max():
            erros.append("a banda 4 (nDSM) e constante na amostra central")

    if erros:
        raise RuntimeError(f"{C.ORTO_RGB_NDSM}: " + "; ".join(erros))
    print("   OK - ortomosaico RGB + nDSM pronto.")


if __name__ == "__main__":
    main()
