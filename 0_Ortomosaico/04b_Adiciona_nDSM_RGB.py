# -*- coding: utf-8 -*-
r"""
04b_Adiciona_nDSM_RGB.py  (ArcGIS Pro 3.6)

Acrescenta ao ortomosaico RGB (3 bandas) a banda do nDSM EXATAMENTE como foi usada nos
treinos da fase C (construcoes): a 5.a banda do 126_nDSM_5bandas_v2.tif (nDSM em 8 bits: metros limitados
a 0-40 m e escalados para 0-255, ou seja 0,157 m por nivel). Nao se refaz o nDSM a partir
da DGT: copia-se a banda ja existente, para ser identica a dos treinos.

Resultado: 126_RGB_nDSM.tif com 4 bandas (R, G, B, nDSM), 8 bits, na mesma grelha que o
ortomosaico RGB. Serve para a variante "RGB + nDSM" (sem o NIR).

Verificacoes no fim:
  - grelha, extensao, celula e sistema iguais aos do ortomosaico RGB;
  - 4 bandas, 8 bits;
  - bandas 1-3 iguais as do RGB e banda 4 igual a banda 5 do ficheiro de 5 bandas
    (pontos aleatorios).

Requisitos: ArcGIS Pro 3.6 (arcpy), extensao Spatial Analyst.
Correr no Python Command Prompt do ArcGIS Pro:  python 04b_Adiciona_nDSM_RGB.py
"""
import os
import random

import arcpy

# ======================================================================
#  CONFIG - alterar so aqui
# ======================================================================
CONFIG = {
    # ortomosaico RGB (3 bandas) - o da fase D (construcoes)
    "orto_rgb": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126.tif",
    # ortomosaico de 5 bandas da fase C (R, G, B, NIR, nDSM em 8 bits)
    "orto_5bandas": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126_ndsm\126_nDSM_5bandas_v2.tif",
    "banda_ndsm": 5,
    "pasta_saida": r"D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126_ndsm",
    "nome_saida": "126_RGB_nDSM.tif",
    "n_pontos_verificacao": 20,
    "apagar_intermedios": False,
}
# ======================================================================


def params_sr(sr):
    return (sr.GCS.datumName if sr.GCS else None, sr.projectionName,
            round(sr.centralMeridian, 6), round(sr.latitudeOfOrigin, 6),
            round(sr.falseEasting, 3), round(sr.falseNorthing, 3),
            round(sr.scaleFactor, 8), sr.linearUnitName)


def valor(raster, x, y, banda):
    v = arcpy.management.GetCellValue(raster, f"{x} {y}", str(banda)).getOutput(0)
    return None if v in ("NoData", "") else float(v)


def main():
    c = CONFIG
    for f in (c["orto_rgb"], c["orto_5bandas"]):
        if not arcpy.Exists(f):
            raise SystemExit(f"Nao existe: {f}")
    arcpy.env.overwriteOutput = True
    os.makedirs(c["pasta_saida"], exist_ok=True)

    rgb = arcpy.Raster(c["orto_rgb"])
    r5 = arcpy.Raster(c["orto_5bandas"])
    print(f"RGB: {rgb.bandCount} bandas | {rgb.pixelType} | celula {rgb.meanCellWidth} | {rgb.spatialReference.name}")
    print(f"5 bandas: {r5.bandCount} bandas | {r5.pixelType} | celula {r5.meanCellWidth} | {r5.spatialReference.name}")
    if rgb.bandCount != 3 or rgb.pixelType != "U8":
        raise SystemExit("O ortomosaico RGB devia ter 3 bandas de 8 bits")
    if r5.bandCount < c["banda_ndsm"] or r5.pixelType != "U8":
        raise SystemExit("O ficheiro de 5 bandas devia ter a banda do nDSM em 8 bits")

    e1, e2 = rgb.extent, r5.extent
    igual = (all(abs(a - b) < 1e-6 for a, b in zip((e1.XMin, e1.YMin, e1.XMax, e1.YMax),
                                                  (e2.XMin, e2.YMin, e2.XMax, e2.YMax)))
             and abs(rgb.meanCellWidth - r5.meanCellWidth) < 1e-9
             and params_sr(rgb.spatialReference) == params_sr(r5.spatialReference))
    print(f"Mesma grelha, extensao e sistema -> {'OK' if igual else 'DIFERENTE'}")
    if not igual:
        raise SystemExit("As grelhas diferem; a banda do nDSM nao pode ser copiada sem realinhar")

    arcpy.CheckOutExtension("Spatial")
    banda = os.path.join(c["pasta_saida"], "nDSM_banda.tif")
    saida = os.path.join(c["pasta_saida"], c["nome_saida"])
    with arcpy.EnvManager(snapRaster=c["orto_rgb"], cellSize=c["orto_rgb"], extent=c["orto_rgb"],
                          compression="LZW"):
        print(f"A extrair a banda {c['banda_ndsm']} do ficheiro de 5 bandas (copia exata, 8 bits)...")
        ext = arcpy.sa.ExtractBand(c["orto_5bandas"], [c["banda_ndsm"]])
        arcpy.management.CopyRaster(ext, banda, pixel_type="8_BIT_UNSIGNED",
                                    nodata_value="", scale_pixel_value="NONE")
        print("A juntar R, G, B + nDSM (composite bands)...")
        arcpy.management.CompositeBands([c["orto_rgb"], banda], saida)

    # ---- verificacao
    b = arcpy.Raster(saida)
    eb = b.extent
    print("\n" + "=" * 60 + "\nVERIFICACAO\n" + "=" * 60)
    print(f"Saida: {saida}")
    print(f"Bandas: {b.bandCount} (esperado 4) [{'OK' if b.bandCount == 4 else 'FALHA'}]")
    print(f"Pixel: {b.pixelType} [{'OK' if b.pixelType == 'U8' else 'FALHA'}]")
    print(f"Grelha igual ao RGB: [{'OK' if (abs(eb.XMin - e1.XMin) < 1e-6 and abs(eb.YMax - e1.YMax) < 1e-6 and abs(b.meanCellWidth - rgb.meanCellWidth) < 1e-9 and b.width == rgb.width and b.height == rgb.height) else 'FALHA'}]")
    print(f"Sistema: {b.spatialReference.name} [{'OK' if params_sr(b.spatialReference) == params_sr(rgb.spatialReference) else 'FALHA'}]")

    random.seed(1)
    cel = rgb.meanCellWidth
    n_ok = n_dif = 0
    tentativas = 0
    while n_ok + n_dif < c["n_pontos_verificacao"] and tentativas < 500:
        tentativas += 1
        x = e1.XMin + random.random() * (e1.XMax - e1.XMin)
        y = e1.YMin + random.random() * (e1.YMax - e1.YMin)
        x = e1.XMin + (int((x - e1.XMin) / cel) + 0.5) * cel
        y = e1.YMin + (int((y - e1.YMin) / cel) + 0.5) * cel
        ref = [valor(c["orto_rgb"], x, y, k) for k in (1, 2, 3)] + [valor(c["orto_5bandas"], x, y, c["banda_ndsm"])]
        out = [valor(saida, x, y, k) for k in (1, 2, 3, 4)]
        if all(v is None for v in ref):
            continue                       # fora da imagem (sem dados)
        if ref == out:
            n_ok += 1
        else:
            n_dif += 1
            print(f"  DIFERENTE em ({x:.1f}, {y:.1f}): esperado {ref} obtido {out}")
    print(f"Pontos iguais a origem (R, G, B e nDSM): {n_ok}/{n_ok + n_dif} "
          f"[{'OK' if n_dif == 0 and n_ok > 0 else 'FALHA'}]")
    if c["apagar_intermedios"]:
        arcpy.management.Delete(banda)
    print(f"\nConcluido: {saida}")


if __name__ == "__main__":
    main()
