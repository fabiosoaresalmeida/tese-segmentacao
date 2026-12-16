"""
3d_diagnostico_sobreposicoes_442.py  (ArcGIS Pro 3.6) - SO LEITURA, nao altera nada

Diagnostico das sobreposicoes que o 3a_rotulos_ocupacao_442.py deixar (usar so se o 3a avisar).
As shapes da 442 vem de uma conversao DGN->SHP; suspeita: poligonos "ilha" desenhados por
cima de outro poligono sem buraco (ex.: vinha dentro de arvoredo), ou poligonos duplicados.

1. Rotulos: em que pares de classes caem as zonas de verif_sobreposicoes.
2. Shapes originais (a_vegetacao, a_hidro, a_constr): sobreposicoes dentro da propria shape,
   por pares de 'source'.
3. A_Clareira e A_Limite_de_arrozal (fora do mapeamento): que area deles fica tapada por
   outros poligonos (se ficar, essa area sai como a classe de baixo e nao como Sem_representacao).

Saida: diagnostico_sobreposicoes_442.txt na pasta dos rotulos.
"""
import os
from collections import defaultdict

import arcpy

PASTA = r"D:\Users\Cap_Almeida\Projeto\442\442_OcupacaoSolo\rotulos_ocupacao"
ROTULOS = os.path.join(PASTA, "rotulos_ocupacao.shp")
SOBREPOSICOES = os.path.join(PASTA, "rotulos.gdb", "verif_sobreposicoes")
SHP = r"D:\Users\Cap_Almeida\Projeto\M888_SHP\SHP\Conversoes_DGN2SHP\442"
VEG = os.path.join(SHP, "a_vegetacao_442.shp")
HIDRO = os.path.join(SHP, "a_hidro_442.shp")
CONSTR = os.path.join(SHP, "a_constr_442.shp")
SAIDA = os.path.join(PASTA, "diagnostico_sobreposicoes_442.txt")

arcpy.env.overwriteOutput = True
linhas = []


def log(s=""):
    print(s)
    linhas.append(s)


def mem(nome):
    return os.path.join("memory", nome)


def pares(fc_sob, fc_cls, campo, titulo):
    """Para cada zona de sobreposicao, que valores de 'campo' a cobrem (area por combinacao)."""
    if int(arcpy.management.GetCount(fc_sob)[0]) == 0:
        log(f"\n{titulo}: sem sobreposicoes")
        return
    s = mem("sob")
    arcpy.management.CopyFeatures(fc_sob, s)
    arcpy.management.AddField(s, "id_sob", "LONG")
    with arcpy.da.UpdateCursor(s, ["OID@", "id_sob"]) as cur:
        for oid, _ in cur:
            cur.updateRow([oid, oid])
    inter = mem("inter")
    arcpy.analysis.PairwiseIntersect([s, fc_cls], inter, "ALL")
    grupos, area = defaultdict(list), {}
    with arcpy.da.SearchCursor(inter, ["id_sob", campo, "SHAPE@AREA"]) as cur:
        for i, cl, a in cur:
            grupos[i].append(str(cl))
            area[i] = max(area.get(i, 0.0), a or 0.0)
    agg, n = defaultdict(float), defaultdict(int)
    for i, cls in grupos.items():
        k = " + ".join(sorted(cls))
        agg[k] += area[i]
        n[k] += 1
    log(f"\n{titulo}: {len(grupos)} zonas, {sum(area.values()) / 1e4:.2f} ha")
    for k, v in sorted(agg.items(), key=lambda x: -x[1])[:25]:
        log(f"  {v / 1e4:9.3f} ha  {n[k]:6d} zonas  {k}")


def cobertura(fc, valor, outras, titulo):
    """Area dos poligonos source=valor tapada por poligonos de outras classes."""
    sel = mem("sel")
    arcpy.analysis.Select(fc, sel, f"source = '{valor}'")
    area_total = sum(a for (a,) in arcpy.da.SearchCursor(sel, ["SHAPE@AREA"]))
    log(f"\n{titulo}: {valor} = {area_total / 1e4:.2f} ha")
    for fo in outras:
        o = mem("outras")
        arcpy.analysis.Select(fo, o, f"source <> '{valor}'")
        inter = mem("inter_c")
        arcpy.analysis.PairwiseIntersect([sel, o], inter, "ALL")
        campo = [f.name for f in arcpy.ListFields(inter) if f.name.lower().startswith("source")][-1]
        agg = defaultdict(float)
        for cl, a in arcpy.da.SearchCursor(inter, [campo, "SHAPE@AREA"]):
            agg[cl] += a or 0.0
        if not agg:
            log(f"  {os.path.basename(fo)}: nada por cima")
        for cl, a in sorted(agg.items(), key=lambda x: -x[1]):
            log(f"  {a / 1e4:9.3f} ha ({100 * a / area_total:5.1f}%)  tapado por {cl} ({os.path.basename(fo)})")


log("DIAGNOSTICO DAS SOBREPOSICOES - FOLHA 442")
log("=" * 60)

log("\n1. ROTULOS (verif_sobreposicoes x rotulos_ocupacao)")
pares(SOBREPOSICOES, ROTULOS, "nome", "Rotulos")

log("\n2. SHAPES ORIGINAIS (sobreposicoes dentro da propria shape)")
for fc in (VEG, HIDRO, CONSTR):
    so = mem("so")
    arcpy.analysis.CountOverlappingFeatures(fc, so, 2)
    pares(so, fc, "source", os.path.basename(fc))

log("\n3. CLASSES FORA DO MAPEAMENTO TAPADAS POR OUTRAS")
cobertura(VEG, "A_Clareira", [VEG, HIDRO], "Clareira")
cobertura(HIDRO, "A_Limite_de_arrozal", [VEG, HIDRO], "Arrozal")

with open(SAIDA, "w", encoding="utf-8") as f:
    f.write("\n".join(linhas) + "\n")
print(f"\n-> {SAIDA}")
os._exit(0)
