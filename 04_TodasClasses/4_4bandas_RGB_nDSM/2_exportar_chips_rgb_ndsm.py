# -*- coding: utf-8 -*-
r"""
2_exportar_chips_rgb_ndsm.py - exporta os chips de treino RGB + nDSM com o
53_exportar_chips_todas_classes.py ORIGINAL, mudando so o ortomosaico (126_RGB_nDSM) e a
pasta de saida. Rotulos de treino, mascara (13 ortos de treino), campo classe, 256 px,
passo 128, ALL_TILES: iguais aos dos outros modelos de todas as classes.

No fim confirma que os chips tem 4 bandas e compara o n.o de chips com o da exportacao de
4 bandas RGB + NIR (tem de ser o mesmo: so muda a imagem).

Se a pasta ja tiver uma exportacao completa (exportacao_chips_relatorio.txt), nao faz nada.
Uma exportacao interrompida (pasta sem relatorio) e apagada e feita de novo.

Corre no CPU: pode correr com um treino a decorrer na GPU.
Correr no Python Command Prompt do ArcGIS Pro:
    python 2_exportar_chips_rgb_ndsm.py
"""
import os
import glob
import traceback

import comum_todas_rgb_ndsm as C

RELATORIO = "exportacao_chips_relatorio.txt"


def contar_chips(pasta):
    return len(glob.glob(os.path.join(pasta, "images", "*.tif")))


def main():
    if os.path.exists(os.path.join(C.CHIPS, RELATORIO)):
        print(f"Chips RGB + nDSM ja exportados: {C.CHIPS} ({contar_chips(C.CHIPS)} chips)")
        return
    if not os.path.exists(C.ORTO_RGB_NDSM):
        raise FileNotFoundError(f"Falta o ortomosaico RGB + nDSM: {C.ORTO_RGB_NDSM}")
    m = C.carregar("53_exportar_chips_todas_classes.py")
    chips_ref = m.PASTA_SAIDA                    # a exportacao RGB + NIR, para comparar
    m.MOSAICO = C.ORTO_RGB_NDSM
    m.ROTULOS_TREINO = C.ROTULOS_TREINO
    m.MASCARA_TREINO = C.MASCARA_TREINO
    m.PASTA_SAIDA = C.CHIPS
    m.APAGAR_SAIDA_SE_EXISTIR = True             # so ha pasta aqui se uma exportacao anterior ficou a meio
    print(f"Exportacao RGB + nDSM | mosaico {m.MOSAICO} | rotulos {m.ROTULOS_TREINO} | "
          f"{m.TILE} px, passo {m.STRIDE} | saida {m.PASTA_SAIDA}", flush=True)
    rel = m.Relatorio()
    try:
        m.main(rel)
    except Exception:
        rel()
        rel("ERRO - execucao interrompida")
        rel(traceback.format_exc())
        destino = m.PASTA_SAIDA if os.path.isdir(m.PASTA_SAIDA) else os.path.dirname(m.PASTA_SAIDA)
        rel.gravar(os.path.join(destino, "exportacao_chips_relatorio_ERRO.txt"))
        raise

    # verificacoes finais
    nb = C.bandas_chips(C.CHIPS)
    n_novo, n_ref = contar_chips(C.CHIPS), contar_chips(chips_ref)
    print(f"Chips RGB + nDSM: {n_novo} | bandas por chip: {nb} | chips RGB + NIR ({chips_ref}): {n_ref}")
    if nb != C.N_BANDAS:
        raise RuntimeError(f"Os chips exportados tem {nb} bandas (esperadas {C.N_BANDAS})")
    if n_ref and n_novo != n_ref:
        print(f"AVISO: n.o de chips diferente do de RGB + NIR ({n_novo} vs {n_ref}) - verificar a mascara")


if __name__ == "__main__":
    main()
