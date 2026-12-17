# -*- coding: utf-8 -*-
r"""
09_avaliar_modelos_RGB_nDSM.py  (ArcGIS Pro 3.6) - FASE E (R, G, B + nDSM)

Avalia os quatro modelos RGB + nDSM nas 3 ortos de teste da 126 (126-I-3, 126-II-3, 126-IV-1)
com o 09_avaliar_modelos.py ORIGINAL: mesmas ortos com 256 m de contexto e bordas espelhadas,
mesma limpeza e regularizacao, mesmas metricas ao pixel e por objeto e mesmas referencias
("edicao" e "fotogrametria") das outras fases.

Grupo "faseE_rgb_ndsm": modelos de PASTA_MODELOS_RGB_NDSM no ortomosaico RGB + nDSM (4 bandas).
Resultados em AVAL_RGB_NDSM (por omissao D:\DL\Avaliacao\126_Construcao_rgb_ndsm_e50_pa):
tabela_comparativa.txt, metricas_pixel.csv, metricas_objeto.csv, metricas_por_area.csv,
log_avaliacao.txt, classificacoes e poligonos.gdb. As classificacoes ja feitas sao
reaproveitadas, por isso pode-se correr outra vez depois de uma interrupcao.

Correr no Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO, sem treinos na GPU),
na pasta 01_Construcoes\5_4bandas_RGB_nDSM:
    python 09_avaliar_modelos_RGB_nDSM.py
"""
import os

import comum_RGB_nDSM as C


def main():
    modelos = C.modelos_da_fase_e()
    if not modelos:
        raise RuntimeError(f"Ainda nao ha modelos em {C.PASTA_MODELOS_RGB_NDSM} "
                           f"(correr o 08_treinar_modelos_RGB_nDSM.py)")
    if len(modelos) < len(C.MODELOS_FASE_E):
        print(f"ATENCAO: so {len(modelos)} dos {len(C.MODELOS_FASE_E)} modelos estao concluidos: {modelos}")
    if not os.path.exists(C.ORTO_RGB_NDSM):
        raise FileNotFoundError(f"{C.ORTO_RGB_NDSM} (correr o 00_Ortomosaico\\04b_Adiciona_nDSM_RGB.py)")

    os.makedirs(C.AVAL_RGB_NDSM, exist_ok=True)
    m = C.carregar("09_avaliar_modelos.py")
    m.GRUPOS = [(C.GRUPO_RGB_NDSM, C.PASTA_MODELOS_RGB_NDSM, C.ORTO_RGB_NDSM)]
    m.MODELOS = modelos
    m.PASTA_AVALIACAO = C.AVAL_RGB_NDSM
    m.FICHEIRO_LOG = os.path.join(C.AVAL_RGB_NDSM, "log_avaliacao.txt")
    m.GDB = os.path.join(C.AVAL_RGB_NDSM, "poligonos.gdb")
    m.MODO_TESTE = False
    print(f"Avaliacao FASE E (RGB + nDSM) | modelos {m.MODELOS} | ortos {m.ORTOS_TESTE} | saida {m.PASTA_AVALIACAO}",
          flush=True)
    m.main()


if __name__ == "__main__":
    main()
