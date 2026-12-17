# -*- coding: utf-8 -*-
r"""
09_avaliar_modelos_MDS.py  (ArcGIS Pro 3.6) - FASE B (4 bandas + MDS)

Avalia a U-Net ResNet-50 com MDS nas 3 ortos de teste da 126 (126-I-3, 126-II-3, 126-IV-1)
com o 09_avaliar_modelos.py ORIGINAL: mesmas ortos com 256 m de contexto e bordas espelhadas,
mesma limpeza e regularizacao, mesmas metricas ao pixel e por objeto e mesmas referencias
("edicao" e "fotogrametria") das fases A e C.

Grupo "faseD_mds": modelo de PASTA_MODELOS_MDS no ortomosaico com o MDS (5 bandas).
Resultados em AVAL_MDS (D:\DL\Avaliacao\126_Construcao_mds): tabela_comparativa.txt,
metricas_pixel.csv, metricas_objeto.csv, metricas_por_area.csv, log_avaliacao.txt,
classificacoes e poligonos.gdb. As classificacoes ja feitas sao reaproveitadas, por
isso pode-se correr outra vez depois de uma interrupcao.

Correr no Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO, sem treinos na GPU),
na pasta 01_Construcoes\2_5bandas_MDS:
    python 09_avaliar_modelos_MDS.py
"""
import os

import comum_MDS as C


def main():
    modelos = C.modelos_mds_da_fase_d()
    if not modelos:
        raise RuntimeError(f"Ainda nao ha modelos MDS em {C.PASTA_MODELOS_MDS} (correr o 08_treinar_modelos_MDS.py)")
    if not os.path.exists(C.ORTO_MDS):
        raise FileNotFoundError(f"{C.ORTO_MDS} (correr o 00_Ortomosaico\\04_Adiciona_MDS.py)")

    os.makedirs(C.AVAL_MDS, exist_ok=True)
    m = C.carregar("09_avaliar_modelos.py")
    m.GRUPOS = [(C.GRUPO_MDS, C.PASTA_MODELOS_MDS, C.ORTO_MDS)]
    m.MODELOS = modelos
    m.PASTA_AVALIACAO = C.AVAL_MDS
    m.FICHEIRO_LOG = os.path.join(C.AVAL_MDS, "log_avaliacao.txt")
    m.GDB = os.path.join(C.AVAL_MDS, "poligonos.gdb")
    m.MODO_TESTE = False
    print(f"Avaliacao FASE B (MDS) | modelos {m.MODELOS} | ortos {m.ORTOS_TESTE} | saida {m.PASTA_AVALIACAO}",
          flush=True)
    m.main()


if __name__ == "__main__":
    main()
