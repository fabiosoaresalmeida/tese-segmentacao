# -*- coding: utf-8 -*-
r"""
4_avaliar_rgb_ndsm_TTA.py - avalia os modelos de TODAS AS CLASSES treinados com RGB + nDSM,
com o 55_avaliar_todas_classes_TTA.py ORIGINAL, mudando so o ortomosaico (126_RGB_nDSM), os
modelos e a pasta de saida. Mesmas 3 ortos de teste (126-I-3, 126-II-4, 126-IV-3), mesma
referencia (rotulos_teste.shp do 52), mesmo contexto de 256 m, mesma TTA, mesmas metricas e
mesmos agrupamentos (completa, generalizada, rede_viaria, ocupacao sem construcoes e vias...).

O 55 confirma que cada modelo foi treinado com as mesmas 4 bandas do ortomosaico. Atencao: o
modelo RGB + NIR tambem tem 4 bandas, por isso a protecao contra o ortomosaico errado e o
proprio caminho (ORTO_RGB_NDSM no comum) e a pasta dos modelos.

Os modelos ainda sem .emd sao saltados com um aviso: pode correr antes de todos os treinos
acabarem e voltar a correr no fim (as classificacoes feitas sao reutilizadas).

Resultados em D:\DL\Avaliacao\126_todas_classes_rgb_ndsm_TTA (tabela_comparativa.txt, CSV,
matrizes, log). A comparacao com RGB + NIR e com RGB e feita pelo ..\5_Avaliacao_Figuras\56_comparar_bandas.py.

Correr no Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO):
    python 4_avaliar_rgb_ndsm_TTA.py
    python 4_avaliar_rgb_ndsm_TTA.py --cpu        (sempre no CPU, ex.: com um treino na GPU)
"""
import os

import comum_todas_rgb_ndsm as C


def main():
    if not os.path.exists(C.ORTO_RGB_NDSM):
        raise FileNotFoundError(C.ORTO_RGB_NDSM)
    feitos = C.modelos_treinados(C.PASTA_MODELOS)
    if not feitos:
        raise RuntimeError(f"Ainda nao ha modelos RGB + nDSM em {C.PASTA_MODELOS} (correr o 3_treinar_rgb_ndsm.py)")
    m = C.carregar("55_avaliar_todas_classes_TTA.py")
    m.ORTOMOSAICO = C.ORTO_RGB_NDSM
    m.MODELOS_PASTA = C.PASTA_MODELOS
    m.MODELOS = [(rot + C.SUFIXO, os.path.join(C.PASTA_MODELOS, pasta), {}, m.ARGS_V2_TTA)
                 for pasta, rot in C.MODELOS.items()]
    m.REFAZER = []
    m.PASTA_AVALIACAO = C.AVAL
    m.FICHEIRO_LOG = os.path.join(C.AVAL, "log_avaliacao.txt")
    m.MODO_TESTE = False
    print(f"Avaliacao RGB + nDSM (TTA) | ortomosaico {m.ORTOMOSAICO} | modelos {[x[0] for x in m.MODELOS]} | "
          f"treinados: {feitos} | saida {m.PASTA_AVALIACAO}", flush=True)
    m.main()


if __name__ == "__main__":
    main()
