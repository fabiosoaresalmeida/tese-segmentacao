# -*- coding: utf-8 -*-
r"""
08_treinar_modelos_MDS.py  (ArcGIS Pro 3.6) - FASE B (4 bandas + MDS)

Treina a U-Net ResNet-50 (o mesmo modelo das fases A e C) com R, G, B, NIR e o MDS em 8 bits
como 5.a banda, usando o 08_treinar_modelos_nDSM.py ORIGINAL (que tem o SALTAR_CONCLUIDOS) e
mudando so os chips, a pasta dos modelos e a lista de experiencias. Regras das fases A e C:
batch 8 (4 se faltar memoria), LR fixo 2e-4, 10 % de validacao, codificador congelado,
class_balancing, chip 256, 20 epocas sem paragem antecipada (EPOCAS e PARAGEM no comum_MDS.py).
Os pesos da banda extra sao inicializados sem pre-treino, como na banda do nDSM.

Se o modelo ja estiver concluido em PASTA_MODELOS_MDS, e saltado (pode-se correr outra vez
depois de uma interrupcao).

Registos em PASTA_MODELOS_MDS: log_treinos.txt, resumo_treinos.csv, epocas_treinos.csv.

Correr no Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO, GPU livre), na pasta
01_Construcoes\2_5bandas_MDS:
    python 08_treinar_modelos_MDS.py            treino completo
    python 08_treinar_modelos_MDS.py teste      1 epoca (verificacao)
ANTES DE CORRER: "CUDA - Sysmem Fallback Policy" = "Prefer No Sysmem Fallback" e
"Modo de Edicao Rapida" desativado (como nas fases A, C e D).
"""
import os
import sys
import glob

import comum_MDS as C


def main():
    teste = len(sys.argv) > 1 and sys.argv[1].lower() == "teste"
    imgs = glob.glob(os.path.join(C.CHIPS_MDS, "images", "*.tif"))
    if not imgs:
        raise FileNotFoundError(f"Faltam os chips MDS (correr o 07_exportar_chips_MDS.py): {C.CHIPS_MDS}")

    m = C.carregar("08_treinar_modelos_nDSM.py")
    m.PASTA_CHIPS = C.CHIPS_MDS
    m.PASTA_MODELOS = C.PASTA_MODELOS_MDS if not teste else os.path.join(C.PASTA_MODELOS_MDS, "_teste")
    m.FICHEIRO_LOG = os.path.join(m.PASTA_MODELOS, "log_treinos.txt")
    m.FICHEIRO_RESUMO = os.path.join(m.PASTA_MODELOS, "resumo_treinos.csv")
    m.FICHEIRO_EPOCAS = os.path.join(m.PASTA_MODELOS, "epocas_treinos.csv")
    m.MODO_TESTE = teste
    m.SALTAR_CONCLUIDOS = True
    m.EPOCAS = C.EPOCAS
    m.PARAGEM = C.PARAGEM
    m.EXPERIENCIAS = [
        (True, tipo, backbone, batches, m.ARGS_SAMLORA if tipo == "SAMLORA" else m.ARGS_CNN, m.LR, m.EPOCAS)
        for tipo, backbone, batches in C.MODELOS_FASE_D
    ]
    os.makedirs(m.PASTA_MODELOS, exist_ok=True)
    print(f"Treino FASE B (MDS) | {'MODO TESTE | ' if teste else ''}chips {m.PASTA_CHIPS} ({len(imgs)} imagens) | "
          f"modelos {m.PASTA_MODELOS} | {m.EPOCAS} epocas | paragem {m.PARAGEM}", flush=True)
    for e in m.EXPERIENCIAS:
        print(f"   {e[1]} {e[2]} | batch {e[3]} | lr {e[5]} | epocas {e[6]} | '{e[4]}'", flush=True)
    m.main()

    if not teste:
        feitos = C.modelos_mds_da_fase_d()
        print(f"Modelos MDS concluidos ({len(feitos)}/{len(C.MODELOS_FASE_D)}): {feitos}")
        if len(feitos) < len(C.MODELOS_FASE_D):
            print("ATENCAO: falta o modelo; ver log_treinos.txt e correr outra vez (os concluidos sao saltados)")


if __name__ == "__main__":
    main()
