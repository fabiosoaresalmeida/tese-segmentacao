# -*- coding: utf-8 -*-
r"""
3_treinar_rgb_ndsm.py - treina os modelos de TODAS AS CLASSES com RGB + nDSM, com o
54_treinar_todas_classes.py ORIGINAL, mudando so os chips (RGB + nDSM) e a pasta dos modelos.
Regras iguais as dos outros modelos de todas as classes: SAMLoRA (ViT-B), DeepLabV3 e U-Net
(ResNet-50), batch 8 (4 e 2 se faltar memoria), ate 50 epocas com paragem antecipada pela
perda de validacao, LR 2e-4, 10 % de validacao, FREEZE_MODEL, class_balancing,
ignore_classes [0], chip 256.

Como no modelo RGB + NIR, ha 4 bandas: a 1.a camada e adaptada e os pesos da 4.a banda (aqui o
nDSM) comecam aleatorios (WEIGHT_INIT = None no 54). E a comparacao mais direta: os dois
modelos so diferem no conteudo da 4.a banda.

Os modelos ja treinados (pasta com .emd) sao saltados: pode voltar a correr depois de uma
interrupcao. Antes de treinar confirma que os chips tem 4 bandas.

Correr no Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO, GPU livre):
    python 3_treinar_rgb_ndsm.py
"""
import os

import comum_todas_rgb_ndsm as C


def main():
    feitos = C.modelos_treinados(C.PASTA_MODELOS)
    if len(feitos) == len(C.MODELOS):
        print(f"Todos os modelos RGB + nDSM ja treinados: {feitos} -> nada a fazer")
        return
    if not os.path.isdir(os.path.join(C.CHIPS, "images")):
        raise FileNotFoundError(f"Faltam os chips RGB + nDSM (correr o 2_exportar_chips_rgb_ndsm.py): {C.CHIPS}")
    nb = C.bandas_chips(C.CHIPS)
    if nb != C.N_BANDAS:
        raise RuntimeError(f"Os chips em {C.CHIPS} tem {nb} bandas (esperadas {C.N_BANDAS})")
    m = C.carregar("54_treinar_todas_classes.py")
    m.CHIPS = C.CHIPS
    m.PASTA_MODELOS = C.PASTA_MODELOS
    m.ORDEM = [n for n in m.ORDEM if n in C.MODELOS]
    print(f"Treino RGB + nDSM | chips {m.CHIPS} ({nb} bandas) | modelos {m.PASTA_MODELOS} | ordem {m.ORDEM} | "
          f"epocas ate {m.EPOCHS} | lr {m.LEARNING_RATE} | args '{m.ARGS_COMUNS}' | ja treinados: {feitos}",
          flush=True)
    m.main()
    feitos = C.modelos_treinados(C.PASTA_MODELOS)
    faltam = [n for n in m.ORDEM if n not in feitos]
    for n in feitos:
        print(f"   {n}: treinado com {C.bandas_emd(os.path.join(C.PASTA_MODELOS, n))} bandas")
    if faltam:
        raise RuntimeError(f"O treino terminou sem os modelos {faltam}; ver treino_todas_relatorio.txt "
                           f"em {C.PASTA_MODELOS}")


if __name__ == "__main__":
    main()
