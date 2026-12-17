# -*- coding: utf-8 -*-
r"""
4_4bandas_RGB_nDSM/44_avaliar_RGB_nDSM.py - Avaliação dos MTRE com RGB + nDSM (4 bandas, sem NIR) contra os de 4 bandas e os só RGB.

Os pares de comparação medem o efeito de trocar o NIR pelo nDSM (4 bandas vs RGB + nDSM)
e o efeito do nDSM sem o NIR (RGB vs RGB + nDSM; o modelo de base fica na coluna
modelo_4b). As inferências de 4 bandas e RGB são reutilizadas das avaliações anteriores.

O código da avaliação (inferência com margem espelhada, vetorização nas versões bruto,
pos e centerline, e métricas por píxel, por píxel com tolerância e sobre os eixos) está
em 5_Avaliacao_Figuras/comum_avaliacao.py; aqui só se define a configuração.

Saídas em D:\DL\Avaliacao\126_RViaria_RGB_nDSM:
  parametros_, matriz_confusao_, pixel_tolerancia_, metricas_eixos_,
  completeness_classes_ e comparacao_<corrida>.csv
  <modelo>\corrida_<corrida>\  (eixos, máscaras e avaliacao.gdb de cada ortofoto)

Executar na linha de comandos (arcgispro-py3), a partir de qualquer pasta:
    python 44_avaliar_RGB_nDSM.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_Avaliacao_Figuras"))
import comum_avaliacao  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
# Pasta desta avaliação (CSV, pastas das corridas e inferências novas)
PASTA_AVAL = r"D:\DL\Avaliacao\126_RViaria_RGB_nDSM"
# Avaliações anteriores onde se procuram inferências (<modelo>\<folha>_classificado.tif)
# e recortes de ortomosaicos (ortos_mosaicos) já feitos, para não os repetir. Só são lidas.
PASTAS_REUTILIZAR = [r"D:\DL\Avaliacao\126_RViaria",
                     r"D:\DL\Avaliacao\126_RViaria_RGB"]
# Modelos desta corrida (nomes de MODELOS em comum_avaliacao.py). Os que ainda não
# estiverem treinados são saltados (com aviso).
AVALIAR = ["mtre_rede_viaria",
           "mtre_rede_viaria_rgb",
           "mtre_rede_viaria_rgb_ndsm",
           "mtre_ferrovia",
           "mtre_ferrovia_rgb",
           "mtre_ferrovia_rgb_ndsm"]
# Pares (modelo de base, modelo a comparar) para comparacao_<corrida>.csv: diferença
# das métricas sobre os eixos (TOTAL), modelo a comparar - modelo de base.
COMPARAR = [("mtre_rede_viaria", "mtre_rede_viaria_rgb_ndsm"),
            ("mtre_ferrovia", "mtre_ferrovia_rgb_ndsm"),
            ("mtre_rede_viaria_rgb", "mtre_rede_viaria_rgb_ndsm"),
            ("mtre_ferrovia_rgb", "mtre_ferrovia_rgb_ndsm")]

MODO_TESTE = False           # True = só a orto 126-I-2
REFAZER_INFERENCIA = False   # True para repetir a inferência mesmo que o raster exista

# ---------------------------------------------------------------------------
comum_avaliacao.correr(PASTA_AVAL, AVALIAR, PASTAS_REUTILIZAR, COMPARAR,
                       MODO_TESTE=MODO_TESTE, REFAZER_INFERENCIA=REFAZER_INFERENCIA)
