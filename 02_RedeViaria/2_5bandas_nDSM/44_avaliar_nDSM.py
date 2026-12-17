# -*- coding: utf-8 -*-
r"""
2_5bandas_nDSM/44_avaliar_nDSM.py - Avaliação dos MTRE com nDSM (R, G, B, NIR, nDSM) contra os de 4 bandas.

Corrida oficial 20261127_111650, em 2_5bandas_nDSM/2_Avaliacao. Usa a mesma pasta da
avaliação de 4 bandas, de onde reutiliza as inferências.

O código da avaliação (inferência com margem espelhada, vetorização nas versões bruto,
pos e centerline, e métricas por píxel, por píxel com tolerância e sobre os eixos) está
em 5_Avaliacao_Figuras/comum_avaliacao.py; aqui só se define a configuração.

Saídas em D:\DL\Avaliacao\126_RViaria:
  parametros_, matriz_confusao_, pixel_tolerancia_, metricas_eixos_,
  completeness_classes_ e comparacao_<corrida>.csv
  <modelo>\corrida_<corrida>\  (eixos, máscaras e avaliacao.gdb de cada ortofoto)

Executar na linha de comandos (arcgispro-py3), a partir de qualquer pasta:
    python 44_avaliar_nDSM.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_Avaliacao_Figuras"))
import comum_avaliacao  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
# Pasta desta avaliação (CSV, pastas das corridas e inferências novas)
PASTA_AVAL = r"D:\DL\Avaliacao\126_RViaria"
# Avaliações anteriores onde se procuram inferências (<modelo>\<folha>_classificado.tif)
# e recortes de ortomosaicos (ortos_mosaicos) já feitos, para não os repetir. Só são lidas.
PASTAS_REUTILIZAR = []
# Modelos desta corrida (nomes de MODELOS em comum_avaliacao.py). Os que ainda não
# estiverem treinados são saltados (com aviso).
AVALIAR = ["mtre_rede_viaria",
           "mtre_rede_viaria_ndsm",
           "mtre_ferrovia",
           "mtre_ferrovia_ndsm"]
# Pares (modelo de base, modelo a comparar) para comparacao_<corrida>.csv: diferença
# das métricas sobre os eixos (TOTAL), modelo a comparar - modelo de base.
COMPARAR = [("mtre_rede_viaria", "mtre_rede_viaria_ndsm"),
            ("mtre_ferrovia", "mtre_ferrovia_ndsm")]

MODO_TESTE = False           # True = só a orto 126-I-2
REFAZER_INFERENCIA = False   # True para repetir a inferência mesmo que o raster exista

# ---------------------------------------------------------------------------
comum_avaliacao.correr(PASTA_AVAL, AVALIAR, PASTAS_REUTILIZAR, COMPARAR,
                       MODO_TESTE=MODO_TESTE, REFAZER_INFERENCIA=REFAZER_INFERENCIA)
