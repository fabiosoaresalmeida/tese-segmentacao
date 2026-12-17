# -*- coding: utf-8 -*-
r"""
comum_MDS.py - configuracao partilhada da FASE B (R, G, B, NIR + MDS) das construcoes.

Fase B: teste da variante "4 bandas + MDS" (altitude absoluta em 8 bits, 5.a banda) com UM
so modelo, a U-Net ResNet-50, para comparar com as fases A (4 bandas) e B (4 bandas + nDSM).
Regras de treino iguais as das fases A e C (batch 8, LR fixo 2e-4, 10 % de validacao,
codificador congelado, class_balancing, chips 256 px com passo 128, 20 epocas SEM paragem
antecipada), para a comparacao ser direta. Os chips sao os mesmos (mesmas posicoes e mesmos
rotulos); so muda o ortomosaico.

Os scripts da fase B NAO alteram os originais: importam o 07, o 08 e o 09 das outras pastas,
mudam so a configuracao (ortomosaico, pastas, lista de modelos) e chamam o main() de cada
um. Assim os chips, o treino e as metricas sao exatamente os das fases A e C.

Ortomosaico de entrada: o 126_MDS.tif criado pelo 00_Ortomosaico\04_Adiciona_MDS.py
(4 bandas + MDS em 8 bits: DN = 1 + round((MDS - VMIN) / (VMAX - VMIN) x 254), 0 = sem dados;
escala em 126_MDS_escala.txt, 4,15 m por nivel na folha 126).

Ordem (na pasta 01_Construcoes\2_5bandas_MDS):
    python 07_exportar_chips_MDS.py    verifica o ortomosaico e exporta os chips   (CPU, horas)
    python 08_treinar_modelos_MDS.py   treino da U-Net ResNet-50                   (GPU, ~10 h)
    python 09_avaliar_modelos_MDS.py   avaliacao nas 3 ortos de teste              (GPU)
e depois, na pasta 01_Construcoes\6_Avaliacao_Figuras:
    python 14_comparar_MDS.py          tabela A (4 bandas) x B (nDSM) x D (MDS)

Os scripts originais sao procurados nesta pasta e nas outras subpastas de 01_Construcoes
(07 em 1_4bandas_NIR, 08_nDSM em 3_5bandas_nDSM, 09 em 6_Avaliacao_Figuras).
"""
import os
import sys
import glob
import importlib.util

# ============================================================ CONFIGURACAO
PROJETO = r"D:\Users\Cap_Almeida\Projeto"
PASTA_SCRIPTS = os.path.dirname(os.path.abspath(__file__))   # esta pasta (2_5bandas_MDS)
PASTA_CONSTRUCOES = os.path.dirname(PASTA_SCRIPTS)            # 01_Construcoes, com as subpastas das fases

# Ortomosaico de 4 bandas (R, G, B, NIR), so para verificar que o de 5 bandas tem a mesma grelha,
# e o ortomosaico com o MDS como 5.a banda (saida do 00_Ortomosaico\04_Adiciona_MDS.py).
ORTO_4BANDAS = os.path.join(PROJETO, "126", "Ortomosaico", "126.tif")
ORTO_MDS = os.path.join(PROJETO, "126", "Ortomosaico", "126_mds", "126_MDS.tif")

# Chips (mesmos parametros das fases A e C: 256 px, passo 128, 0,5 m)
CHIPS_MDS = os.path.join(PROJETO, "126", "126_Construcoes", "Training", "mds_256_s128")

# Regime de treino: o das fases A e C (20 epocas fixas, "CONTINUE_TRAINING").
# Se mudar, os modelos vao para uma pasta propria, para nao misturar regimes.
EPOCAS = 20
PARAGEM = "CONTINUE_TRAINING"      # "STOP_TRAINING" = paragem antecipada (como na fase D)

PASTA_MODELOS_MDS = (r"D:\DL\Modelos\126_construcoes_mds" if (EPOCAS, PARAGEM) == (20, "CONTINUE_TRAINING")
                     else rf"D:\DL\Modelos\126_construcoes_mds_e{EPOCAS}" + ("_pa" if PARAGEM == "STOP_TRAINING" else ""))

# Avaliacao da fase B e avaliacoes ja feitas das fases A e C (para a comparacao)
GRUPO_MDS = "faseD_mds"
AVAL_MDS = os.path.join(r"D:\DL\Avaliacao",
                        os.path.basename(PASTA_MODELOS_MDS).replace("126_construcoes", "126_Construcao"))
AVAL_A = r"D:\DL\Avaliacao\126_Construcao"
AVAL_B = r"D:\DL\Avaliacao\126_Construcao_ndsm"

# Nucleos usados na exportacao dos chips
FATOR_PARALELO = "85%"

# O modelo da fase B (o mesmo da fase C): (tipo, backbone, batch sizes a tentar por ordem)
MODELOS_FASE_D = [
    ("UNET", "RESNET50", [8, 4]),       # ~10 h
]
# ============================================================


def pastas_scripts():
    """Esta pasta, depois as outras subpastas de 01_Construcoes, depois a propria 01_Construcoes."""
    outras = sorted(d for d in glob.glob(os.path.join(PASTA_CONSTRUCOES, "*"))
                    if os.path.isdir(d) and os.path.abspath(d) != PASTA_SCRIPTS)
    return [PASTA_SCRIPTS] + outras + [PASTA_CONSTRUCOES]


def carregar(nome_ficheiro):
    """Importa um script original pelo nome do ficheiro, SEM o executar como programa
    (o bloco if __name__ == '__main__' nao corre). Procura-o em pastas_scripts()."""
    pastas = pastas_scripts()
    caminho = next((os.path.join(d, nome_ficheiro) for d in pastas
                    if os.path.exists(os.path.join(d, nome_ficheiro))), None)
    if caminho is None:
        raise FileNotFoundError(f"Nao encontrei o script original {nome_ficheiro} em {pastas}")
    pasta = os.path.dirname(caminho)
    if pasta not in sys.path:
        sys.path.insert(0, pasta)
    nome_modulo = "m_" + os.path.splitext(nome_ficheiro)[0]
    spec = importlib.util.spec_from_file_location(nome_modulo, caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"   carregado: {caminho}", flush=True)
    return mod


def modelos_mds():
    """Nomes das pastas dos modelos MDS ja concluidos (com .dlpk)."""
    if not os.path.isdir(PASTA_MODELOS_MDS):
        return []
    return sorted(os.path.basename(os.path.dirname(f))
                  for f in glob.glob(os.path.join(PASTA_MODELOS_MDS, "*", "*.dlpk")))


def modelos_mds_da_fase_d():
    """Dos modelos MDS concluidos, os que correspondem aos da fase B (o ultimo de cada)."""
    feitos = modelos_mds()
    escolhidos = []
    for tipo, backbone, _ in MODELOS_FASE_D:
        pref = f"{tipo.lower()}_{backbone.lower()}_b"
        c = [m for m in feitos if m.startswith(pref)]
        if c:
            escolhidos.append(c[-1])
    return escolhidos
