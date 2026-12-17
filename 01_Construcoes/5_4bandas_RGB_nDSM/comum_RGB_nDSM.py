# -*- coding: utf-8 -*-
r"""
comum_RGB_nDSM.py - configuracao partilhada da FASE E (R, G, B + nDSM, sem o NIR) das construcoes.

Fase E: os MESMOS quatro modelos das fases C e D (U-Net ResNet-50 e ResNet-152, DeepLabV3
ResNet-101, SAMLoRA ViT-L), com as mesmas regras de treino (batch 8, LR fixo 2e-4, 10 % de
validacao, codificador congelado, class_balancing, chips 256 px com passo 128), com o
ortomosaico RGB + nDSM (4 bandas: R, G, B, nDSM em 8 bits). O nDSM e EXATAMENTE a banda 5
usada na fase C (0-40 m escalados para 0-255), copiada pelo 00_Ortomosaico\04b_Adiciona_nDSM_RGB.py.

Comparacoes que a fase E permite:
  E - D : efeito do nDSM quando NAO ha NIR     (RGB + nDSM  vs  RGB)
  C - E : efeito do NIR quando ja ha nDSM      (RGBI + nDSM vs  RGB + nDSM)
  E - A : RGB + nDSM vs RGBI (troca do NIR pelo nDSM)

Os scripts da fase E NAO alteram os originais: importam o 07, o 08 e o 09 das outras pastas,
mudam so a configuracao (ortomosaico, pastas, lista de modelos) e chamam o main() de cada
um. Assim os chips (mesmas posicoes e rotulos), o treino e as metricas sao os das outras fases.

Ordem (na pasta 01_Construcoes\5_4bandas_RGB_nDSM):
    python 07_exportar_chips_RGB_nDSM.py    verifica o ortomosaico e exporta os chips  (CPU, horas)
    python 08_treinar_modelos_RGB_nDSM.py   treino dos 4 modelos                       (GPU)
    python 09_avaliar_modelos_RGB_nDSM.py   avaliacao nas 3 ortos de teste             (GPU, ~2-3 h)
e depois, na pasta 01_Construcoes\6_Avaliacao_Figuras:
    python 15_comparar_RGB_nDSM.py          tabela A x C x D x E

Os scripts originais sao procurados nesta pasta e nas outras subpastas de 01_Construcoes
(07 em 1_4bandas_NIR, 08_nDSM em 3_5bandas_nDSM, 09 em 6_Avaliacao_Figuras).
"""
import os
import sys
import glob
import importlib.util

# ============================================================ CONFIGURACAO
PROJETO = r"D:\Users\Cap_Almeida\Projeto"
PASTA_SCRIPTS = os.path.dirname(os.path.abspath(__file__))   # esta pasta (5_4bandas_RGB_nDSM)
PASTA_CONSTRUCOES = os.path.dirname(PASTA_SCRIPTS)            # 01_Construcoes, com as subpastas das fases

# Ortomosaico RGB (3 bandas, so para verificar a grelha) e o RGB + nDSM (4 bandas),
# saida do 00_Ortomosaico\04b_Adiciona_nDSM_RGB.py.
ORTO_RGB = os.path.join(PROJETO, "126", "Ortomosaico_RGB", "126.tif")
ORTO_RGB_NDSM = os.path.join(PROJETO, "126", "Ortomosaico_RGB", "126_ndsm", "126_RGB_nDSM.tif")

# Chips (mesmos parametros das outras fases: 256 px, passo 128, 0,5 m)
CHIPS_RGB_NDSM = os.path.join(PROJETO, "126", "126_Construcoes", "Training", "rgb_ndsm_256_s128")

# Regime de treino. Igual ao da fase D (ate 50 epocas com paragem antecipada), para a
# comparacao E - D ser direta. Para o regime das fases A e C: EPOCAS = 20 e
# PARAGEM = "CONTINUE_TRAINING". Nota: na fase D a paragem antecipada cortou o U-Net
# ResNet-152 na epoca 11 (melhor epoca 6).
EPOCAS = 50
PARAGEM = "STOP_TRAINING"          # "CONTINUE_TRAINING" = faz sempre todas as epocas

# Pasta propria para cada regime, para nao misturar modelos
PASTA_MODELOS_RGB_NDSM = (
    r"D:\DL\Modelos\126_construcoes_rgb_ndsm" if (EPOCAS, PARAGEM) == (20, "CONTINUE_TRAINING")
    else rf"D:\DL\Modelos\126_construcoes_rgb_ndsm_e{EPOCAS}" + ("_pa" if PARAGEM == "STOP_TRAINING" else ""))

# Avaliacao da fase E (as das outras fases estao nos respetivos comum_*.py)
GRUPO_RGB_NDSM = "faseE_rgb_ndsm"
AVAL_RGB_NDSM = os.path.join(r"D:\DL\Avaliacao",
                             os.path.basename(PASTA_MODELOS_RGB_NDSM).replace("126_construcoes", "126_Construcao"))
AVAL_A = r"D:\DL\Avaliacao\126_Construcao"
AVAL_B = r"D:\DL\Avaliacao\126_Construcao_ndsm"

# Nucleos usados na exportacao dos chips
FATOR_PARALELO = "85%"

# Os quatro modelos das fases C e D: (tipo, backbone, batch sizes a tentar por ordem)
MODELOS_FASE_E = [
    ("DEEPLAB", "RESNET101", [8, 4]),
    ("UNET",    "RESNET50",  [8, 4]),
    ("SAMLORA", "VIT_L",     [8, 4, 2]),
    ("UNET",    "RESNET152", [8, 4]),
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


def modelos_rgb_ndsm():
    """Nomes das pastas dos modelos RGB + nDSM ja concluidos (com .dlpk)."""
    if not os.path.isdir(PASTA_MODELOS_RGB_NDSM):
        return []
    return sorted(os.path.basename(os.path.dirname(f))
                  for f in glob.glob(os.path.join(PASTA_MODELOS_RGB_NDSM, "*", "*.dlpk")))


def modelos_da_fase_e():
    """Dos modelos concluidos, os que correspondem aos 4 da fase E (o ultimo de cada)."""
    feitos = modelos_rgb_ndsm()
    escolhidos = []
    for tipo, backbone, _ in MODELOS_FASE_E:
        pref = f"{tipo.lower()}_{backbone.lower()}_b"
        c = [m for m in feitos if m.startswith(pref)]
        if c:
            escolhidos.append(c[-1])
    return escolhidos
