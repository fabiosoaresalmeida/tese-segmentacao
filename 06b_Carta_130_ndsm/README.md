# 06b_Carta_130_ndsm

Avaliação na folha 130 dos modelos treinados na 126 **com nDSM** (5 bandas: R, G, B, NIR, nDSM),
com o ortomosaico `D:\Users\Cap_Almeida\Projeto\130\Ortomosaico\nDSM\130_RGBNIR_nDSM.tif`. São cópias dos scripts de `06_Carta_130` em que só muda a
configuração (ortomosaico, modelos e pasta de avaliação), para comparar com a avaliação sem nDSM.

| Script | Base | Modelos | Resultados (`D:\DL\Avaliacao\`) |
|---|---|---|---|
| `1n_avaliar_construcoes_130_ndsm.py` | `1_avaliar_construcoes_130.py` | `D:\DL\Modelos\126_construcoes_ndsm` (U-Net R50 e R152, DeepLabV3 R101, SAMLoRA) | `130_construcoes_ndsm` (sem nDSM: `130_construcoes`) |
| `1bn_cobertura_construcoes_130_ndsm.py` | `1b_cobertura_construcoes_130.py` | cobertura e IoU 0,3 a partir da gdb do 1n | `130_construcoes_ndsm\cobertura` |
| `2n_avaliar_rviaria_130_ndsm.py` | `2_avaliar_rviaria_130.py` | MTRE rede viária e ferrovia de `126_RViaria_nDSM` (sem U-Net) | `130_RViaria_nDSM` (sem nDSM: `130_RViaria`) |
| `3n_avaliar_ocupacao_130_ndsm.py` | `3b_avaliar_ocupacao_130.py` | deeplabv3_r50_ndsm, samlora_ndsm de `126_ocupacao_nDSM`, com TTA | `130_ocupacao_nDSM_TTA` (sem nDSM: `130_ocupacao_TTA`) |
| `9n_cadeia_130_ndsm.py` | `9_cadeia_130.py` | corre os quatro acima e o `3c_agregacoes_ocupacao_130.py` com a pasta `130_ocupacao_nDSM_TTA` | `log_cadeia_130_ndsm.txt` |
| `comum_130.py`, `3c_agregacoes_ocupacao_130.py` | cópias de `06_Carta_130` | funções comuns e agregações (sem alterações) | — |

Notas:
- A pasta tem a sua cópia do `comum_130.py` e do `3c_agregacoes_ocupacao_130.py` (iguais aos de `06_Carta_130`):
  os scripts correm dentro desta pasta. Se o `comum_130.py` mudar em `06_Carta_130`, copiá-lo de novo.
- O 9n verifica, antes de arrancar, que o ortomosaico tem 5 bandas e que as pastas dos MTRE têm o `.emd`.
- Referência, classes, métricas, pós-processamento e blocos são os de `06_Carta_130`.
