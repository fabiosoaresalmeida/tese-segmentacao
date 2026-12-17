# 11b_Carta_442_ndsm

Avaliação na folha 442 dos modelos treinados na 126 **com nDSM** (4 bandas: R, G, B, nDSM),
com o ortomosaico `D:\Users\Cap_Almeida\Projeto\442\Ortomosaico\nDSM\442_RGB_nDSM.tif`. São cópias dos scripts de `11_Carta_442` em que só muda a
configuração (ortomosaico, modelos e pasta de avaliação), para comparar com a avaliação sem nDSM.

| Script | Base | Modelos | Resultados (`D:\DL\Avaliacao\`) |
|---|---|---|---|
| `1n_avaliar_construcoes_442_ndsm.py` | `1_avaliar_construcoes_442.py` | `D:\DL\Modelos\126_construcoes_rgb_ndsm_e50_pa` (U-Net R50 e R152, DeepLabV3 R101, SAMLoRA) | `442_construcoes_rgb_ndsm` (sem nDSM: `442_construcoes_rgb`) |
| `1bn_cobertura_construcoes_442_ndsm.py` | `1b_cobertura_construcoes_442.py` | cobertura e IoU 0,3 a partir da gdb do 1n | `442_construcoes_rgb_ndsm\cobertura` |
| `2n_avaliar_rviaria_442_ndsm.py` | `2_avaliar_rviaria_442.py` | MTRE rede viária e ferrovia de `126_RViaria_RGB_nDSM` (sem U-Net) | `442_RViaria_RGB_nDSM` (sem nDSM: `442_RViaria_RGB`) |
| `3n_avaliar_ocupacao_442_ndsm.py` | `3b_avaliar_ocupacao_442.py` | deeplabv3_r50_rgb_ndsm, samlora_rgb_ndsm, unet_r50_rgb_ndsm de `126_ocupacao_RGB_nDSM`, com TTA | `442_ocupacao_RGB_nDSM_TTA` (sem nDSM: `442_ocupacao_RGB_TTA`) |
| `9n_cadeia_442_ndsm.py` | `9_cadeia_442.py` | corre os quatro acima e o `3c_agregacoes_ocupacao_442.py` com a pasta `442_ocupacao_RGB_nDSM_TTA` | `log_cadeia_442_ndsm.txt` |
| `comum_442.py`, `3c_agregacoes_ocupacao_442.py` | cópias de `11_Carta_442` | funções comuns e agregações (sem alterações) | — |

Notas:
- A pasta tem a sua cópia do `comum_442.py` e do `3c_agregacoes_ocupacao_442.py` (iguais aos de `11_Carta_442`):
  os scripts correm dentro desta pasta. Se o `comum_442.py` mudar em `11_Carta_442`, copiá-lo de novo.
- O 9n verifica, antes de arrancar, que o ortomosaico tem 4 bandas e que as pastas dos MTRE têm o `.emd`.
- Referência, classes, métricas, pós-processamento e blocos são os de `11_Carta_442`.
