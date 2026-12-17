# 07b_Carta_178_ndsm

Avaliação na folha 178 dos modelos treinados na 126 **com nDSM** (4 bandas: R, G, B, nDSM),
com o ortomosaico `D:\Users\Cap_Almeida\Projeto\178\Ortomosaico\nDSM\178_05m_RGB_nDSM.tif`. São cópias dos scripts de `07_Carta_178` em que só muda a
configuração (ortomosaico, modelos e pasta de avaliação), para comparar com a avaliação sem nDSM.

| Script | Base | Modelos | Resultados (`D:\DL\Avaliacao\`) |
|---|---|---|---|
| `1n_avaliar_construcoes_178_ndsm.py` | `1_avaliar_construcoes_178.py` | `D:\DL\Modelos\126_construcoes_rgb_ndsm_e50_pa` (U-Net R50 e R152, DeepLabV3 R101, SAMLoRA) | `178_construcoes_rgb_ndsm` (sem nDSM: `178_construcoes`) |
| `1bn_cobertura_construcoes_178_ndsm.py` | `1b_cobertura_construcoes_178.py` | cobertura e IoU 0,3 a partir da gdb do 1n | `178_construcoes_rgb_ndsm\cobertura` |
| `2n_avaliar_rviaria_178_ndsm.py` | `2_avaliar_rviaria_178.py` | MTRE rede viária e ferrovia de `126_RViaria_RGB_nDSM` (sem U-Net) | `178_RViaria_RGB_nDSM` (sem nDSM: `178_RViaria`) |
| `3n_avaliar_ocupacao_178_ndsm.py` | `3b_avaliar_ocupacao_178.py` | deeplabv3_r50_rgb_ndsm, samlora_rgb_ndsm, unet_r50_rgb_ndsm de `126_ocupacao_RGB_nDSM`, com TTA | `178_ocupacao_RGB_nDSM_TTA` (sem nDSM: `178_ocupacao_TTA`) |
| `9n_cadeia_178_ndsm.py` | `9_cadeia_178.py` | corre os quatro acima e o `3c_agregacoes_ocupacao_178.py` com a pasta `178_ocupacao_RGB_nDSM_TTA` | `log_cadeia_178_ndsm.txt` |
| `comum_178.py`, `3c_agregacoes_ocupacao_178.py` | cópias de `07_Carta_178` | funções comuns e agregações (sem alterações) | — |

Notas:
- A pasta tem a sua cópia do `comum_178.py` e do `3c_agregacoes_ocupacao_178.py` (iguais aos de `07_Carta_178`):
  os scripts correm dentro desta pasta. Se o `comum_178.py` mudar em `07_Carta_178`, copiá-lo de novo.
- O 9n verifica, antes de arrancar, que o ortomosaico tem 4 bandas e que as pastas dos MTRE têm o `.emd`.
- Referência, classes, métricas, pós-processamento e blocos são os de `07_Carta_178`.
