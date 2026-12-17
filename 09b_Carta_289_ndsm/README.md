# 09b_Carta_289_ndsm

Avaliação na folha 289 dos modelos treinados na 126 **com nDSM** (4 bandas: R, G, B, nDSM),
com o ortomosaico `D:\Users\Cap_Almeida\Projeto\289\Ortomosaico\nDSM\289_RGB_nDSM.tif`. São cópias dos scripts de `09_Carta_289` em que só muda a
configuração (ortomosaico, modelos e pasta de avaliação), para comparar com a avaliação sem nDSM.

| Script | Base | Modelos | Resultados (`D:\DL\Avaliacao\`) |
|---|---|---|---|
| `1n_avaliar_construcoes_289_ndsm.py` | `1_avaliar_construcoes_289.py` | `D:\DL\Modelos\126_construcoes_rgb_ndsm_e50_pa` (U-Net R50 e R152, DeepLabV3 R101, SAMLoRA) | `289_construcoes_rgb_ndsm` (sem nDSM: `289_construcoes_rgb`) |
| `1bn_cobertura_construcoes_289_ndsm.py` | `1b_cobertura_construcoes_289.py` | cobertura e IoU 0,3 a partir da gdb do 1n | `289_construcoes_rgb_ndsm\cobertura` |
| `2n_avaliar_rviaria_289_ndsm.py` | `2_avaliar_rviaria_289.py` | MTRE rede viária e ferrovia de `126_RViaria_RGB_nDSM` (sem U-Net) | `289_RViaria_RGB_nDSM` (sem nDSM: `289_RViaria_RGB`) |
| `3n_avaliar_ocupacao_289_ndsm.py` | `3b_avaliar_ocupacao_289.py` | deeplabv3_r50_rgb_ndsm, samlora_rgb_ndsm, unet_r50_rgb_ndsm de `126_ocupacao_RGB_nDSM`, com TTA | `289_ocupacao_RGB_nDSM_TTA` (sem nDSM: `289_ocupacao_RGB_TTA`) |
| `9n_cadeia_289_ndsm.py` | `9_cadeia_289.py` | corre os quatro acima e o `3c_agregacoes_ocupacao_289.py` com a pasta `289_ocupacao_RGB_nDSM_TTA` | `log_cadeia_289_ndsm.txt` |
| `comum_289.py`, `3c_agregacoes_ocupacao_289.py` | cópias de `09_Carta_289` | funções comuns e agregações (sem alterações) | — |

Notas:
- A pasta tem a sua cópia do `comum_289.py` e do `3c_agregacoes_ocupacao_289.py` (iguais aos de `09_Carta_289`):
  os scripts correm dentro desta pasta. Se o `comum_289.py` mudar em `09_Carta_289`, copiá-lo de novo.
- O 9n verifica, antes de arrancar, que o ortomosaico tem 4 bandas e que as pastas dos MTRE têm o `.emd`.
- Referência, classes, métricas, pós-processamento e blocos são os de `09_Carta_289`.
