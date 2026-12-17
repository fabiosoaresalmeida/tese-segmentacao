# 10b_Carta_364_ndsm

Avaliação na folha 364 dos modelos treinados na 126 **com nDSM** (4 bandas: R, G, B, nDSM),
com o ortomosaico `D:\Users\Cap_Almeida\Projeto\364\Ortomosaico\nDSM\364_RGB_nDSM.tif`. São cópias dos scripts de `10_Carta_364` em que só muda a
configuração (ortomosaico, modelos e pasta de avaliação), para comparar com a avaliação sem nDSM.

| Script | Base | Modelos | Resultados (`D:\DL\Avaliacao\`) |
|---|---|---|---|
| `1n_avaliar_construcoes_364_ndsm.py` | `1_avaliar_construcoes_364.py` | `D:\DL\Modelos\126_construcoes_rgb_ndsm_e50_pa` (U-Net R50 e R152, DeepLabV3 R101, SAMLoRA) | `364_construcoes_rgb_ndsm` (sem nDSM: `364_construcoes_rgb`) |
| `1bn_cobertura_construcoes_364_ndsm.py` | `1b_cobertura_construcoes_364.py` | cobertura e IoU 0,3 a partir da gdb do 1n | `364_construcoes_rgb_ndsm\cobertura` |
| `2n_avaliar_rviaria_364_ndsm.py` | `2_avaliar_rviaria_364.py` | MTRE rede viária e ferrovia de `126_RViaria_RGB_nDSM` (sem U-Net) | `364_RViaria_RGB_nDSM` (sem nDSM: `364_RViaria_RGB`) |
| `3n_avaliar_ocupacao_364_ndsm.py` | `3b_avaliar_ocupacao_364.py` | deeplabv3_r50_rgb_ndsm, samlora_rgb_ndsm, unet_r50_rgb_ndsm de `126_ocupacao_RGB_nDSM`, com TTA | `364_ocupacao_RGB_nDSM_TTA` (sem nDSM: `364_ocupacao_RGB_TTA`) |
| `9n_cadeia_364_ndsm.py` | `9_cadeia_364.py` | corre os quatro acima e o `3c_agregacoes_ocupacao_364.py` com a pasta `364_ocupacao_RGB_nDSM_TTA` | `log_cadeia_364_ndsm.txt` |

Notas:
- No PC, os scripts desta pasta correm na pasta `10_Carta_364`, junto do `comum_364.py` e do
  `3c_agregacoes_ocupacao_364.py` (como na `05b_Carta_113_ndsm`). Se faltar o `comum_364.py`, o 9n não arranca e diz porquê.
- O 9n verifica, antes de arrancar, que o ortomosaico tem 4 bandas e que as pastas dos MTRE têm o `.emd`.
- Referência, classes, métricas, pós-processamento e blocos são os de `10_Carta_364`.
