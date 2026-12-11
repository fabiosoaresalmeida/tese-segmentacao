# Ocupação do solo com 4 bandas (R, G, B, NIR)

Versão de referência: ortomosaico `D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif`, rótulos v2 (`0_Preparacao/`).

| Passo | Script | Notas |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` | chips em `126_OcupacaoSolo\33_Training_unet` |
| 24 | `24_verificar_chips_sem_rotulo.py` | diagnóstico |
| 25 | `25_treinar_fase1_ocupacao.py` | U-Net, DeepLabV3 e PSPNet (ResNet-50) → `D:\DL\Modelos\126_ocupacao_2v` |
| 30 | `30_avaliar_ocupacao_TTA.py` | os 3 modelos v2 e o SAMLoRA v1 (`D:\DL\Modelos\126_ocupacao_samlora`, previsões 0 → 9) → `D:\DL\Avaliacao\126_ocupacao_TTA` |

Os dois 31 (`5_Avaliacao_Figuras/`) importam as funções deste 30, por isso o ficheiro tem de manter o nome e a pasta.

`2_Avaliacao/` tem os resultados com TTA; `2_Avaliacao/sem_TTA/` os da avaliação antiga sem TTA (script em `_arquivo/30_sem_TTA/30_avaliar_ocupacao_4bandas_NIR.py`, reconstruído a partir deste com a lista de modelos sem TTA).
