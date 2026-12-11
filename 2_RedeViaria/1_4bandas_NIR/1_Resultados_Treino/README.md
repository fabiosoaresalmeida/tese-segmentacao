# Registos dos treinos – 4 bandas (R, G, B, NIR)

Registos gravados pelos scripts de treino (`MTRE/43_Treino_RViaria.py` e
`UNet/43_Treino_RViaria_LR_fixo.py`). Cada pasta `<modelo>_registo` tem:

- `parametros.json`: configuração do treino, número de chips e versões do software;
- `mensagens.txt`: mensagens do `TrainDeepLearningModel`, com a perda e as métricas por época;
- `resumo.json`: início, fim, duração, estado, lote e taxa de aprendizagem usada.

`MTRE/resumo_treinos.csv` e `UNet/resumo_treinos.csv` são os resumos de todas as
experiências de cada pasta de modelos (`D:\DL\Modelos\126_RViaria` e
`D:\DL\Modelos\126_RViaria_Resnet50`), incluindo as tentativas de teste e as que falharam.
`epocas_treinos.csv` junta as épocas dos três modelos usados, extraídas dos `mensagens.txt`.

## Modelos usados

| Modelo | Chips | Épocas (máx.) | Melhor época (valid_loss) | valid_loss | mIoU | Dice | Taxa de aprendizagem | Duração |
|---|---|---|---|---|---|---|---|---|
| `mtre_rede_viaria_resnet50_b8_lrauto_treino_20261016_1137` | 6694 × 512 | 25 (50) | 18 | 0,1152 | 0,936 | 0,934 | 2,71e-4 (automática) | 872 min |
| `mtre_ferrovia_resnet50_b8_lrauto_treino_20261017_0209` | 226 × 512 | 53 (100) | 46 | 0,0471 | 0,962 | 0,962 | 1,30e-4 (automática) | 39 min |
| `unet_resnet50_rede_binario_b8_binario_lrlim_treino_20261102_1429` | 24 616 × 256 | 19 (50) | 12 | 0,0488 | – | 0,198 | 5,01e-4 (LR Finder limitado a 1e-4–1e-3) | 1120 min |

Todos com ResNet-50, lote 8, 10 % de validação e paragem automática pela perda de validação.
O MTRE usa `gaussian_thresh 0.76;orient_bin_size 20;mtl_model linknet`; o U-Net usa
`class_balancing True`.

- O U-Net mantém o Dice entre 0,16 e 0,26 em todas as épocas: no fim, a precisão da rede viária
  é 0,75 e o recall 0,30. Explica a completeness baixa do U-Net na avaliação (cerca de 0,20).
- A ferrovia, com poucos chips, fica com o Dice perto de 0 nas primeiras épocas (o modelo prevê
  só fundo) e só depois converge, como nas variantes com nDSM, RGB e RGB + nDSM.
- A primeira linha de `MTRE/resumo_treinos.csv` é uma tentativa de U-Net com chips 512 que
  falhou ao fim de 4 minutos; o U-Net foi depois treinado com chips 256 (pasta `UNet`).
