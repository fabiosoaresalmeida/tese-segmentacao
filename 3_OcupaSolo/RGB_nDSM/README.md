# Ocupação do solo com RGB + nDSM

Treino e avaliação dos modelos de ocupação do solo com o ortomosaico de **4 bandas R, G, B e nDSM**, sem o NIR (`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif`). O mosaico é criado pelo `0_Ortomosaico/04b_Adiciona_nDSM_RGB.py`. O nDSM é a mesma banda do mosaico de 5 bandas, em 8 bits (0–40 m escalados para 0–255).

Com as quatro combinações de bandas, os dois efeitos ficam separados:

| | sem nDSM | com nDSM |
|---|---|---|
| **sem NIR** | RGB (`RGB/`) | **RGB + nDSM (esta pasta)** |
| **com NIR** | 4 bandas (`UNET/`) | 5 bandas (`nDSM/`) |

- **Efeito do NIR:** RGB → 4 bandas e RGB + nDSM → 5 bandas.
- **Efeito do nDSM:** RGB → RGB + nDSM e 4 bandas → 5 bandas.

Os scripts são cópias dos da pasta `RGB/`. Só mudam a imagem, as pastas e os nomes dos modelos:

| | Valor |
|---|---|
| Imagem | `Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif` (4 bandas, U8) |
| Chips | `126_OcupacaoSolo\33_Training_RGB_nDSM\chips_ocupacao_256_128` |
| Modelos | `D:\DL\Modelos\126_ocupacao_RGB_nDSM` (`deeplabv3_r50`, `samlora`) |
| Avaliação | `D:\DL\Avaliacao\126_ocupacao_RGB_nDSM` e `..._RGB_nDSM_TTA` |
| Nomes na avaliação | `deeplabv3_r50_rgb_ndsm`, `samlora_rgb_ndsm` (com TTA, `..._tta`) |

Tudo o resto é igual às outras versões:
- rótulos, máscara e ortos de teste do 22 (`32_separacao_unet`);
- chips de 256 × 256 com passo de 128;
- DeepLabV3 (ResNet-50) e SAMLoRA (ViT-B);
- lote 8, até 50 épocas com paragem antecipada, taxa de aprendizagem de 2 × 10⁻⁴, `FREEZE_MODEL`, `class_balancing True;ignore_classes [0,8]`;
- avaliação com contexto de 256 m, sem e com TTA.

Tal como no NIR das versões de 4 e 5 bandas, os pesos da primeira camada para a banda do nDSM não existem no modelo pré-treinado e começam aleatórios. Essa camada é treinável.

## Ordem de execução

| Passo | Script | Tempo |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` – chips RGB + nDSM; confirma que o mosaico tem 4 bandas | ~30 min (CPU) |
| 24 | `24_verificar_chips_sem_rotulo.py` – relatório dos chips sem rótulo | minutos |
| 25 | `25_treinar_ocupacao.py` – DeepLabV3 e SAMLoRA (salta os já treinados) | ~20–32 h cada (GPU) |
| 30 | `30_avaliar_ocupacao.py` – 3 ortos de teste, sem TTA | ~20 min |
| 30 TTA | `30_avaliar_ocupacao_TTA.py` – 3 ortos de teste, com TTA | ~1–1,5 h |
| 33 | `33_comparar_bandas.py` – tabela RGB × RGB + nDSM × 4 bandas × 5 bandas, sem e com TTA | segundos |
| — | `99_cadeia_rgb_ndsm.py` – corre os passos todos sem vigilância | — |

O 33 desta pasta substitui o da pasta `RGB/`, porque inclui as quatro combinações. As avaliações que ainda não existam aparecem como "sem avaliação".
