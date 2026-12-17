# Ocupação do solo com RGB + nDSM

Treino e avaliação dos modelos de ocupação do solo com o ortomosaico de **4 bandas R, G, B e nDSM**, sem o NIR (`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif`). O mosaico é criado pelo `00_Ortomosaico/04b_Adiciona_nDSM_RGB.py`. O nDSM é a mesma banda do mosaico de 5 bandas, em 8 bits (0–40 m escalados para 0–255).

Com as quatro combinações de bandas, os dois efeitos ficam separados:

| | sem nDSM | com nDSM |
|---|---|---|
| **sem NIR** | RGB (`3_3bandas_RGB/`) | **RGB + nDSM (esta pasta)** |
| **com NIR** | 4 bandas (`1_4bandas_NIR/`) | 5 bandas (`2_5bandas_nDSM/`) |

- **Efeito do NIR:** RGB → 4 bandas e RGB + nDSM → 5 bandas.
- **Efeito do nDSM:** RGB → RGB + nDSM e 4 bandas → 5 bandas.

Os scripts são cópias dos da pasta `3_3bandas_RGB/`. Só mudam a imagem, as pastas e os nomes dos modelos:

| | Valor |
|---|---|
| Imagem | `Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif` (4 bandas, U8) |
| Chips | `126_OcupacaoSolo\33_Training_RGB_nDSM\chips_ocupacao_256_128` |
| Modelos | `D:\DL\Modelos\126_ocupacao_RGB_nDSM` (`deeplabv3_r50`, `samlora`, `unet_r50`) |
| Avaliação | `D:\DL\Avaliacao\126_ocupacao_RGB_nDSM_TTA` |
| Nomes na avaliação | `deeplabv3_r50_rgb_ndsm_tta`, `samlora_rgb_ndsm_tta`, `unet_r50_rgb_ndsm_tta` |

Tudo o resto é igual às outras versões:
- rótulos, máscara e ortos de teste do 22 (`0_Preparacao/`, pasta de dados `32_separacao_unet`);
- chips de 256 × 256 com passo de 128;
- DeepLabV3 e U-Net (ResNet-50) e SAMLoRA (ViT-B), os mesmos modelos da versão RGB;
- lote 8, até 50 épocas com paragem antecipada, taxa de aprendizagem de 2 × 10⁻⁴, `FREEZE_MODEL`, `class_balancing True;ignore_classes [0,8]`;
- avaliação com contexto de 256 m, com TTA.

Tal como no NIR das versões de 4 e 5 bandas, os pesos da primeira camada para a banda do nDSM não existem no modelo pré-treinado e começam aleatórios. Essa camada é treinável.

## Treino (`1_Resultados_Treino/`)

12–17/12/2026, lote 8, 4 bandas usadas (`ExtractBands [0, 1, 2, 3]`), paragem antecipada `STOP_TRAINING`:

| Modelo | Início | Tempo | Exatidão de validação | RGB | 4 bandas (NIR) | 5 bandas (NIR + nDSM) |
|---|---|---|---|---|---|---|
| DeepLabV3 | 12/12 19:42 | 1254,7 min (20,9 h) | 0,785 | 0,797 | 0,791 | 0,780 |
| SAMLoRA | 13/12 16:37 | 1766,8 min (29,4 h) | 0,780 | 0,791 | 0,764 ¹ | 0,782 |
| U-Net | 14/12 22:03 | 3436,2 min (57,3 h) | 0,721 | 0,697 | 0,707 | — |

¹ Treinado com o sem representação como 0, por isso só indicativo.

Tempo total: 107,6 h. Na validação, juntar o nDSM ao RGB tira cerca de 1 ponto à DeepLabV3 e ao SAMLoRA e dá +2,4 à U-Net. As diferenças entre combinações de bandas são de 1–2 pontos, e a validação é otimista (os chips sobrepõem-se), por isso a comparação que conta é a do teste.

## Resultados no teste (`2_Avaliacao/`)

Avaliação com TTA (17/12/2026), total das 3 ortos de teste, agrupamento "completa". Entre parênteses, a diferença face ao mesmo modelo só com RGB, com TTA, em pontos:

| Modelo | OA | Kappa | mIoU | fwIoU | F1 macro |
|---|---|---|---|---|---|
| SAMLoRA | **0,792** (−0,9) | **0,735** (−1,2) | **0,543** (−1,8) | **0,665** (−1,3) | 0,654 (−1,8) |
| DeepLabV3 | 0,780 (+0,9) | 0,724 (+1,3) | 0,538 (+0,5) | 0,652 (+1,4) | 0,660 (0,0) |
| U-Net | 0,769 (+1,2) | 0,713 (+1,6) | 0,537 (+0,7) | 0,643 (+1,6) | **0,667** (+0,3) |

F1 por classe (entre parênteses, só RGB com TTA):

| Classe | SAMLoRA | DeepLabV3 | U-Net |
|---|---|---|---|
| Vinha | 0,882 (0,888) | 0,877 (0,860) | 0,882 (0,869) |
| Pomar e vinha | 0,651 (0,691) | 0,683 (0,648) | 0,673 (0,619) |
| Pomar | 0,225 (0,285) | 0,189 (0,234) | 0,326 (0,347) |
| Arvoredo denso | 0,796 (0,810) | 0,798 (0,779) | 0,787 (0,780) |
| Arvoredo esparso | 0,177 (0,180) | 0,338 (0,340) | 0,316 (0,355) |
| Mato denso | 0,743 (0,759) | 0,707 (0,725) | 0,693 (0,691) |
| Água | 0,968 (0,974) | 0,932 (0,933) | 0,922 (0,918) |
| Sem representação | 0,791 (0,790) | 0,758 (0,761) | 0,739 (0,733) |

No agrupamento "generalizada", a OA é 0,828 (SAMLoRA), 0,818 (DeepLabV3) e 0,808 (U-Net). O SAMLoRA prevê a classe Ignorar (8) em 1,2 % dos píxeis avaliados.

Leitura:
- O nDSM não traz ganho consistente. Melhora ligeiramente as redes ResNet, sobretudo na Vinha e no Pomar e vinha, e piora o SAMLoRA, que continua a ser o melhor modelo desta combinação, mas fica abaixo do SAMLoRA RGB. Com as 4 bandas tinha acontecido o contrário: o SAMLoRA melhorava e a DeepLabV3 piorava. Diferenças de 1–2 pontos, com sinal que muda de uma experiência para outra, são ruído do treino e não um efeito da banda.
- O Arvoredo esparso, onde a altura mais devia ajudar, não melhora em nenhum modelo. Os 12 anos entre a ortofotografia (2013) e o nDSM (2025) são a explicação mais provável.
- Na validação, a U-Net era a que mais ganhava com o nDSM (0,721 contra 0,697). No teste também é a que mais ganha (+0,7 de mIoU), mas o ganho é pequeno.

## Ordem de execução

| Passo | Script | Tempo |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` – chips RGB + nDSM; confirma que o mosaico tem 4 bandas | ~30 min (CPU) |
| 24 | `24_verificar_chips_sem_rotulo.py` – relatório dos chips sem rótulo | minutos |
| 25 | `25_treinar_ocupacao.py` – DeepLabV3, SAMLoRA e U-Net (salta os já treinados; `REFAZER` e `PARAGEM` como no RGB) | ~20–55 h cada (GPU) |
| 30 TTA | `30_avaliar_ocupacao_TTA.py` – 3 ortos de teste, com TTA | ~1–1,5 h |
| 33 | `../5_Avaliacao_Figuras/33_comparar_bandas.py` – tabela RGB × RGB + nDSM × 4 bandas × 5 bandas | segundos |
| — | `99_cadeia_rgb_ndsm.py` – corre os passos todos sem vigilância | — |

O 30 sem TTA está em `../_arquivo/30_sem_TTA/30_avaliar_ocupacao_4bandas_RGB_nDSM.py`. O 33 é comum às quatro versões e grava em `D:\DL\Avaliacao\126_ocupacao_comparacao_bandas`; as avaliações que ainda não existam aparecem como "sem avaliação".
