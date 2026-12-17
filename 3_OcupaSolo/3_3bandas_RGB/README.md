# Ocupação do solo só com RGB

Treino e avaliação dos modelos de ocupação do solo com o ortomosaico **RGB de 3 bandas** (`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126.tif`, as bandas 1-3 do `126.tif`). O objetivo é medir o contributo do infravermelho próximo (NIR).

Os scripts são cópias dos da pasta `2_5bandas_nDSM/`, com as mesmas alterações de configuração. Só mudam a imagem, as pastas e os nomes dos modelos:

| | 4 bandas (`1_4bandas_NIR/`) | 5 bandas (`2_5bandas_nDSM/`) | 3 bandas (esta pasta) |
|---|---|---|---|
| Imagem | R, G, B, NIR | R, G, B, NIR, nDSM | R, G, B |
| Chips | `33_Training_unet\...` | `33_Training_nDSM\...` | `33_Training_RGB\chips_ocupacao_256_128` |
| Modelos | `D:\DL\Modelos\126_ocupacao_2v` (+ SAMLoRA em `126_ocupacao_samlora`) | `D:\DL\Modelos\126_ocupacao_nDSM` | `D:\DL\Modelos\126_ocupacao_RGB` |
| Avaliação (TTA) | `126_ocupacao_TTA` | `126_ocupacao_nDSM_TTA` | `126_ocupacao_RGB_TTA` |

Tudo o resto é igual:
- os rótulos, a máscara de treino e as ortos de teste do 22 (`0_Preparacao/`, pasta de dados `32_separacao_unet`);
- chips de 256 × 256 com passo de 128;
- DeepLabV3 e U-Net (ResNet-50) e SAMLoRA (ViT-B); a U-Net não tem versão nDSM, só se compara com a de 4 bandas;
- lote 8, até 50 épocas com paragem antecipada, taxa de aprendizagem de 2 × 10⁻⁴, `FREEZE_MODEL`, `class_balancing True;ignore_classes [0,8]`;
- avaliação com contexto de 256 m, com TTA.

Com 3 bandas, os pesos pré-treinados da primeira camada são usados tal como estão. Nas versões de 4 e 5 bandas, essa camada é reinicializada e os pesos das bandas extra começam aleatórios.

## Ordem de execução

| Passo | Script | Tempo |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` – chips RGB; confirma que o mosaico tem 3 bandas | ~30 min (CPU) |
| 24 | `24_verificar_chips_sem_rotulo.py` – relatório dos chips sem rótulo | minutos |
| 25 | `25_treinar_ocupacao.py` – DeepLabV3, SAMLoRA e U-Net (salta os já treinados; refaz os de `REFAZER`) | ~4–32 h cada (GPU) |
| 30 TTA | `30_avaliar_ocupacao_TTA.py` – 3 ortos de teste, com TTA | ~1–1,5 h |
| 33 | `../5_Avaliacao_Figuras/33_comparar_bandas.py` – tabela RGB × RGB + nDSM × 4 bandas × 5 bandas | segundos |
| — | `99_cadeia_rgb.py` – corre os passos todos sem vigilância (salta os chips já exportados, repete um passo que falhe, mantém o Windows acordado) | — |

O 30 sem TTA está em `../_arquivo/30_sem_TTA/30_avaliar_ocupacao_3bandas_RGB.py`. O 33 lê os CSV das avaliações em `D:\DL\Avaliacao`; as que ainda não existam aparecem como "sem avaliação".

## Treinos (`1_Resultados_Treino/`)

| Treino | Modelo | Lote | Tempo | Exatidão de validação | Notas |
|---|---|---|---|---|---|
| 1.º (05/12/2026 08:50) | DeepLabV3 | 8 | 222,8 min (3,7 h) | 0,654 | parou na época 8 (melhor época: 2); guardado em `deeplabv3_r50_anterior_20261205` |
| 1.º (05/12/2026 12:32) | SAMLoRA | 8 | 1746,4 min (29,1 h) | 0,791 | fez as 50 épocas |
| 2.º (10/12/2026 04:10) | DeepLabV3 | 8 | 1197,8 min (20,0 h) | 0,797 | novo treino pelo `REFAZER` |
| 2.º | SAMLoRA | — | — | — | saltado (já treinado no 1.º) |
| 2.º (11/12/2026 00:08) | U-Net | 8 | 2609,0 min (43,5 h) | 0,697 | |

Tempo total: 32,8 h no 1.º treino e 63,5 h no 2.º. Cada treino tem um par de ficheiros com a data e hora de início no nome: `treino_fase1_relatorio_20261205_0849.txt` e `treino_fase1_resumo_20261205_0849.csv` para o 1.º, `..._20261210_0410` para o 2.º.

Comparação com 4 bandas (R, G, B, NIR): a exatidão de validação é praticamente a mesma sem o NIR. Na DeepLabV3 é 0,797 contra 0,791, no SAMLoRA 0,791 contra 0,764 (este treinado com o sem representação como 0) e na U-Net 0,697 contra 0,707. A comparação que conta é a do teste (30 TTA e 33).

## Resultados no teste (`2_Avaliacao/`)

Avaliação com TTA (17/12/2026), total das 3 ortos de teste, agrupamento "completa". Entre parênteses, a diferença face ao mesmo modelo com 4 bandas (R, G, B, NIR), com TTA, em pontos:

| Modelo | OA | Kappa | mIoU | fwIoU | F1 macro |
|---|---|---|---|---|---|
| SAMLoRA | **0,801** (+2,1) | **0,747** (+2,6) | **0,561** (+2,0) | **0,678** (+2,3) | **0,672** (+1,5) |
| DeepLabV3 | 0,771 (−0,1) | 0,711 (−0,4) | 0,533 (+0,1) | 0,638 (−0,3) | 0,660 (+0,5) |
| U-Net | 0,757 (+0,6) | 0,697 (+0,4) | 0,530 (−0,2) | 0,627 (+0,3) | 0,664 (−0,2) |

F1 por classe (entre parênteses, 4 bandas com TTA):

| Classe | SAMLoRA | DeepLabV3 | U-Net |
|---|---|---|---|
| Vinha | 0,888 (0,883) | 0,860 (0,868) | 0,869 (0,870) |
| Pomar e vinha | 0,691 (0,672) | 0,648 (0,681) | 0,619 (0,645) |
| Pomar | 0,285 (0,155) | 0,234 (0,238) | 0,347 (0,352) |
| Arvoredo denso | 0,810 (0,783) | 0,779 (0,792) | 0,780 (0,773) |
| Arvoredo esparso | 0,180 (0,316) | 0,340 (0,273) | 0,355 (0,359) |
| Mato denso | 0,759 (0,714) | 0,725 (0,709) | 0,691 (0,667) |
| Água | 0,974 (0,968) | 0,933 (0,937) | 0,918 (0,937) |
| Sem representação | 0,790 (0,767) | 0,761 (0,747) | 0,733 (0,723) |

No agrupamento "generalizada", a OA sobe para 0,833 (SAMLoRA), 0,813 (DeepLabV3) e 0,802 (U-Net). O SAMLoRA prevê a classe Ignorar (8) em 1,2 % dos píxeis avaliados, que contam como erro.

Leitura:
- O NIR não faz falta. A DeepLabV3 e a U-Net ficam iguais às de 4 bandas, com diferenças abaixo de 1 ponto, e o SAMLoRA RGB é o melhor modelo individual de todas as combinações de bandas. Também fica à frente do SAMLoRA de 5 bandas (+1,2 de OA, +1,7 de mIoU), que tem a mesma codificação do sem representação. A comparação com o SAMLoRA de 4 bandas mistura o efeito do NIR com o dessa codificação.
- A exceção é o Arvoredo esparso no SAMLoRA: quase não é previsto (F1 0,180, recall 0,11), contra 0,316 com 4 bandas. Na DeepLabV3 e na U-Net esta classe até sobe ou fica igual.
- A DeepLabV3 da época 8 (`deeplabv3_r50_anterior_20261205`) não foi avaliada. Para a comparar no teste, descomentar a linha correspondente no 30 TTA.

## Novo treino da DeepLabV3

O primeiro treino da DeepLabV3 RGB (05/12/2026) parou na época 8 pela paragem antecipada. A melhor época foi a 2, com três épocas de treino útil. O `REFAZER` do 25 treinou-a de novo (10/12/2026) e guardou o modelo antigo em `deeplabv3_r50_anterior_20261205`, para o poder avaliar e comparar (linha comentada no 30 TTA). O novo treino usou a mesma paragem antecipada das outras versões e durou 20 h, como a DeepLabV3 de 4 bandas (21,6 h, 50 épocas), em vez de parar no início. A exatidão de validação passou de 0,654 para 0,797, ao nível das de 4 bandas (0,791) e de 5 bandas (0,780). O primeiro treino foi, portanto, uma paragem prematura e não um limite do RGB.
