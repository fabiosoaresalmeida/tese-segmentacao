# Ocupação do solo com 5 bandas (R, G, B, NIR, nDSM)

Treino e avaliação dos modelos de ocupação do solo com a ortofotografia de 4 bandas mais uma banda de alturas acima do terreno (nDSM). O objetivo é medir se a altura da vegetação ajuda a separar classes que na imagem se parecem: Arvoredo denso, Arvoredo esparso e Mato denso, Pomar e Vinha.

## Dados

| | Valor |
|---|---|
| Ortomosaico | `D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126_ndsm\126_nDSM_5bandas_v2.tif` |
| Bandas | 1–4: R, G, B, NIR da ortofotografia (2013, 0,5 m); 5: nDSM |
| nDSM | MDS − MDT da DGT (2025), limitado a 0–40 m e escalado para 0–255 (8 bits, ~0,157 m por nível) |
| Rótulos | os de `0_Preparacao/` (sem representação = 9), os mesmos das outras combinações de bandas |
| Chips | `126_OcupacaoSolo\33_Training_nDSM\chips_ocupacao_256_128`: 30 892 chips de 256 × 256 px, passo 128 |
| Modelos | `D:\DL\Modelos\126_ocupacao_nDSM\deeplabv3_r50` e `...\samlora` |
| Avaliação | `D:\DL\Avaliacao\126_ocupacao_nDSM_TTA` (a avaliação antiga sem TTA está em `126_ocupacao_nDSM`) |

O mosaico de 5 bandas é o mesmo das construções e da rede viária. Há 12 anos entre a ortofotografia e o nDSM: onde a vegetação mudou (cortes, plantações, crescimento), a altura não corresponde à imagem.

## Scripts

| Passo | Script | O que faz | Tempo |
|---|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` | exporta os chips (*Classified Tiles*, `ALL_TILES`) dentro da máscara de treino; confirma que o mosaico tem 5 bandas; relatório com os píxeis por classe | ~30 min (CPU) |
| 24 | `24_verificar_chips_sem_rotulo.py` | procura chips com imagem e sem rótulo (não deve haver nenhum, porque a classe 9 cobre toda a área) | minutos |
| 25 | `25_treinar_ocupacao.py` | treina os modelos de `ORDEM` (DeepLabV3 e SAMLoRA); salta os já treinados; se faltar memória, repete com um lote menor | ~22–32 h por modelo (GPU) |
| 30 | `30_avaliar_ocupacao_TTA.py` | classifica as 3 ortos de teste com TTA e calcula as métricas | ~1–1,5 h (GPU) |

Os scripts 21 e 22 (rótulos, máscara de treino e ortos de teste) estão em `0_Preparacao/`. O ensemble com estes modelos é o `5_Avaliacao_Figuras/31_ensemble_ocupacao_ndsm.py`. A comparação com as outras combinações de bandas é o `5_Avaliacao_Figuras/33_comparar_bandas.py`.

Correr no *Python Command Prompt* do ArcGIS Pro, na pasta do script, com o ArcGIS Pro fechado:

```
python 23_exportar_chips_ocupacao.py
python 24_verificar_chips_sem_rotulo.py
python 25_treinar_ocupacao.py
python 30_avaliar_ocupacao_TTA.py
```

## Treino

Parâmetros iguais aos dos modelos de 4 bandas, para que a única diferença seja a banda do nDSM:

| Parâmetro | Valor |
|---|---|
| Modelos | DeepLabV3 (ResNet-50) e SAMLoRA (ViT-B) |
| Lote | 8 |
| Épocas | máximo 50, paragem antecipada (`STOP_TRAINING`, monitor `VALID_LOSS`) |
| Taxa de aprendizagem | 2 × 10⁻⁴ |
| Codificador | pré-treinado e congelado (`FREEZE_MODEL`); a 1.ª camada é reinicializada e treinável, porque tem bandas extra (NIR e nDSM) |
| Argumentos | `class_balancing True;ignore_classes [0,8]` |
| Validação | 10 % dos chips, ao acaso |

Só se treinaram os dois melhores modelos de 4 bandas (SAMLoRA e DeepLabV3), para poupar tempo de GPU.

Resultado (`1_Resultados_Treino/`, 13–15/11/2026):

| Modelo | Bandas usadas | Tempo | Exatidão de validação |
|---|---|---|---|
| DeepLabV3 | `[0, 1, 2, 3, 4]` | 1340,7 min (22,3 h) | 0,780 |
| SAMLoRA | `[0, 1, 2, 3, 4]` | 1933,9 min (32,2 h) | 0,782 |

Tempo total: 54,6 h. O relatório indica a pasta `D:\DL\Modelos\126_modelos_ocupacao_nDSM`, que depois passou a chamar-se `126_ocupacao_nDSM`. A exatidão de validação é otimista (os chips de validação sobrepõem-se aos de treino) e serve só para a paragem antecipada; a avaliação é a do teste.

## Resultados no teste

Total das 3 ortos de teste (126-I-3, 126-II-4, 126-IV-3), agrupamento "completa". A diferença é face ao mesmo modelo com 4 bandas, também com TTA, em pontos.

| Modelo | TTA | OA | Kappa | mIoU | fwIoU | F1 macro | Δ OA | Δ mIoU |
|---|---|---|---|---|---|---|---|---|
| SAMLoRA | sim | **0,789** | **0,731** | **0,544** | **0,661** | **0,660** | +0,9 | +0,3 |
| SAMLoRA | não | 0,786 | 0,727 | 0,542 | 0,658 | 0,658 | | |
| DeepLabV3 | sim | 0,766 | 0,707 | 0,521 | 0,640 | 0,642 | −0,6 | −1,1 |
| DeepLabV3 | não | 0,759 | 0,699 | 0,515 | 0,632 | 0,636 | | |

F1 por classe, com TTA (entre parênteses, 4 bandas com TTA):

| Classe | SAMLoRA | DeepLabV3 |
|---|---|---|
| Vinha | 0,880 (0,883) | 0,876 (0,868) |
| Pomar e vinha | 0,652 (0,672) | 0,665 (0,681) |
| Pomar | 0,223 (0,155) | 0,162 (0,238) |
| Arvoredo denso | 0,798 (0,783) | 0,795 (0,792) |
| Arvoredo esparso | 0,245 (0,316) | 0,289 (0,273) |
| Mato denso | 0,722 (0,714) | 0,663 (0,709) |
| Água | 0,971 (0,968) | 0,933 (0,937) |
| Sem representação | 0,787 (0,767) | 0,751 (0,747) |

No agrupamento "generalizada" (Pomar e vinha junto com a Vinha), a OA com TTA sobe para 0,826 (SAMLoRA) e 0,804 (DeepLabV3).

### Leitura

- O efeito do nDSM é pequeno e depende da arquitetura: ligeiramente positivo no SAMLoRA, que fica com a melhor OA e o melhor mIoU de todos os modelos individuais, e ligeiramente negativo na DeepLabV3. Com 3 ortos de teste, diferenças desta ordem são tendências.
- Melhoram o Arvoredo denso e o sem representação, onde a altura distingue árvores de solo nu. Não melhora onde mais se esperava: o Arvoredo esparso desce no SAMLoRA e o Mato denso desce na DeepLabV3. Os 12 anos entre a imagem e o nDSM são a explicação mais provável.
- O SAMLoRA prevê a classe Ignorar (8) em 1,3–1,4 % dos píxeis avaliados, menos do que com 4 bandas (2,2 %). Esses píxeis contam como erro.
- O SAMLoRA de 4 bandas foi treinado com o sem representação como 0, e o de 5 bandas como 9. A comparação no teste é justa, porque a referência e as métricas são as mesmas, mas a diferença entre os dois mistura o efeito do nDSM com o desta codificação.

## Ficheiros de resultados

| Pasta | Conteúdo |
|---|---|
| `1_Resultados_Treino/` | `treino_fase1_relatorio.txt` e `treino_fase1_resumo.csv` do 25 |
| `2_Avaliacao/` | avaliação com TTA: `tabela_comparativa.txt`, `metricas_globais.csv`, `metricas_classe.csv`, `log_avaliacao.txt` |
| `2_Avaliacao/sem_TTA/` | os mesmos ficheiros da avaliação antiga, sem TTA (script em `_arquivo/30_sem_TTA/30_avaliar_ocupacao_5bandas_nDSM.py`) |

Na avaliação com TTA, os modelos mantêm os nomes `samlora_ndsm` e `deeplabv3_r50_ndsm`, sem o sufixo `_tta`. É a pasta `126_ocupacao_nDSM_TTA` que indica a TTA.
