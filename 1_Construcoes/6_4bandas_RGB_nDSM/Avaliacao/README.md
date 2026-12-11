# Fase E – avaliação do RGB + nDSM (sem NIR)

Resultados da avaliação da **fase E**: os quatro modelos da fase B (U-Net ResNet-50 e ResNet-152, DeepLabV3 ResNet-101, SAMLoRA ViT-L) treinados com **R, G, B + nDSM** (4 bandas), ou seja, a fase B sem o infravermelho próximo.

**Conclusão: com o nDSM, o NIR deixa de ser necessário.** As U-Net da fase E chegam aos mesmos resultados da fase B (RGB + NIR + nDSM), ou ligeiramente melhores. A **U-Net ResNet-50 da fase E tem o melhor F1 por objeto de todas as fases (0,687)**. O que melhora a extração de edifícios é o nDSM, não o NIR.

## O que foi testado

| Fase | Bandas | Regime de treino |
|---|---|---|
| A | R, G, B, NIR | 20 épocas fixas |
| B | R, G, B, NIR + nDSM | 20 épocas fixas |
| **E** | **R, G, B + nDSM** | **até 50 épocas com paragem antecipada** |

O nDSM da fase E é **exatamente a mesma banda** da fase B: altura acima do terreno (MDS − MDT), 0–40 m → 0–255 em 8 bits. Foi copiada pelo `0_Ortomosaico/04b_Adiciona_nDSM_RGB.py`. Mantêm-se também os chips (os mesmos 16 508, de 256 × 256 px com passo 128), a avaliação (as mesmas 3 ortofotos de teste, com as mesmas referências e métricas) e os parâmetros de treino: lote 8, taxa de aprendizagem 2 × 10⁻⁴, codificador congelado.

**Diferença de regime:** a fase E foi treinada com até 50 épocas e paragem antecipada (`EPOCAS` e `PARAGEM` no `comum_RGB_nDSM.py`), para ser comparável com a fase C, só RGB. As fases A e B usaram 20 épocas fixas. Por isso, as comparações E × B misturam o efeito do NIR com o do regime de treino (ver as conclusões).

| Modelo (fase E) | Épocas feitas | Melhor época | F1 validação |
|---|---|---|---|
| U-Net ResNet-50 (`unet_resnet50_b8_20261207_094740`) | 18 | 16 | 0,825 |
| U-Net ResNet-152 (`unet_resnet152_b8_20261208_082718`) | 28 | 21 | 0,828 |
| DeepLabV3 ResNet-101 (`deeplab_resnet101_b8_20261207_070745`) | 9 | 5 | 0,794 |
| SAMLoRA ViT-L (`samlora_vit_l_b8_20261207_213139`) | 14 | 7 | 0,777 |

Data da avaliação: 9 e 10 de dezembro de 2026.

## Resultados

Os valores são do total das 3 ortofotos de teste (3415 edifícios de referência), com a referência da edição cartográfica e os polígonos regularizados (produto final). Ao píxel, é a classificação.

### Resumo dos quatro modelos (F1 por objeto)

| Modelo | A (RGB+NIR) | B (RGB+NIR+nDSM) | **E (RGB+nDSM)** | E − A | E − B |
|---|---|---|---|---|---|
| U-Net ResNet-50 | 0,574 | 0,670 | **0,687** | +0,113 | +0,017 |
| U-Net ResNet-152 | 0,580 | 0,669 | **0,679** | +0,099 | +0,009 |
| DeepLabV3 ResNet-101 | 0,539 | 0,593 | **0,576** | +0,037 | −0,017 |
| SAMLoRA ViT-L | 0,505 | 0,586 | **0,544** | +0,040 | −0,042 |

### U-Net ResNet-50 (melhor modelo)

| Métrica | A | B | **E** | E − A | E − B |
|---|---|---|---|---|---|
| F1 ao píxel | 0,775 | 0,830 | **0,826** | +0,051 | −0,004 |
| Kappa | 0,770 | 0,826 | **0,822** | +0,052 | −0,004 |
| Precisão por objeto | 0,611 | 0,699 | **0,740** | +0,129 | +0,041 |
| Sensibilidade por objeto | 0,540 | 0,644 | **0,641** | +0,100 | −0,003 |
| **F1 por objeto** | 0,574 | 0,670 | **0,687** | **+0,113** | **+0,017** |
| Cobertura ≥ 50 % | 78,2 % | 82,6 % | **80,2 %** | +2,0 p.p. | −2,4 p.p. |
| Fusões | 216 | 194 | **194** | −22 | 0 |
| IoU médio dos detetados | 0,668 | 0,715 | **0,713** | +0,045 | −0,002 |
| Deslocamento do centroide | 1,89 m | 1,49 m | **1,52 m** | −0,36 m | +0,04 m |
| Distância média entre contornos | 1,23 m | 0,99 m | **1,01 m** | −0,23 m | +0,02 m |

### U-Net ResNet-152

| Métrica | A | B | **E** | E − A | E − B |
|---|---|---|---|---|---|
| F1 ao píxel | 0,779 | 0,828 | **0,828** | +0,049 | 0,000 |
| Precisão por objeto | 0,616 | 0,697 | **0,717** | +0,101 | +0,020 |
| Sensibilidade por objeto | 0,547 | 0,644 | **0,644** | +0,097 | 0,000 |
| **F1 por objeto** | 0,580 | 0,669 | **0,679** | **+0,099** | **+0,009** |
| Fusões | 232 | 187 | **191** | −41 | +4 |
| Deslocamento do centroide | 1,85 m | 1,50 m | **1,49 m** | −0,36 m | −0,01 m |
| Distância média entre contornos | 1,22 m | 0,99 m | **1,00 m** | −0,22 m | 0,00 m |

### Por ortofoto (F1 por objeto, U-Net ResNet-50)

| Ortofoto | Tipo | A | B | **E** |
|---|---|---|---|---|
| 126-I-3 | urbana | 0,612 | 0,687 | **0,686** |
| 126-II-3 | mista | 0,543 | 0,677 | **0,703** |
| 126-IV-1 | dispersa | 0,558 | 0,642 | **0,670** |

### Deteção por classe de área (IoU ≥ 0,5, U-Net ResNet-50)

| Área do edifício | N.º | A | B | **E** |
|---|---|---|---|---|
| < 25 m² | 237 | 9,7 % | 13,5 % | **13,9 %** |
| 25–50 m² | 489 | 29,0 % | 36,0 % | **35,2 %** |
| 50–100 m² | 684 | 41,2 % | 55,7 % | **53,8 %** |
| 100–200 m² | 1011 | 65,6 % | 78,8 % | **79,0 %** |
| > 200 m² | 994 | 73,9 % | 81,8 % | **82,1 %** |

### DeepLabV3 e SAMLoRA

| Métrica | DeepLab B | **DeepLab E** | SAMLoRA B | **SAMLoRA E** |
|---|---|---|---|---|
| F1 ao píxel | 0,779 | **0,800** | 0,758 | **0,764** |
| Precisão por objeto | 0,673 | **0,639** | 0,569 | **0,520** |
| Sensibilidade por objeto | 0,530 | **0,525** | 0,604 | **0,571** |
| F1 por objeto | 0,593 | **0,576** | 0,586 | **0,544** |
| Fusões | 171 | **289** | 244 | **267** |
| Deslocamento do centroide | 1,65 m | **1,82 m** | 1,70 m | **1,72 m** |

Com a referência da fotogrametria os resultados são praticamente iguais: diferenças ≤ 0,003 no F1 por objeto.

## Conclusões

1. **O nDSM substitui com vantagem o NIR.** Nas U-Net, trocar o NIR pelo nDSM (E − A) dá **+0,10 a +0,11 no F1 por objeto**, cerca de +0,05 no F1 ao píxel e −0,36 m no deslocamento do centroide. É praticamente o mesmo ganho que o nDSM dá na fase B (B − A).

2. **Quando há nDSM, o NIR não acrescenta nada.** As U-Net da fase E ficam ao nível da fase B: o F1 ao píxel é igual (−0,004 e 0,000), tal como a sensibilidade, o IoU e a geometria. O F1 por objeto fica até um pouco acima (+0,017 e +0,009), sobretudo pela **precisão**: menos falsos positivos (+0,041 e +0,020). Esta diferença não deve ser atribuída à retirada do NIR, porque:
   - é pequena (±0,02), da ordem da variação entre treinos, e só há um treino por fase;
   - o regime de treino da fase E é diferente (até 50 épocas com paragem antecipada; a U-Net R152 treinou 28 épocas).

   A conclusão segura é que **o NIR não é necessário quando se usa o nDSM**. Na prática, basta o **RGB + nDSM**, sem perda de qualidade.

3. **A U-Net ResNet-50 RGB + nDSM é o melhor modelo de todas as fases.** Tem F1 por objeto de 0,687, precisão de 0,740, F1 ao píxel de 0,826 e contornos a 1,01 m da referência. É melhor que a fase B na ortofoto mista (0,703 contra 0,677) e na dispersa (0,670 contra 0,642), e igual na urbana.

4. **DeepLab e SAMLoRA pioram em relação à fase B, mas por causa do treino.** A paragem antecipada cortou os dois modelos cedo: o DeepLab na época 8 (melhor 5) e o SAMLoRA na época 13 (melhor 7). Com 20 épocas fixas, na fase B, as melhores épocas foram a 10 e a 18. O sinal está nos resultados:
   - **SAMLoRA:** gera muitos mais polígonos (3791, contra 3415 edifícios de referência), daí a precisão baixa (0,520). É típico de um modelo pouco treinado. A sua perda desce devagar e oscila, por isso precisa de mais épocas.
   - **DeepLab:** tem o melhor F1 ao píxel dos DeepLab (0,800), mas faz muito mais **fusões** (289 contra 171). Acerta a área edificada, mas junta edifícios contíguos, o que baixa o F1 por objeto.

   Estes dois resultados **não** indicam que o NIR seja necessário. Indicam que **a paragem antecipada não serve estes modelos**: a perda de validação oscila com o lote 8 e a taxa de aprendizagem fixa.

5. **Implicação prática:** para a extração de edifícios, a combinação recomendada é **RGB + nDSM com uma U-Net**. Dispensa o NIR, porque ortofotografia RGB e LiDAR são suficientes. Os resultados ficam ao nível dos melhores obtidos com as 5 bandas.

## Comparação com a fase C (só RGB)

A diferença E − C mede o efeito do nDSM quando não há NIR. As duas fases usaram o mesmo regime de treino (até 50 épocas com paragem antecipada). Os resultados da fase C estão em `../../3_3bandas_RGB/Avaliacao`.

| Modelo | C (RGB) | **E (RGB+nDSM)** | E − C | Épocas C / E |
|---|---|---|---|---|
| U-Net ResNet-50 | 0,596 | **0,687** | **+0,091** | 25 / 18 |
| U-Net ResNet-152 | 0,524 | **0,679** | +0,154 * | 12 / 28 |
| DeepLabV3 ResNet-101 | 0,497 | **0,576** | +0,079 | 12 / 9 |
| SAMLoRA ViT-L | 0,558 | **0,544** | −0,013 † | 34 / 14 |

Os valores são o F1 por objeto, com polígonos regularizados e a referência da edição.

\* A U-Net R152 da fase C ficou subtreinada (parou na época 11), por isso o ganho está sobrestimado.
† O SAMLoRA da fase E ficou subtreinado (parou na época 13); o da fase C treinou 34 épocas.

Na U-Net R50, o caso mais limpo, o nDSM dá **+0,091 no F1 por objeto**, +0,048 no F1 ao píxel, −0,28 m no deslocamento do centroide e −21 fusões. É a mesma ordem de grandeza do ganho do nDSM sobre as 4 bandas (B − A = +0,097). O efeito do nDSM é, portanto, o mesmo com ou sem NIR, e o NIR não acrescenta nada (C ≈ A, E ≈ B). A tabela completa A × B × C × E é gerada pelo `4_Avaliacao_Figuras/15_comparar_RGB_nDSM.py`.

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `tabela_comparativa.txt` | resumo dos 4 modelos (total das 3 ortofotos, as duas referências) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por modelo, ortofoto e produto |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados), por modelo e ortofoto |
| `metricas_por_area.csv` | deteção e cobertura por classe de área |
| `log_avaliacao.txt` | registo da avaliação |

Os valores das fases A e B usados na comparação estão em `../../1_4bandas_NIR/resultados/126-4bandas` e `../../2_5bandas_nDSM/resultados/126-5bandas`.
