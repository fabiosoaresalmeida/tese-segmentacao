# Fase D – avaliação do MDS como 5.ª banda

Resultados da avaliação da **fase D**: U-Net ResNet-50 treinada com o ortomosaico de 4 bandas (R, G, B, NIR) e o **MDS** (modelo digital de superfície, ou seja, a altitude absoluta) como 5.ª banda.

**Conclusão: o MDS não melhora a extração de edifícios.** Os resultados ficam ao nível da fase A, sem a 5.ª banda, e muito abaixo da fase B, com o nDSM. O ganho da fase B vem da **altura dos objetos acima do terreno**, não de qualquer informação de elevação.

## O que foi testado

| Fase | Bandas | 5.ª banda em 8 bits |
|---|---|---|
| A | R, G, B, NIR | — |
| **D** | R, G, B, NIR + **MDS** | altitude absoluta, mínimo–máximo da folha → 1–255 (**≈ 4,15 m por nível**) |
| B | R, G, B, NIR + **nDSM** | altura acima do terreno (MDS − MDT), 0–40 m → 0–255 (**≈ 0,16 m por nível**) |

A experiência só muda a 5.ª banda. Mantém-se o resto:
- **modelo e treino:** U-Net ResNet-50, lote 8, 20 épocas fixas, taxa de aprendizagem 2 × 10⁻⁴, codificador congelado;
- **chips:** os mesmos 16 508, de 256 × 256 px com passo 128;
- **avaliação:** as mesmas 3 ortofotos de teste, com as mesmas referências e métricas.

O ortomosaico com o MDS é criado pelo `0_Ortomosaico/04_Adiciona_MDS.py`. Os scripts estão na pasta acima (`07`, `08` e `09_*_MDS.py`).

- **Modelo:** `unet_resnet50_b8_20261206_174346`. Fez 20/20 épocas, a melhor foi a 17, e o F1 de validação ficou em 0,786.
- **Data da avaliação:** 9 de dezembro de 2026.

## Resultados

Os valores são do total das 3 ortofotos de teste (3415 edifícios de referência), com a referência da edição cartográfica e os polígonos regularizados (produto final). Ao píxel, é a classificação.

| Métrica | A (RGB+NIR) | **D (+ MDS)** | B (+ nDSM) | D − A | B − A |
|---|---|---|---|---|---|
| F1 ao píxel | 0,775 | **0,770** | 0,830 | −0,005 | +0,055 |
| Kappa | 0,770 | **0,765** | 0,826 | −0,005 | +0,056 |
| Precisão por objeto | 0,611 | **0,596** | 0,699 | −0,015 | +0,088 |
| Sensibilidade por objeto | 0,540 | **0,523** | 0,644 | −0,018 | +0,104 |
| **F1 por objeto** | 0,574 | **0,557** | 0,670 | **−0,017** | **+0,097** |
| Cobertura ≥ 50 % | 78,2 % | **76,5 %** | 82,6 % | −1,7 p.p. | +4,4 p.p. |
| Fusões | 216 | **225** | 194 | +9 | −22 |
| IoU médio dos detetados | 0,668 | **0,666** | 0,715 | −0,002 | +0,047 |
| Deslocamento do centroide | 1,89 m | **1,91 m** | 1,49 m | +0,02 m | −0,40 m |
| Distância média entre contornos | 1,23 m | **1,25 m** | 0,99 m | +0,02 m | −0,25 m |

### Por ortofoto (F1 por objeto)

| Ortofoto | Tipo | A | **D** | B |
|---|---|---|---|---|
| 126-I-3 | urbana | 0,612 | **0,598** | 0,687 |
| 126-II-3 | mista | 0,543 | **0,523** | 0,677 |
| 126-IV-1 | dispersa | 0,558 | **0,544** | 0,642 |

### Deteção por classe de área (IoU ≥ 0,5)

| Área do edifício | N.º | A | **D** | B |
|---|---|---|---|---|
| < 25 m² | 237 | 9,7 % | **8,9 %** | 13,5 % |
| 25–50 m² | 489 | 29,0 % | **27,6 %** | 36,0 % |
| 50–100 m² | 684 | 41,2 % | **40,9 %** | 55,7 % |
| 100–200 m² | 1011 | 65,6 % | **62,0 %** | 78,8 % |
| > 200 m² | 994 | 73,9 % | **72,6 %** | 81,8 % |

Com a referência da fotogrametria os resultados são praticamente iguais: F1 por objeto de 0,556, contra 0,557 com a edição.

## Conclusões

1. **O MDS não acrescenta informação útil.** Em todas as métricas, ortofotos e classes de área, a fase D fica igual à A ou ligeiramente abaixo (−0,005 no F1 ao píxel e −0,017 no F1 por objeto). Diferenças desta ordem estão dentro da variação esperada entre treinos, porque cada fase tem um só treino. Por isso, a conclusão segura é que **o MDS não melhora** os resultados, e não que os piora.

2. **O ganho da fase B vem da altura normalizada (nDSM).** O nDSM melhora todas as métricas: +0,097 no F1 por objeto, +0,104 na sensibilidade e −22 fusões. O MDS, que vem dos mesmos dados LiDAR, não melhora nenhuma. O que ajuda o modelo é saber **quanto um objeto se eleva acima do terreno**, não a que altitude está.

3. **Porque é que o MDS não funciona:**
   - **O valor depende sobretudo do relevo.** Na folha 126 a altitude varia mais de 1000 m. Um telhado no vale e um campo na encosta podem ter o mesmo valor, por isso o MDS, sozinho, não distingue um edifício do terreno.
   - **A resolução vertical é grosseira.** Em 8 bits, cada nível vale cerca de 4,15 m. Um edifício de um ou dois pisos destaca-se só 1 ou 2 níveis do terreno à volta. No nDSM, cada nível vale cerca de 0,16 m.
   - **Calcular a diferença local não é trivial para a rede.** A rede teria de subtrair, ela própria, o terreno à volta de cada objeto a partir de valores grosseiros, com o codificador congelado e os pesos da 5.ª banda sem pré-treino. O nDSM já traz essa subtração feita.

4. **A geometria também não melhora.** O deslocamento do centroide (1,91 m) e a distância entre contornos (1,25 m) ficam iguais aos da fase A. Com o nDSM, os contornos aproximam-se cerca de 0,25 m e os centroides cerca de 0,40 m da referência, porque o nDSM marca onde está o telhado.

5. **Implicação prática:** para usar dados LiDAR na extração de edifícios, é preciso **normalizar a superfície pelo terreno** (MDS − MDT). Juntar o MDS diretamente como banda não traz benefício.

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `tabela_comparativa.txt` | resumo (total das 3 ortofotos, as duas referências) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por ortofoto e produto (classificação, polígonos regularizados) |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados), por ortofoto |
| `metricas_por_area.csv` | deteção e cobertura por classe de área |
| `log_avaliacao.txt` | registo da avaliação |

Os valores das fases A e B usados na comparação estão em `../../1_4bandas_NIR/resultados/126-4bandas` e `../../2_5bandas_nDSM/resultados/126-5bandas`. A tabela A × B × D também pode ser gerada pelo `4_Avaliacao_Figuras/14_comparar_MDS.py`.
