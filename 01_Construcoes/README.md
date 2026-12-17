# Extração de edifícios – folha 126 (Peso da Régua)

Scripts, resultados e figuras da extração automática de edifícios por segmentação semântica (deep learning) no ArcGIS Pro 3.6, para a produção da carta topográfica 1:25 000.

Foram comparadas três arquiteturas (U-Net, DeepLabV3 e SAMLoRA) com cinco combinações de bandas:

| Fase | Pasta | Bandas de entrada | Modelos | Treino |
|---|---|---|---|---|
| **A** | `1_4bandas_NIR` | R, G, B, NIR | 9 (U-Net ResNet-34/50/101/152, DeepLabV3 ResNet-34/50/101, SAMLoRA ViT-B/L) | 20 épocas fixas |
| **B** | `2_5bandas_MDS` | R, G, B, NIR + MDS (altitude absoluta) | U-Net ResNet-50 | 20 épocas fixas |
| **C** | `3_5bandas_nDSM` | R, G, B, NIR + nDSM | 4 (U-Net ResNet-50 e 152, DeepLabV3 ResNet-101, SAMLoRA ViT-L) | 20 épocas fixas |
| **D** | `4_3bandas_RGB` | R, G, B | os 4 da fase C | até 50 épocas, paragem antecipada (parou após: U-Net R50 25, U-Net R152 12, DeepLab 12, SAMLoRA 34 épocas) |
| **E** | `5_4bandas_RGB_nDSM` | R, G, B + nDSM | os 4 da fase C | até 50 épocas, paragem antecipada (parou após: U-Net R50 18, U-Net R152 28, DeepLab 9, SAMLoRA 14 épocas) |

As fases estão ordenadas primeiro com NIR (A, B, C) e depois sem NIR (D, E). Nos CSV de avaliação e nas pastas do PC, os grupos mantêm os nomes com que foram criados, pela ordem cronológica dos testes: `faseA_4bandas` (A), `faseD_mds` (B), `faseB_ndsm` (C), `faseC_rgb` (D) e `faseE_rgb_ndsm` (E).

Em todas as fases, os vetores de edifícios são usados na **posição original** da restituição (ao nível do telhado), e a avaliação é feita contra essa posição. Os chips (16 508, de 256 × 256 px com passo 128) são os mesmos em todas as fases; só mudam as bandas.

## Conclusão geral

**O que melhora a extração de edifícios é a altura dos objetos acima do terreno (nDSM). O NIR e a altitude absoluta (MDS) não acrescentam nada. A melhor arquitetura é a U-Net.**

- **O nDSM dá +0,09 a +0,10 no F1 por objeto** à U-Net, com ou sem NIR (C − A e E − D). Deteta mais edifícios, faz menos fusões e aproxima os polígonos da referência cerca de 0,3–0,4 m.
- **O NIR não conta:** só com RGB, a U-Net R50 fica ao nível das 4 bandas (D ≈ A), e o RGB + nDSM fica ao nível das 5 bandas (E ≈ C).
- **O MDS não conta:** com a altitude absoluta como 5.ª banda, os resultados ficam iguais aos da fase A (B ≈ A).
- **A U-Net ResNet-50 é o melhor modelo.** O melhor resultado obtido é RGB + nDSM, com F1 por objeto de 0,687. O codificador conta pouco: as ResNet-50 e 152 dão praticamente o mesmo.
- **O regime de treino não foi igual em todas as fases.** As fases D e E usaram paragem antecipada, que cortou cedo alguns modelos (U-Net R152 na fase D, DeepLab e SAMLoRA na fase E). Cada configuração tem um só treino, por isso diferenças de ±0,02 não são conclusivas.

## Resultados principais

Total das 3 ortofotos de teste (3415 edifícios de referência), referência da edição cartográfica, polígonos regularizados.

### F1 por objeto, por modelo e fase

| Modelo | A (RGB+NIR) | B (RGB+NIR+MDS) | C (RGB+NIR+nDSM) | D (RGB) | E (RGB+nDSM) |
|---|---|---|---|---|---|
| U-Net ResNet-50 | 0,574 | 0,557 | 0,670 | 0,596 | **0,687** |
| U-Net ResNet-152 | 0,580 | — | 0,669 | 0,524 \* | 0,679 |
| DeepLabV3 ResNet-101 | 0,539 | — | 0,593 | 0,497 \* | 0,576 \* |
| SAMLoRA ViT-L | 0,505 | — | 0,586 | 0,558 † | 0,544 \* |

\* Modelo cortado cedo pela paragem antecipada.
† Treinou 34 épocas, contra 20 na fase A.

### U-Net ResNet-50 nas cinco fases

| Métrica | A | B | C | D | E |
|---|---|---|---|---|---|
| F1 ao píxel | 0,775 | 0,770 | **0,830** | 0,779 | 0,826 |
| Kappa | 0,770 | 0,765 | **0,826** | 0,774 | 0,822 |
| Precisão por objeto | 0,611 | 0,596 | 0,699 | 0,637 | **0,740** |
| Sensibilidade por objeto | 0,540 | 0,523 | **0,644** | 0,560 | 0,641 |
| **F1 por objeto** | 0,574 | 0,557 | 0,670 | 0,596 | **0,687** |
| Cobertura ≥ 50 % | 78,2 % | 76,5 % | **82,6 %** | 77,4 % | 80,2 % |
| Fusões | 216 | 225 | **194** | 215 | **194** |
| Deslocamento do centroide | 1,89 m | 1,91 m | **1,49 m** | 1,80 m | 1,52 m |
| Distância média entre contornos | 1,23 m | 1,25 m | **0,99 m** | 1,20 m | 1,01 m |

O desvio residual (cerca de 1,5 m) resulta de a ortofotografia ter sido retificada com o MDT, o que desloca os telhados até cerca de 2 m. As referências da edição e da fotogrametria dão resultados praticamente iguais (diferenças ≤ 0,006 no F1 por objeto).

A tabela completa (todas as métricas e as diferenças entre fases) está em `6_Avaliacao_Figuras/comparacao_fases/comparacao_fases.txt`, gerada pelo `16_comparar_todas.py`. Cada fase tem a análise completa no README da sua pasta `2_Avaliacao/`:

| Fase | Pasta | Conclusão |
|---|---|---|
| A | `1_4bandas_NIR/2_Avaliacao` | a U-Net é a melhor arquitetura; o codificador conta pouco |
| B | `2_5bandas_MDS/2_Avaliacao` | o MDS não melhora |
| C | `3_5bandas_nDSM/2_Avaliacao` | o nDSM melhora todos os modelos (+0,054 a +0,097 no F1 por objeto) |
| D | `4_3bandas_RGB/2_Avaliacao` | sem o NIR, a U-Net não perde nada |
| E | `5_4bandas_RGB_nDSM/2_Avaliacao` | RGB + nDSM chega aos resultados das 5 bandas |

## Estrutura

```
01_Construcoes/
├── 0_Preparacao/                       comum a todas as fases
│   ├── 03_Limpar_Constr_Projt.py       limpeza e projeção dos edifícios (+ campo classe = 1)
│   └── 06_separar_treino_teste.py      separação treino/teste, máscara e zona de teste
├── 1_4bandas_NIR/                      fase A
│   ├── 07_exportar_chips.py            chips de treino (4 bandas)
│   ├── 08_treinar_modelos.py           treino
│   ├── 1_Resultados_Treino/            registos do treino (log, resumo, épocas)
│   └── 2_Avaliacao/                    resultados e análise da fase A
├── 2_5bandas_MDS/                      fase B
│   ├── comum_MDS.py                    configuração
│   ├── 07_exportar_chips_MDS.py        verifica o 126_MDS.tif e exporta os chips (usa o 07 da fase A)
│   ├── 08_treinar_modelos_MDS.py       treino da U-Net ResNet-50 (usa o 08 da fase C)
│   ├── 09_avaliar_modelos_MDS.py       avaliação (usa o 09)
│   ├── 1_Resultados_Treino/            registos do treino (log, resumo, épocas)
│   └── 2_Avaliacao/                    resultados e análise da fase B
├── 3_5bandas_nDSM/                     fase C
│   ├── 07_exportar_chips_nDSM.py       chips de treino (5 bandas)
│   ├── 08_treinar_modelos_nDSM.py      treino (com SALTAR_CONCLUIDOS)
│   ├── 11_teste_ndsm_zero.py           teste de utilização da banda nDSM
│   ├── 1_Resultados_Treino/            registos do treino (log, resumo, épocas)
│   └── 2_Avaliacao/                    resultados e análise da fase C
├── 4_3bandas_RGB/                      fase D
│   ├── comum_RGB.py                    configuração (pastas, épocas, paragem, modelos)
│   ├── 07_exportar_chips_RGB.py        ortomosaico RGB e chips (usa o 07 da fase A)
│   ├── 08_treinar_modelos_RGB.py       treino dos 4 modelos (usa o 08 da fase C)
│   ├── 09_avaliar_modelos_RGB.py       avaliação (usa o 09)
│   ├── 1_Resultados_Treino/            registos do treino (+ U-Net R152 com 20 épocas)
│   └── 2_Avaliacao/                    resultados e análise da fase D
├── 5_4bandas_RGB_nDSM/                 fase E
│   ├── comum_RGB_nDSM.py               configuração
│   ├── 07_exportar_chips_RGB_nDSM.py   verifica o 126_RGB_nDSM.tif e exporta os chips (usa o 07 da fase A)
│   ├── 08_treinar_modelos_RGB_nDSM.py  treino dos 4 modelos (usa o 08 da fase C)
│   ├── 09_avaliar_modelos_RGB_nDSM.py  avaliação (usa o 09)
│   ├── 1_Resultados_Treino/            registos do treino (log, resumo, épocas)
│   └── 2_Avaliacao/                    resultados e análise da fase E
└── 6_Avaliacao_Figuras/                comum a todas as fases
    ├── 09_avaliar_modelos.py           avaliação na zona de teste (píxel e objeto), por grupos
    ├── 10_figuras.py                   mapas de erros e comparação fase A × fase C
    ├── 11_figuras_2.py                 figuras da tese com arcpy (2, 3, 4, 5, 7, 13)
    ├── 12_figuras_sem_arcpy.py         figuras da tese sem arcpy (1, 6, 8, 9, 12)
    ├── 13_comparar_fases.py            tabela A × C × D (lê os CSV do 09)
    ├── 14_comparar_MDS.py              tabela A × B × C
    ├── 15_comparar_RGB_nDSM.py         tabela A × C × D × E
    ├── 16_comparar_todas.py            comparação de TODAS as fases a partir das pastas 2_Avaliacao/ (sem arcpy)
    ├── comparacao_fases/               saídas do 16 (tabelas .txt/.csv e gráfico do F1 por objeto)
    └── figuras/                        figuras geradas pelo 10_figuras.py
```

Os ortomosaicos das fases B e E são criados na pasta `00_Ortomosaico` da raiz do repositório:
- `04_Adiciona_MDS.py`: as 4 bandas mais o MDS em 8 bits, a cerca de 4,15 m por nível;
- `04b_Adiciona_nDSM_RGB.py`: as bandas R, G e B mais a banda do nDSM copiada da 5.ª banda da fase C, por isso o nDSM é idêntico ao dos treinos da fase C.

Os scripts das fases B, D e E não copiam código. Carregam o 07, o 08 e o 09 originais (procurados nas subpastas de `01_Construcoes`), mudam só a configuração e chamam o `main()` de cada um. Assim os chips, o treino e as métricas são exatamente os das fases A e C.

## Cadeia de processamento

| N.º | Script | Entradas | Saídas |
|---|---|---|---|
| 03 | `03_Limpar_Constr_Projt.py` | `a_constr.shp`, ortomosaico | `a_constr_Limpa.shp` |
| 06 | `06_separar_treino_teste.py` | `a_constr_Limpa.shp`, `ortos_grelha.shp` | `zona_teste.shp`, `mascara_treino.shp`, `a_constr_treino.shp`, `a_constr_teste.shp`, `a_constr_margens_teste.shp` |
| 07 | `07_exportar_chips[_nDSM\|_RGB\|_MDS\|_RGB_nDSM].py` | ortomosaico, `a_constr_treino.shp`, `mascara_treino.shp` | chips 256 × 256 px (passo 128), *Classified Tiles* |
| 08 | `08_treinar_modelos[_nDSM\|_RGB\|_MDS\|_RGB_nDSM].py` | chips | modelos (`.dlpk`), `log_treinos.txt`, `resumo_treinos.csv`, `epocas_treinos.csv` |
| 09 | `09_avaliar_modelos[_RGB\|_MDS\|_RGB_nDSM].py` | modelos, ortomosaico, `a_constr_Limpa.shp`, `zona_teste.shp` | `metricas_*.csv`, `tabela_comparativa.txt`, classificações, polígonos regularizados |
| 10–12 | `10_figuras.py`, `11_figuras_2.py`, `12_figuras_sem_arcpy.py` | pastas de avaliação, logs de treino, vetores | figuras PNG |
| 11 | `11_teste_ndsm_zero.py` | um modelo da fase C e a sua avaliação | comparação com o nDSM substituído por zeros |
| 13–15 | `13_comparar_fases.py`, `14_comparar_MDS.py`, `15_comparar_RGB_nDSM.py` | `metricas_*.csv` das várias fases (pastas do PC) | `comparacao_fases_ACD`, `_ABC` e `_ACDE` (`.txt` e `.csv`) |
| 16 | `16_comparar_todas.py` | `metricas_*.csv` das 5 pastas `2_Avaliacao/` do repositório | `comparacao_fases/`: tabelas, diferenças entre fases e gráfico |

### Descrição dos passos

1. **Limpeza (03)** – projeta os edifícios para o sistema do ortomosaico (se necessário), elimina os polígonos fora do ortomosaico e os que não são edifícios visíveis (campos de jogos, limites, piscinas, infraestruturas elétricas). As ruínas são mantidas.
2. **Treino/teste (06)** – reserva três ortofotos para teste (126-I-3 urbana, 126-II-3 mista, 126-IV-1 dispersa) e usa as restantes 13 no treino. Os edifícios que atravessam o limite (margens) ficam no treino; a máscara impede que os chips entrem na zona de teste.
3. **Chips (07)** – 256 × 256 px a 0,5 m, passo de 128 px, só chips com edifícios; verifica que nenhum chip interseta a zona de teste. As posições dos chips são as mesmas em todas as fases.
4. **Treino (08)** – parâmetros iguais para todos os modelos: lote 8, 10 % de validação, taxa de aprendizagem fixa de 2 × 10⁻⁴, codificador pré-treinado e congelado, `class_balancing`.
   - **Fases A, B e C:** 20 épocas fixas.
   - **Fases D e E:** até 50 épocas com paragem antecipada (`EPOCAS` e `PARAGEM` no `comum_*.py`).

   Em todos os casos é gravado o modelo da melhor época. Os scripts das fases B a E saltam os modelos já concluídos (`SALTAR_CONCLUIDOS`).
5. **Avaliação (09)** – classifica cada ortofoto de teste com 256 m de contexto (bordas exteriores espelhadas), vectoriza, limpa (buracos < 20 m², manchas < 10 m²) e regulariza (*Regularize Building Footprint*). Calcula:
   - **ao píxel**: matriz de confusão, UA, PA, OA, kappa, F1 e IoU, para a classificação e para os polígonos regularizados;
   - **por objeto**: correspondência 1:1 com IoU ≥ 0,5, precisão, sensibilidade, F1, cobertura (≥ 50 %), fusões, IoU médio, erro de área, deslocamento do centroide, distância entre contornos e deteção por classe de área.

   A avaliação é feita contra duas referências: a edição cartográfica e a restituição fotogramétrica.
6. **Figuras (10, 11, 12)**:
   - `10_figuras.py`: por arquitetura, melhores modelos e comparação fase A × fase C (mapas de erros: verde = correto, vermelho = falso positivo, azul = omitido);
   - `11_figuras_2.py` (com arcpy) e `12_figuras_sem_arcpy.py` (só matplotlib): figuras da tese (fluxo de trabalho, desvio dos telhados, nDSM, divisão treino/teste, chips, perda de validação, pós-processamento, critério de deteção, métricas, deteção por área, erros típicos). `python 11_figuras_2.py 4` refaz só a figura 4.
7. **Teste do nDSM (11)** – classifica com a banda do nDSM a zeros para verificar se o modelo usa efetivamente a altura.
8. **Comparação das fases (13 a 16)** – o `16_comparar_todas.py` junta as 5 fases a partir das pastas `2_Avaliacao/` do repositório e não precisa do arcpy nem das pastas do PC: `python 16_comparar_todas.py` (ou `--referencia fotogrametria`). Produz o F1 por objeto modelo × fase, todas as métricas, as diferenças entre fases (efeito do nDSM com e sem NIR, do NIR com e sem nDSM, do MDS), o F1 por ortofoto, a deteção por classe de área, a classificação de todos os modelos e um gráfico de barras. Os 13, 14 e 15 fazem o mesmo para subconjuntos de fases, a partir das pastas de avaliação do PC.

### Ficheiros de cada pasta `1_Resultados_Treino/`

| Ficheiro | Conteúdo |
|---|---|
| `log_treinos.txt` | registo completo do treino de cada modelo (parâmetros, perdas e métricas de cada época, duração) |
| `resumo_treinos.csv` | uma linha por modelo: épocas feitas, melhor época, perda de validação, precisão, sensibilidade e F1 de validação, duração |
| `epocas_treinos.csv` | uma linha por modelo e época: perda de treino, perda de validação, *accuracy*, *Dice*, tempo |

Na fase D, a subpasta `unet_resnet152_20epocas/` tem o treino de uma U-Net ResNet-152 RGB com 20 épocas fixas (o regime das fases A e C). Este modelo foi treinado antes dos modelos da fase D e não foi avaliado nas ortofotos de teste. No `log_treinos.txt` da fase C falta o cabeçalho da primeira sessão (início do treino do DeepLab), mas a tabela de épocas está completa. Os erros do SAMLoRA e da U-Net R152 às 13:49 de 30/10 foram causados pela cópia de chips para a pasta durante o treino; os dois modelos foram treinados de novo na sessão seguinte.

### Ficheiros de cada pasta `2_Avaliacao/`

| Ficheiro | Conteúdo |
|---|---|
| `README.md` | análise e conclusões da fase |
| `tabela_comparativa.txt` | resumo por modelo e referência (total das ortofotos) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por modelo, ortofoto e produto |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados) |
| `metricas_por_area.csv` | deteção e cobertura por classe de área (0–25, 25–50, 50–100, 100–200, > 200 m²) |
| `log_avaliacao.txt` | registo completo da avaliação |

## Requisitos

- ArcGIS Pro 3.6 com Image Analyst, Spatial Analyst e 3D Analyst.
- Bibliotecas de deep learning do ArcGIS Pro (PyTorch, fastai, `arcgis.learn`).
- GPU NVIDIA (usada uma RTX A4000 de 16 GB). Antes dos treinos: *CUDA – Sysmem Fallback Policy* = "Prefer No Sysmem Fallback" e "Modo de Edição Rápida" desativado na janela de comandos.

## Utilização

Os caminhos e parâmetros estão na secção `CONFIGURACAO` (ou `PARÂMETROS`) no início de cada script (nas fases B, D e E, no `comum_*.py`). Correr no *Python Command Prompt* do ArcGIS Pro, dentro da subpasta do script, com o ArcGIS Pro fechado nos scripts que usam a GPU:

```
cd D:\Users\Cap_Almeida\Projeto\Python\01_Construcoes\4_3bandas_RGB
python 08_treinar_modelos_RGB.py teste     (verificação: 1 época de cada tipo)
python 08_treinar_modelos_RGB.py
```

As pastas das fases B, D e E têm de estar ao lado das outras subpastas, porque os seus scripts carregam o 07, o 08 e o 09 das fases A e C.

Os scripts de treino e avaliação das fases A e C têm um `MODO_TESTE` para uma execução rápida de verificação.

## Dados

| Dados | Data |
|---|---|
| Ortofotografia | voo de maio de 2015 (aerotriangulação de 2018) |
| Vetores de edifícios (edição e restituição) | 2018 |
| MDS e MDT LiDAR (DGT) | 2024 |

Os dados não estão incluídos no repositório. A origem e o processamento da ortofotografia estão descritos no README da pasta `00_Ortomosaico`. Como as três fontes têm datas diferentes, alguns edifícios construídos ou demolidos entre 2015 e 2024 podem aparecer numa fonte e não noutra. Por exemplo, um edifício novo pode estar no nDSM e não estar na ortofotografia.
