# MTRE com RGB + nDSM (sem NIR) – rede viária e ferrovia

Treino e avaliação do Multi-Task Road Extractor (MTRE) com o ortomosaico RGB + nDSM de 4 bandas
(`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif`: R, G, B e nDSM,
8 bits, criado pelo `00_Ortomosaico/04b_Adiciona_nDSM_RGB.py`). A banda do nDSM é uma cópia exata da
5.ª banda do `126_nDSM_5bandas_v2.tif`, a usada no MTRE com nDSM.

Com esta variante ficam quatro combinações de bandas, todas com os mesmos parâmetros:

| Modelo | Bandas | Pasta |
|---|---|---|
| `mtre_*_resnet50_b8_lrauto_treino_…` | R, G, B, NIR | `MTRE` |
| `mtre_*_rgb_resnet50_…` | R, G, B | `3_3bandas_RGB` |
| `mtre_*_ndsm_resnet50_…` | R, G, B, NIR, nDSM | `2_5bandas_nDSM` |
| `mtre_*_rgb_ndsm_resnet50_…` | R, G, B, nDSM | `4_4bandas_RGB_nDSM` |

Comparações possíveis:

- **RGB + nDSM vs 4 bandas:** o NIR substituído pelo nDSM, com o mesmo número de bandas;
- **RGB + nDSM vs RGB:** o efeito do nDSM sem o NIR;
- **RGB + nDSM vs nDSM (5 bandas):** o efeito do NIR quando já há nDSM.

Tudo o resto é igual aos outros MTRE:

- etiquetas (`etiquetas_rede_viaria_binario.shp`, `etiquetas_ferrovia_binario.shp`) e área de treino;
- chips de 512 × 512 com passo de 256;
- ResNet-50 com LinkNet e os mesmos argumentos do MTRE;
- lote 8, paragem pela perda de validação e taxa de aprendizagem automática;
- até 50 épocas na rede viária e até 100 na ferrovia;
- ortos de teste e métricas.

Os pesos pré-treinados do ResNet-50 só existem para as bandas RGB; os da banda do nDSM começam
sem pré-treino, como no MTRE com nDSM.

A exportação usa `PARALELO = "50%"`, como as outras. Na ferrovia, isto faz com que alguns chips se
sobreponham, mas da mesma forma em todas as exportações: os conjuntos de chips continuam comparáveis.

## Ordem de execução

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 0 | `00_Ortomosaico/04b_Adiciona_nDSM_RGB.py` | Cria o ortomosaico RGB + nDSM (já feito) | `126_RGB_nDSM.tif` |
| 1 | `4_4bandas_RGB_nDSM/42_Export_RViaria_rgb_ndsm.py` | Verifica o ortomosaico (4 bandas, célula, sistema, grelha, bandas 1-3 iguais ao `126.tif` e banda 4 igual ao nDSM do ficheiro de 5 bandas, numa amostra) e exporta os chips dos dois conjuntos | `Training\rede_viaria_chip512_binario_rgb_ndsm`, `Training\ferrovia_chip512_binario_rgb_ndsm` |
| 2 | `4_4bandas_RGB_nDSM/43_Treino_RViaria_rgb_ndsm.py` | Treino dos dois modelos, um a seguir ao outro (`MODO_TESTE = True` para 1 época de teste) | `D:\DL\Modelos\126_RViaria_RGB_nDSM\mtre_*_rgb_ndsm_resnet50_b8_lrauto_treino_*` |
| 3 | `4_4bandas_RGB_nDSM/44_avaliar_RGB_nDSM.py` | Avalia os MTRE de 4 bandas, RGB e RGB + nDSM e compara-os | CSV em `D:\DL\Avaliacao\126_RViaria_RGB_nDSM`, incluindo `comparacao_<corrida>.csv` |

A exportação corre no processador e pode ser feita com outro treino a decorrer; o treino só deve
começar com a GPU livre.

Os scripts confirmam a equivalência com o MTRE de 4 bandas a partir do `parametros.json` do registo
de treino (pasta `<modelo>_registo`): o **42** compara o número de chips no fim da exportação e o
**43** compara o número de chips e os parâmetros antes do treino.

## Avaliação

No 44 (`44_avaliar_RGB_nDSM.py`, código em `5_Avaliacao_Figuras/comum_avaliacao.py`), para os modelos RGB + nDSM, a entrada da inferência é um recorte do `126_RGB_nDSM.tif` com a
extensão e a grelha exatas de cada ortofoto de teste, criado uma vez em
`D:\DL\Avaliacao\126_RViaria_RGB_nDSM\ortos_mosaicos\126_ndsm_126_RGB_nDSM`. As inferências de 4 bandas e
RGB são reutilizadas de `126_RViaria` e `126_RViaria_RGB` (`PASTAS_REUTILIZAR`). Os modelos ainda não
treinados são saltados. No fim, o `comparacao_<corrida>.csv` inclui os pares 4 bandas vs RGB + nDSM e
RGB vs RGB + nDSM (o modelo de base fica na coluna `modelo_4b`). Os CSV da corrida oficial ficam em
`2_Avaliacao/`.
