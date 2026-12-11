# MTRE com nDSM (5 bandas: R, G, B, NIR, nDSM) – rede viária e ferrovia

Treino e avaliação do Multi-Task Road Extractor (MTRE) com o ortomosaico de 5 bandas
(`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126_ndsm\126_nDSM_5bandas_v2.tif`: R, G, B, NIR e
nDSM normalizado), para medir o efeito da altura acima do terreno em relação aos MTRE de 4 bandas
(`1_4bandas_NIR`):

| Modelo com nDSM | Modelo de 4 bandas equivalente |
|---|---|
| `mtre_rede_viaria_ndsm_resnet50_b8_lrauto_treino_20261126_1339` | `mtre_rede_viaria_resnet50_b8_lrauto_treino_20261016_1137` |
| `mtre_ferrovia_ndsm_resnet50_b8_lrauto_treino_20261127_0634` | `mtre_ferrovia_resnet50_b8_lrauto_treino_20261017_0209` |

A única diferença em relação aos MTRE de 4 bandas é a banda do nDSM. Tudo o resto é igual:

- etiquetas (`etiquetas_rede_viaria_binario.shp`, `etiquetas_ferrovia_binario.shp`) e área de treino;
- chips de 512 × 512 com passo de 256 (6694 na rede viária, 226 na ferrovia);
- ResNet-50 com LinkNet e os mesmos argumentos do MTRE
  (`gaussian_thresh 0.76;orient_bin_size 20;mtl_model linknet`);
- lote 8, 10 % de validação, paragem pela perda de validação e taxa de aprendizagem automática;
- até 50 épocas na rede viária e até 100 na ferrovia (poucos chips);
- ortos de teste e métricas.

Os pesos pré-treinados do ResNet-50 só existem para as bandas RGB; o arcgis.learn adapta a
primeira camada às 5 bandas, e a banda do nDSM começa sem pré-treino.

Os scripts confirmam a equivalência a partir do `parametros.json` do registo de treino de cada
MTRE de 4 bandas:

- o **42** compara, no fim da exportação, o número de chips com o do modelo de 4 bandas;
- o **43** compara, antes do treino, o número de chips e os parâmetros (épocas, lote, chip,
  argumentos, validação e monitor), avisa se houver diferenças e grava o modelo equivalente no
  `parametros.json` do novo treino.

## Conteúdo

```
2_5bandas_nDSM/
├── 42_Export_RViaria_ndsm.py     verificação do ortomosaico de 5 bandas e exportação dos chips
├── 43_Treino_RViaria_ndsm.py     treino dos dois MTRE
├── 44_avaliar_nDSM.py            avaliação: 4 bandas vs nDSM
├── 1_Resultados_Treino/          registos dos treinos (ver o README da pasta)
└── 2_Avaliacao/                  CSV da corrida oficial do 44 (20261127_111650)
```

## Ordem de execução

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `42_Export_RViaria_ndsm.py` | Verifica o ortomosaico de 5 bandas contra o `126.tif` (bandas, célula, sistema, grelha, bandas 1-4 iguais numa amostra, estatísticas do nDSM) e exporta os chips dos dois conjuntos (os já exportados são saltados) | `Training\rede_viaria_chip512_binario_ndsm`, `Training\ferrovia_chip512_binario_ndsm` |
| 2 | `43_Treino_RViaria_ndsm.py` com `MODO_TESTE = True` | 1 época: confirma que o MTRE aceita 5 bandas e mede o tempo por época | modelo de teste |
| 3 | `43_Treino_RViaria_ndsm.py` com `MODO_TESTE = False` | Treino real dos modelos com `ativo=True` | `D:\DL\Modelos\126_RViaria_nDSM\mtre_*_ndsm_resnet50_b8_lrauto_treino_*` |
| 4 | `44_avaliar_nDSM.py` | Avalia os MTRE de 4 bandas e com nDSM e compara-os | CSV em `D:\DL\Avaliacao\126_RViaria`, incluindo `comparacao_<corrida>.csv` |

Os scripts executam-se na linha de comandos (`arcgispro-py3`). O treino da ferrovia foi
encadeado no da rede viária com o `_arquivo/99_esperar_e_correr_ferrovia.py`, que espera que os
processos de treino libertem a GPU antes de lançar o 43.

## Treino

| Modelo | Épocas | Melhor época (valid_loss) | valid_loss | mIoU | Dice | Taxa de aprendizagem | Duração |
|---|---|---|---|---|---|---|---|
| MTRE rede viária nDSM | 24 | 19 | 0,1142 | 0,939 | 0,932 | 2,71e-4 | 886 min |
| MTRE rede viária 4 bandas | 25 | 18 | 0,1152 | 0,936 | 0,934 | 2,71e-4 | 872 min |
| MTRE ferrovia nDSM | 58 | 55 | 0,0391 | 0,956 | 0,953 | 1,30e-4 | 46 min |
| MTRE ferrovia 4 bandas | 53 | 46 | 0,0471 | 0,962 | 0,962 | 1,30e-4 | 39 min |

Na validação os dois pares de modelos são praticamente equivalentes. Na ferrovia, o Dice fica
abaixo de 0,1 até à época 12 (o modelo prevê só fundo) e só depois converge, como no modelo de
4 bandas. Os registos completos estão em `1_Resultados_Treino`.

## Avaliação

No `44_avaliar_nDSM.py` (código em `5_Avaliacao_Figuras/comum_avaliacao.py`), a entrada da
inferência dos modelos com nDSM é um recorte do ortomosaico de 5 bandas com a extensão e a grelha
exatas de cada ortofoto de teste, criado uma vez em `D:\DL\Avaliacao\126_RViaria\ortos_mosaicos`.
O resto do processo é igual ao dos modelos de 4 bandas: espelhamento das margens, três versões de
vetorização (`bruto`, `pos`, `centerline`) e as mesmas métricas. As inferências dos MTRE de 4
bandas são reutilizadas.

O `comparacao_<corrida>.csv` tem, para cada par (4 bandas, nDSM), a completeness, a correctness e
a quality dos dois modelos (TOTAL das 3 ortos) e a diferença nDSM − 4 bandas, por versão e
tolerância.

Corrida oficial em `2_Avaliacao/`: `*_20261127_111650.*`, já com a correção do recorte das
linhas extraídas (`recortar_linhas()`).

### Eixos, TOTAL das 3 ortos de teste, tolerância de 3 m

| Modelo | Versão | Completeness | Correctness | Quality |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | bruto | 0,617 | 0,829 | 0,545 |
| MTRE rede viária (nDSM) | bruto | 0,663 | 0,807 | 0,570 |
| MTRE rede viária (4 bandas) | pos | 0,611 | 0,835 | 0,540 |
| MTRE rede viária (nDSM) | pos | 0,659 | 0,814 | 0,568 |
| MTRE rede viária (4 bandas) | centerline | 0,598 | 0,828 | 0,528 |
| MTRE rede viária (nDSM) | centerline | 0,657 | 0,807 | 0,564 |
| MTRE ferrovia (4 bandas) | bruto | 0,564 | 0,161 | 0,143 |
| MTRE ferrovia (nDSM) | bruto | 0,564 | 0,171 | 0,151 |
| MTRE ferrovia (4 bandas) | pos | 0,559 | 0,179 | 0,157 |
| MTRE ferrovia (nDSM) | pos | 0,562 | 0,184 | 0,161 |
| MTRE ferrovia (4 bandas) | centerline | 0,572 | 0,152 | 0,137 |
| MTRE ferrovia (nDSM) | centerline | 0,581 | 0,159 | 0,143 |

### Completeness por tipo de via (rede viária, `bruto`, 3 m)

| Classe | 4 bandas | nDSM | Diferença |
|---|---|---|---|
| Caminho carreteiro | 0,513 | 0,591 | +0,078 |
| Caminho a pé / posto | 0,187 | 0,265 | +0,078 |
| Acesso auto | 0,796 | 0,817 | +0,022 |
| Estrada estreita | 0,900 | 0,906 | +0,006 |
| Estrada larga | 0,872 | 0,871 | −0,001 |
| Arruamento | 0,671 | 0,671 | 0,000 |
| Autoestrada | 0,547 | 0,497 | −0,050 |

### Por píxel (`pos`, TOTAL)

| Modelo | F1 via | IoU via | Kappa | F1 com 3 m de tolerância |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | 0,305 | 0,180 | 0,280 | 0,712 |
| MTRE rede viária (nDSM) | 0,287 | 0,168 | 0,261 | 0,701 |
| MTRE ferrovia (4 bandas) | 0,075 | 0,039 | 0,074 | 0,237 |
| MTRE ferrovia (nDSM) | 0,080 | 0,041 | 0,079 | 0,250 |

### Conclusões

- **Rede viária:** com o nDSM, a quality dos eixos sobe em todas as ortos, versões e tolerâncias
  (+2,5 a +3,6 pp a 3 m). O modelo extrai mais 25 km de eixos e recupera mais rede do que os falsos
  positivos que acrescenta (completeness +4,6 a +5,9 pp; correctness −2,1 a −2,3 pp).
- O ganho concentra-se nos caminhos de terra (carreteiros e de pé posto, cerca de +8 pp de
  completeness): o corredor da via tem nDSM próximo de 0 e fica delimitado pela altura das sebes,
  árvores e muros. As vias pavimentadas e urbanas já tinham contraste espectral suficiente. A
  descida na autoestrada (só 7,7 km, numa orto) pode dever-se a viadutos e taludes.
- **Por píxel**, a tendência inverte-se (IoU da via 0,180 → 0,168): as máscaras com nDSM são mais
  largas e ramificadas. Para uma carta vetorial interessam as métricas sobre os eixos.
- **Ferrovia:** sem diferença relevante (+0,4 a +0,8 pp de quality). A via-férrea está ao nível do
  solo (nDSM ≈ 0) e o problema dominante continua a ser a correctness baixa. A melhor versão é `pos`.
