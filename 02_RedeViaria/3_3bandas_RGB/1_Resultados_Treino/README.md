# Registos dos treinos – 3 bandas (R, G, B)

Registos gravados pelo `43_Treino_RViaria_rgb.py`. Cada pasta `<modelo>_registo` tem:

- `parametros.json`: configuração do treino, número de chips, número de bandas, modelo de
  4 bandas equivalente e versões do software;
- `mensagens.txt`: mensagens do `TrainDeepLearningModel`, com a perda e as métricas por época;
- `resumo.json`: início, fim, duração, estado, lote e taxa de aprendizagem usada.

`resumo_treinos.csv` é o resumo das experiências de `D:\DL\Modelos\126_RViaria_RGB` (os dois
treinos, ambos concluídos e usados). `epocas_treinos.csv` junta as épocas dos dois modelos,
extraídas dos `mensagens.txt` (mesmo formato das outras variantes).
