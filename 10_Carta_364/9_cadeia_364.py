# -*- coding: utf-8 -*-
r"""
9_cadeia_364.py - corre SEM VIGILANCIA a avaliacao da folha 364 (varios dias).

1. VERIFICACOES no arranque (feitas logo, enquanto ainda esta ao computador):
   - todos os scripts e o comum_364.py existem;
   - nenhum script tem MODO_TESTE = True;
   - o ortomosaico e a cartografia da 364 existem.
   Se alguma falhar, a cadeia NAO arranca e diz porque.
2. ESPERA que o treino em curso termine (processo ESPERAR_PID, ver no nvidia-smi a linha
   "...arcgispro-py3\python.exe") e depois mais ESPERA_FINAL_S, para a GPU libertar a memoria.
   ESPERAR_PID = None -> comeca logo.
3. CORRE os scripts, um de cada vez, no mesmo Python. Se um falhar, volta a tenta-lo
   (TENTATIVAS); as classificacoes ja feitas sao reaproveitadas, por isso a repeticao so
   refaz o que faltou. Depois passa ao seguinte.
4. Mantem o Windows ACORDADO enquanto corre (nao suspende nem hiberna; o ecra pode desligar).

Tudo fica registado em log_cadeia_364.txt (nesta pasta) e nos logs de cada script.

Correr numa SEGUNDA janela do Python Command Prompt do ArcGIS Pro (ArcGIS Pro FECHADO):
    cd D:\Users\Cap_Almeida\Projeto\Python\10_Carta_364
    python 9_cadeia_364.py
NAO fechar essa janela. Numa maquina virtual por ambiente remoto: DESLIGAR a ligacao
(fechar a janela do Ambiente de Trabalho Remoto), NUNCA "Terminar sessao".
"""
import os
import re
import sys
import time
import subprocess
from datetime import datetime

PASTA = os.path.dirname(os.path.abspath(__file__))

# =============================== CONFIGURACAO ===============================
SCRIPTS = [
    "1_avaliar_construcoes_364.py",    # construcoes (o mais longo: ~1-2 dias)
    "1b_cobertura_construcoes_364.py", # cobertura 10-50 % e IoU 0,3 (minutos; usa a gdb do 1)
    "2_avaliar_rviaria_364.py",        # rede viaria (~10-12 h)
    "3b_avaliar_ocupacao_364.py",      # ocupacao do solo (TTA)
    "3c_agregacoes_ocupacao_364.py",   # agregacoes de classes (segundos; usa as matrizes do 3b)
]
# ja corridos: 0_verificar_dominio_126_364.py e 3a_rotulos_ocupacao_364.py

ESPERAR_PID = None          # PID do treino em curso (nvidia-smi); None = nao esperar
INTERVALO_S = 300           # verificar de 5 em 5 minutos
ESPERA_FINAL_S = 180        # margem depois do fim do treino
TENTATIVAS = 2              # cada script corre no maximo 2 vezes se falhar

# ficheiros que tem de existir antes de arrancar
FICHEIROS_NECESSARIOS = [
    os.path.join(PASTA, "comum_364.py"),
    r"D:\Users\Cap_Almeida\Projeto\364\Ortomosaico\364.tif",
    r"D:\Users\Cap_Almeida\Projeto\M888_SHP\SHP\Conversoes_DGN2SHP\364\a_constr_364.shp",
    r"D:\Users\Cap_Almeida\Projeto\M888_SHP\SHP\Conversoes_DGN2SHP\364\l_vias_364.shp",
    r"D:\Users\Cap_Almeida\Projeto\M888_SHP\SHP\Conversoes_DGN2SHP\364\a_vegetacao_364.shp",
    r"D:\Users\Cap_Almeida\Projeto\M888_SHP\SHP\Conversoes_DGN2SHP\364\a_hidro_364.shp",
    r"D:\Users\Cap_Almeida\Projeto\364\Verificacoes_dominio\radiometria_por_orto.csv",
    r"D:\Users\Cap_Almeida\Projeto\364\364_OcupacaoSolo\rotulos_ocupacao\rotulos_ocupacao.shp",
    # modelos so RGB
    r"D:\DL\Modelos\126_construcoes_rgb_e50_pa",
    r"D:\DL\Modelos\126_construcoes_rgb",
    r"D:\DL\Modelos\126_RViaria_RGB\mtre_rede_viaria_rgb_resnet50_b8_lrauto_treino_20261129_2012",
    r"D:\DL\Modelos\126_RViaria_RGB\mtre_ferrovia_rgb_resnet50_b8_lrauto_treino_20261130_1308",
    r"D:\DL\Modelos\126_ocupacao_RGB\deeplabv3_r50",
    r"D:\DL\Modelos\126_ocupacao_RGB\samlora",
    r"D:\DL\Modelos\126_ocupacao_RGB\unet_r50",
]
LOG = os.path.join(PASTA, "log_cadeia_364.txt")
# ============================================================================


def log(msg):
    linha = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(linha, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def manter_acordado(ligar=True):
    """Impede o Windows de suspender/hibernar enquanto a cadeia corre."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        estado = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if ligar else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(estado)
        return True
    except Exception:
        return False


def processo_ativo(pid):
    try:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                           timeout=60)
        return str(pid) in r.stdout
    except Exception:
        return False


def verificacoes():
    erros = []
    for s in SCRIPTS:
        caminho = os.path.join(PASTA, s)
        if not os.path.exists(caminho):
            erros.append(f"nao existe o script {s}")
            continue
        with open(caminho, encoding="utf-8", errors="ignore") as f:
            if re.search(r"^MODO_TESTE\s*=\s*True", f.read(), re.M):
                erros.append(f"{s} tem MODO_TESTE = True (por False)")
    for f in FICHEIROS_NECESSARIOS:
        if not os.path.exists(f):
            erros.append(f"nao existe {f}")
    if ESPERAR_PID is not None and not processo_ativo(ESPERAR_PID):
        erros.append(f"o processo {ESPERAR_PID} nao esta a correr (confirmar o PID no nvidia-smi, "
                     f"ou ESPERAR_PID = None se o treino ja acabou)")
    return erros


def main():
    erros = verificacoes()
    if erros:
        print("A CADEIA NAO ARRANCOU:\n  - " + "\n  - ".join(erros))
        return
    acordado = manter_acordado(True)
    log("=" * 60)
    log(f"Cadeia 364 | {len(SCRIPTS)} scripts: {SCRIPTS} | python: {sys.executable}")
    log(f"Verificacoes OK | Windows mantido acordado: {'sim' if acordado else 'NAO (verificar energia)'}")

    if ESPERAR_PID is not None:
        log(f"A espera que o treino (PID {ESPERAR_PID}) termine...")
        while processo_ativo(ESPERAR_PID):
            time.sleep(INTERVALO_S)
        log(f"Treino terminado. Primeiro script dentro de {ESPERA_FINAL_S} s.")
        time.sleep(ESPERA_FINAL_S)

    resumo = []
    for i, s in enumerate(SCRIPTS, 1):
        for tentativa in range(1, TENTATIVAS + 1):
            log(f"[{i}/{len(SCRIPTS)}] INICIO {s} (tentativa {tentativa}/{TENTATIVAS})")
            t0 = time.time()
            try:
                codigo = subprocess.run([sys.executable, os.path.join(PASTA, s)], cwd=PASTA).returncode
            except Exception as e:
                codigo = f"excecao: {e}"
            h = (time.time() - t0) / 3600
            log(f"[{i}/{len(SCRIPTS)}] {'OK' if codigo == 0 else f'ERRO ({codigo})'} {s} | {h:.2f} h")
            if codigo == 0:
                break
            if tentativa < TENTATIVAS:
                log("   nova tentativa dentro de 10 min")
                time.sleep(600)
        resumo.append(f"{s}: {'OK' if codigo == 0 else 'ERRO'} ({h:.1f} h na ultima tentativa)")

    log("Cadeia terminada:\n  " + "\n  ".join(resumo))
    manter_acordado(False)


if __name__ == "__main__":
    main()