# -*- coding: utf-8 -*-
r"""
99_esperar_unet_e_avaliar.py

Espera que a U-Net (2.o treino, sem representacao = 9) termine o treino e, a seguir, corre o
30_avaliar_ocupacao.py com a opcao --cpu, ao mesmo tempo que o treino continua
na GPU com o DeepLabV3. A avaliacao corre SEMPRE no CPU, para nunca ocupar a GPU
(nem sequer nos minutos entre o fim da U-Net e o arranque do DeepLabV3).

O fim da U-Net e detetado de duas formas (basta uma):
  1. no relatorio do treino aparece a linha "MODELO: deeplabv3_r50"
     (escrita pelo 25_treinar_fase1_ocupacao.py logo depois de a U-Net terminar);
  2. ja nao existe nenhum processo python a correr o 25_treinar_fase1_ocupacao.py
     (cobre o caso de o treino terminar ou parar inesperadamente).
Antes de avaliar, confirma que a U-Net tem o .dlpk (ou seja, que treinou bem).

Correr numa SEGUNDA janela do Python Command Prompt, com o treino a decorrer na outra:
    python "D:\Users\Cap_Almeida\Projeto\Python\3_OcupacaoSolo\99_esperar_unet_e_avaliar.py"
"""
import os
import sys
import glob
import time
import subprocess
from datetime import datetime

# =============================== CONFIGURACAO ===============================
RELATORIO_TREINO = r"D:\DL\Modelos\126_modelos_ocupacao_2v\treino_fase1_relatorio.txt"
MARCA_FIM_UNET = "MODELO: deeplabv3_r50"
PASTA_UNET = r"D:\DL\Modelos\126_modelos_ocupacao_2v\unet_r50"
NOME_SCRIPT_TREINO = "25_treinar_fase1_ocupacao"

SCRIPT_AVALIACAO = r"D:\Users\Cap_Almeida\Projeto\Python\3_OcupacaoSolo\Unet\30_avaliar_ocupacao.py"
ARGS_AVALIACAO = ["--cpu"]

INTERVALO_S = 600          # verifica de 10 em 10 minutos
ESPERA_FINAL_S = 120       # margem depois do fim da U-Net
LOG_CADEIA = r"D:\DL\Modelos\log_cadeia_ocupacao.txt"
# ============================================================================


def registo(msg):
    linha = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(linha, flush=True)
    os.makedirs(os.path.dirname(LOG_CADEIA), exist_ok=True)
    with open(LOG_CADEIA, "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def marca_no_relatorio():
    if not os.path.exists(RELATORIO_TREINO):
        return False
    with open(RELATORIO_TREINO, encoding="utf-8", errors="ignore") as f:
        return MARCA_FIM_UNET in f.read()


def processos_treino():
    """PIDs dos processos python a correr o script de treino (None se nao for possivel saber)."""
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
           "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    pids = []
    for linha in out.splitlines():
        if "|" not in linha:
            continue
        pid, cmdline = linha.split("|", 1)
        if NOME_SCRIPT_TREINO in cmdline and pid.strip() != str(os.getpid()):
            pids.append(pid.strip())
    return pids


def unet_terminou():
    if marca_no_relatorio():
        return True, "o treino passou ao DeepLabV3"
    pids = processos_treino()
    if pids is not None and not pids:
        return True, "o processo do treino ja nao existe"
    return False, ""


def main():
    # verificacoes no inicio, para nao esperar horas em vao
    if not os.path.exists(SCRIPT_AVALIACAO):
        print(f"ERRO: o script de avaliacao nao existe: {SCRIPT_AVALIACAO}")
        return
    with open(SCRIPT_AVALIACAO, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    if "FORCAR_CPU" not in txt:
        print("ERRO: o 30_avaliar_ocupacao.py nao tem a opcao --cpu (versao antiga?). "
              "A avaliacao podia ocupar a GPU durante o treino.")
        return
    ativas = [l for l in txt.splitlines() if "unet_r50_v2" in l and not l.strip().startswith("#")]
    if not ativas:
        print("ERRO: a U-Net v2 nao esta ativa na lista MODELOS do 30_avaliar_ocupacao.py")
        return
    if not os.path.exists(RELATORIO_TREINO):
        print(f"ERRO: o relatorio do treino nao existe: {RELATORIO_TREINO}")
        return
    pids = processos_treino()
    if pids is not None and not pids and not marca_no_relatorio():
        print(f"ERRO: nao encontrei nenhum processo a correr o {NOME_SCRIPT_TREINO} "
              "e a U-Net ainda nao terminou no relatorio. O treino esta a correr?")
        return

    registo(f"A espera do fim da U-Net (processos do treino: {pids}). "
            f"Depois corre: {os.path.basename(SCRIPT_AVALIACAO)} {' '.join(ARGS_AVALIACAO)}")
    while True:
        fim, motivo = unet_terminou()
        if fim:
            break
        time.sleep(INTERVALO_S)
        print(f"[{datetime.now():%Y-%m-%d %H:%M}] U-Net ainda a treinar", flush=True)

    registo(f"U-Net terminada ({motivo}). Avaliacao dentro de {ESPERA_FINAL_S} s.")
    time.sleep(ESPERA_FINAL_S)

    if not glob.glob(os.path.join(PASTA_UNET, "*.dlpk")):
        registo(f"ERRO: a U-Net nao tem .dlpk em {PASTA_UNET} (o treino falhou?). "
                "Avaliacao nao corrida - ver o relatorio do treino.")
        return

    nome = os.path.basename(SCRIPT_AVALIACAO)
    registo(f"INICIO {nome} {' '.join(ARGS_AVALIACAO)}")
    t0 = time.time()
    res = subprocess.run([sys.executable, SCRIPT_AVALIACAO] + ARGS_AVALIACAO,
                         cwd=os.path.dirname(SCRIPT_AVALIACAO))
    horas = (time.time() - t0) / 3600
    if res.returncode == 0:
        registo(f"FIM {nome} | correu bem | {horas:.2f} h")
    else:
        registo(f"ERRO {nome} | codigo {res.returncode} | {horas:.2f} h")


if __name__ == "__main__":
    main()