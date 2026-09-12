#!/usr/bin/env python3
"""Sirve cada modelo candidato uno a uno en :8081 (sin tocar el qwen3 de
produccion en :8080), corre la bateria rapida (perf+code+agent) contra el,
y guarda los resultados en results/candidates/<id>/. No reimplementa el
harness, solo orquesta el swap de modelo + llamada a run.py."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests
import yaml

from thermal_guard import ThermalGuard

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "config" / "models.yaml"
RESULTS_DIR = ROOT / "results"
CANDIDATES_DIR = RESULTS_DIR / "candidates"
LLAMA_SERVER = "/home/david/llama.cpp/build/bin/llama-server"
PORT = 8081

CANDIDATES = {
    "devstral": "/home/david/models/devstral/mistralai_Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
    "glm4-32b": "/home/david/models/glm4-32b/THUDM_GLM-4-32B-0414-Q4_K_M.gguf",
    "qwen25-coder-32b": "/home/david/models/qwen25-coder-32b/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
    "deepseek-coder-v2-lite": "/home/david/models/deepseek-coder-v2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
    "glimmer-30b": "/home/david/models/glimmer-30b/Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
    "devstral-q6": "/home/david/models/devstral-q6/Devstral-Small-2-24B-Instruct-2512-UD-Q6_K_XL.gguf",
    # MoE 35B/2.1B activos, pesos ya muy comprimidos (IQ2_XXS, 2.30 bpw) por
    # diseño del fabricante — de ahí que use KV a q8_0 (no q4_0) y mas
    # contexto que el resto: con solo 9.97GB de pesos sobra VRAM de sobra.
    "btl-4-compact": {
        "path": "/home/david/models/btl-4-compact/BTL-4-IQ2_XXS.gguf",
        "context": 131072,
        "extra_args": [
            "--reasoning-format", "deepseek",
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        ],
    },
    # MoE 35B/3B activos, MIT, Q4_K_M (21.7GB) -- mismo orden de tamaño que
    # btl-4-compact pero sin cuantizacion extrema: deja ~2.3GB libres en la
    # 3090 Ti, asi que contexto conservador (8192, KV por defecto) en vez del
    # 128k que solo btl-4-compact se puede permitir por su footprint de 9.97GB.
    "ornith-1.5-35b": "/home/david/models/ornith-1.5-35b/Ornith-1.5-35B-Q4_K_M.gguf",
    # Mismo modelo que ornith-1.5-35b pero en Q6_K (28.4GB, no cabe entera en
    # 24GB): requiere --n-cpu-moe. ncmoe=16 es el punto con margen de VRAM
    # seguro bajo esta config real (ctx 8192, -b/-ub 512), no el minimo
    # absoluto (12, sin margen) -- ver results/moe-offload-results.md.
    "ornith-1.5-35b-q6k": {
        "path": "/home/david/models/ornith-1.5-35b-q6k/Ornith-1.5-35B-A3B-Q6_K.gguf",
        "context": 8192,
        "extra_args": ["--n-cpu-moe", "16"],
    },
    # Mismo GGUF que ornith-1.5-35b pero con contexto 128k + KV a q4_0, para
    # ser comparable con Devstral (produccion, -c 131072 -ctk/-ctv q4_0) y
    # Qwen3.8-27b (128k) en terminal-bench: esa prueba es agentica y con
    # ctx=8192 casi todas las tareas fallan por context_length_exceeded
    # (visto 27/08 en un intento fallido), no por incapacidad real del
    # modelo. A 23.3GB deja solo ~800MB libres -- justo pero carga.
    "ornith-1.5-35b-128k": {
        "path": "/home/david/models/ornith-1.5-35b/Ornith-1.5-35B-Q4_K_M.gguf",
        "context": 131072,
        "extra_args": ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"],
    },
    # MoE 125B/~3B activos, UD-IQ3_XXS (82GB en disco, no cabe en VRAM ni de
    # lejos): --n-cpu-moe 36 offloadea la mayoria de expertos a RAM (64GB
    # disponibles), dejando ~23GB en la 3090 Ti -- mismos flags que el
    # benchmark publico de referencia (mismo modelo/quant/GPU) que motivo
    # actualizar llama.cpp el 28/08 (PR #27742, que anadio soporte para este
    # modelo). KV a q8_0 en vez de q4_0: solo posible desde ese PR con
    # --n-cpu-moe, antes rompia.
    "qwen3.8-flash-next": {
        "path": "/home/david/models/qwen3.8-flash-next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf",
        "context": 32768,
        "extra_args": ["--n-cpu-moe", "40", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
    },
    # Mismo modelo base que qwen3.8-flash-next pero quant de AtomicChat
    # (IQ4_XS, 84.9GB, mas bits/peso que el IQ3_XXS de Unsloth). Ultimo
    # intento tras 3 crashes de CUDA (illegal memory access) con el quant de
    # Unsloth -- config deliberadamente conservadora (contexto 8192, el que
    # recomienda el propio fabricante) priorizando estabilidad sobre todo lo
    # demas.
    "qwen3.8-flash-next-atomicchat": {
        "path": "/home/david/models/qwen3.8-flash-next-atomicchat/Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64/Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64-00001-of-00028.gguf",
        "context": 8192,
        "extra_args": ["--n-cpu-moe", "32", "--fit", "off"],
    },
}


def stop_existing_server():
    subprocess.run(["pkill", "-f", f"llama-server.*--port {PORT}"], check=False)
    time.sleep(3)


def stop_production():
    """VRAM no da para produccion (qwen3, :8080, ~15.5GB) + un candidato de
    32B denso (~19-20GB) a la vez. Se para temporalmente durante el benchmark
    y se restaura siempre al terminar (ver finally en main)."""
    print("[prod] parando llama-server.service (qwen3, :8080) para liberar VRAM...")
    subprocess.run(["systemctl", "--user", "stop", "llama-server.service"], check=False)
    time.sleep(3)


def start_production():
    print("[prod] restaurando llama-server.service (qwen3, :8080)...")
    subprocess.run(["systemctl", "--user", "start", "llama-server.service"], check=False)
    start = time.time()
    while time.time() - start < 120:
        try:
            r = requests.get("http://localhost:8080/v1/models", timeout=3)
            if r.ok:
                print("[prod] qwen3 de vuelta y respondiendo en :8080")
                return True
        except requests.RequestException:
            pass
        time.sleep(3)
    print("[prod][AVISO] qwen3 no respondio en :8080 tras 120s, revisar systemctl --user status llama-server.service")
    return False


def start_server(gguf_path, log_path, context=8192, extra_args=None):
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [
            LLAMA_SERVER,
            "-m", gguf_path,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "-ngl", "99",
            "-b", "512", "-ub", "512",
            "-fa", "on",
            "-c", str(context),
            "--jinja",
            "--log-disable",
            *(extra_args or []),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return proc


def wait_ready(timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"http://localhost:{PORT}/v1/models", timeout=3)
            if r.ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(3)
    return False


def write_candidate_config(model_id):
    # Reemplaza el roster entero (no solo añade): produccion (:8080) esta parada
    # durante el benchmark, y run.py no filtra por is_alive antes de fallar
    # (perf.py hace raise_for_status y run.py corta con check=True), asi que
    # cualquier otro modelo listado rompe la corrida entera.
    cfg = {"models": [{
        "id": f"candidate-{model_id}",
        "label": f"Candidato: {model_id} (temporal, :8081)",
        "base_url": f"http://localhost:{PORT}/v1",
        "api_key": "sk-not-required",
        "model_name": model_id,
        "kind": "local",
    }]}
    CONFIG_PATH.write_text(yaml.dump(cfg, allow_unicode=True, sort_keys=False))


def restore_config(backup):
    CONFIG_PATH.write_text(backup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="subset de ids a evaluar (por defecto todos)")
    ap.add_argument("--suites", default="perf,code,agent")
    ap.add_argument("--humaneval-n", type=int, default=0,
                     help="si > 0, corre tambien bench/humaneval_eval.py --n N en la misma sesion de servidor")
    ap.add_argument("--terminal-bench-task-ids", default=None,
                     help="si se da, corre tambien bench/terminal_bench_eval.py --task-ids <ids> en la misma sesion de servidor (requiere Docker + CLI tb)")
    args = ap.parse_args()

    ids = args.only or list(CANDIDATES.keys())
    backup = CONFIG_PATH.read_text()
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    for model_id in ids:
        spec = CANDIDATES[model_id]
        gguf, context, extra_args = (
            (spec["path"], spec.get("context", 8192), spec.get("extra_args"))
            if isinstance(spec, dict) else (spec, 8192, None)
        )
        if not Path(gguf).exists():
            print(f"[skip] {model_id}: {gguf} no existe todavia")
            continue

        print(f"\n=== {model_id} ===")
        stop_existing_server()
        proc = None
        try:
            stop_production()
            log_path = CANDIDATES_DIR / f"{model_id}.server.log"
            proc = start_server(gguf, log_path, context=context, extra_args=extra_args)
            print("esperando a que llama-server cargue el modelo...")
            if not wait_ready():
                print(f"[error] {model_id}: llama-server no respondio a tiempo, ver {log_path}")
                continue

            write_candidate_config(model_id)
            out_dir = CANDIDATES_DIR / model_id
            out_dir.mkdir(exist_ok=True)

            guard = ThermalGuard(port=PORT)
            guard.start()
            try:
                result = subprocess.run(
                    [sys.executable, "run.py", "--suites", args.suites, "--baseline", f"candidate-{model_id}"],
                    cwd=ROOT / "bench",
                    capture_output=True,
                    text=True,
                )
            finally:
                guard.stop()
            if guard.triggered:
                print(f"[AVISO] ThermalGuard cortó {model_id} por sobrecalentamiento (>{guard.max_temp_c}C)")
            (out_dir / "run.stdout.log").write_text(result.stdout)
            (out_dir / "run.stderr.log").write_text(result.stderr)
            print(result.stdout[-2000:])

            if args.humaneval_n:
                print(f"[humaneval] corriendo n={args.humaneval_n}...")
                he = subprocess.run(
                    [sys.executable, "humaneval_eval.py", "--n", str(args.humaneval_n)],
                    cwd=ROOT / "bench",
                    capture_output=True,
                    text=True,
                )
                (out_dir / "humaneval.stdout.log").write_text(he.stdout)
                (out_dir / "humaneval.stderr.log").write_text(he.stderr)
                print(he.stderr[-1000:])

            if args.terminal_bench_task_ids:
                print(f"[terminal-bench] corriendo task-ids={args.terminal_bench_task_ids}...")
                tbr = subprocess.run(
                    [sys.executable, "terminal_bench_eval.py", "--task-ids", args.terminal_bench_task_ids],
                    cwd=ROOT / "bench",
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}"},
                )
                (out_dir / "terminal_bench.stdout.log").write_text(tbr.stdout)
                (out_dir / "terminal_bench.stderr.log").write_text(tbr.stderr)
                print(tbr.stdout[-2000:])
                print(tbr.stderr[-1000:])

            for f in RESULTS_DIR.glob("*.json"):
                shutil.copy(f, out_dir / f.name)
            leaderboard = RESULTS_DIR / "leaderboard.md"
            if leaderboard.exists():
                shutil.copy(leaderboard, out_dir / "leaderboard.md")

        finally:
            restore_config(backup)
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            stop_existing_server()
            start_production()

    print("\n=== HECHO ===")
    print(f"Resultados por modelo en {CANDIDATES_DIR}/<id>/")


if __name__ == "__main__":
    main()
