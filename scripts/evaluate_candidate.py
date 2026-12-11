#!/usr/bin/env python3
"""Paso 2 del Model Scout: evalua uno o varios modelos (ya vivos en un endpoint,
o un GGUF local a servir temporalmente en :8081) con el harness YA EXISTENTE
(bench/run.py), SIN reimplementar la logica de benchmarking.

Por que uno a uno y no todos a la vez: en bosgame-m5 (96GB de VRAM unificada) un
par de modelos grandes (ej. Qwen3.5-122B-A10B, ~70GB de pesos, + un candidato de
35B en Q4_K_M, ~35GB) no caben cargados a la vez -- VRAM ya al 94%/96GB solo con
produccion + el router (ver nota de bosgame-m5 en AGENTS.md). Este script evalua
cada modelo por separado (parando servicios de produccion solo si hace falta
VRAM para servir un GGUF local), guarda el resultado de cada bateria, y al final
MERGEA los JSON de resultados antes de generar el leaderboard -- asi la tabla
final sale con todos los modelos lado a lado aunque nunca estuvieron vivos a la
vez. Reutiliza scripts/candidate_bench.py para servir un GGUF (no reinventa el
arranque de llama-server) y bench/run.py + bench/leaderboard.py para benchmarking
y tabla final.

Uso:
  python3 evaluate_candidate.py \\
    --model "id=qwen3.5-122b-a10b,base_url=http://localhost:8083/v1,api_key=none,model_name=qwen3.5-122b-a10b" \\
    --model "id=qwen4-35b-a3b,gguf=/home/david/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf,context=32768" \\
    --suites perf,code,agent --baseline qwen3.5-122b-a10b \\
    --stop-services llama-server.service,llama-router.service
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from candidate_bench import start_server, wait_ready, stop_existing_server, PORT  # noqa: E402
from thermal_guard import ThermalGuard  # noqa: E402

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "config" / "models.yaml"
RESULTS_DIR = ROOT / "results"
CANDIDATES_DIR = RESULTS_DIR / "candidates"
METRIC_FILES = ("perf.json", "code_eval.json", "agent_eval.json", "humaneval_eval.json", "gsm8k_eval.json", "mmlu_eval.json")


def parse_model_spec(spec):
    d = dict(kv.split("=", 1) for kv in spec.split(","))
    if "gguf" not in d and "base_url" not in d:
        sys.exit(f"--model '{spec}': necesita 'gguf=' (servir local) o 'base_url=' (endpoint ya vivo)")
    return d


def stop_services(names):
    for name in names:
        print(f"[services] deteniendo {name} para liberar VRAM...", file=sys.stderr)
        subprocess.run(["systemctl", "--user", "stop", name], check=False)
    if names:
        time.sleep(3)


def start_services(names, timeout=120):
    for name in names:
        print(f"[services] restaurando {name}...", file=sys.stderr)
        subprocess.run(["systemctl", "--user", "start", name], check=False)
    for name in names:
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", name], check=False)


def write_single_model_config(model):
    cfg = {"models": [{
        "id": model["id"],
        "label": model.get("label", model["id"]),
        "base_url": model["base_url"],
        "api_key": model.get("api_key", "none"),
        "model_name": model.get("model_name", model["id"]),
        "kind": model.get("kind", "local"),
    }], "pending": []}
    CONFIG_PATH.write_text(yaml.dump(cfg, allow_unicode=True, sort_keys=False))


def run_suites(suites):
    result = subprocess.run(
        [sys.executable, "run.py", "--suites", suites],
        cwd=ROOT / "bench", capture_output=True, text=True,
    )
    print(result.stdout[-1500:])
    if result.returncode != 0:
        print(f"[AVISO] run.py salio con codigo {result.returncode}, ver stderr abajo", file=sys.stderr)
        print(result.stderr[-1500:], file=sys.stderr)
    return result


def snapshot_metrics(dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)
    snap = {}
    for fname in METRIC_FILES:
        p = RESULTS_DIR / fname
        if p.exists():
            shutil.copy(p, dest_dir / fname)
            snap[fname] = json.loads(p.read_text())
    return snap


def merge_snapshots(snapshots):
    """snapshots: lista de dicts {fname: contenido}. perf.json es una LISTA de
    dicts con 'model'; el resto son dicts {model_id: {...}}. Devuelve un dict
    {fname: contenido_mergeado} listo para escribir en results/."""
    merged = {}
    for fname in METRIC_FILES:
        pieces = [s[fname] for s in snapshots if fname in s]
        if not pieces:
            continue
        if fname == "perf.json":
            combined = []
            seen = set()
            for piece in pieces:
                for row in piece:
                    if row["model"] not in seen:
                        combined.append(row)
                        seen.add(row["model"])
            merged[fname] = combined
        else:
            combined = {}
            for piece in pieces:
                combined.update(piece)
            merged[fname] = combined
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, dest="models",
                     help="id=...,base_url=...,api_key=...,model_name=... (endpoint ya vivo) o id=...,gguf=...,context=... (servir local en :8081). Repetible.")
    ap.add_argument("--suites", default="perf,code,agent")
    ap.add_argument("--baseline", required=True, help="id del modelo baseline para el leaderboard final")
    ap.add_argument("--stop-services", default="", help="unidades systemd --user a parar mientras se sirve un GGUF local (coma-separado), ej. llama-server.service,llama-router.service")
    args = ap.parse_args()

    models = [parse_model_spec(s) for s in args.models]
    for m in models:
        m.setdefault("id", m.get("model_name", "model"))
    needs_local_serve = [m for m in models if "gguf" in m]
    stop_list = [s.strip() for s in args.stop_services.split(",") if s.strip()]

    if not CONFIG_PATH.exists():
        sys.exit(f"{CONFIG_PATH} no existe -- copia config/models.yaml.example primero")
    backup = CONFIG_PATH.read_text()
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    snapshots = []
    services_stopped = False
    try:
        for m in models:
            proc = None
            try:
                if "gguf" in m:
                    if not services_stopped and stop_list:
                        stop_services(stop_list)
                        services_stopped = True
                    if not Path(m["gguf"]).exists():
                        print(f"[skip] {m['id']}: {m['gguf']} no existe", file=sys.stderr)
                        continue
                    stop_existing_server()
                    log_path = CANDIDATES_DIR / f"{m['id']}.server.log"
                    extra_args = m.get("extra_args", "").split() if m.get("extra_args") else None
                    proc = start_server(m["gguf"], log_path, context=int(m.get("context", 8192)), extra_args=extra_args)
                    print(f"[{m['id']}] esperando a que llama-server cargue el modelo...", file=sys.stderr)
                    if not wait_ready():
                        print(f"[error] {m['id']}: llama-server no respondio a tiempo, ver {log_path}", file=sys.stderr)
                        continue
                    model_cfg = {**m, "base_url": f"http://localhost:{PORT}/v1", "api_key": "sk-not-required", "model_name": m["id"]}
                else:
                    model_cfg = m

                print(f"\n=== evaluando {m['id']} ===", file=sys.stderr)
                write_single_model_config(model_cfg)
                guard = ThermalGuard(port=PORT)
                guard.start()
                try:
                    run_suites(args.suites)
                finally:
                    guard.stop()
                if guard.triggered:
                    print(f"[AVISO] ThermalGuard cortó {m['id']} por sobrecalentamiento (>{guard.max_temp_c}C)", file=sys.stderr)
                snapshots.append(snapshot_metrics(CANDIDATES_DIR / m["id"]))
            finally:
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
    finally:
        CONFIG_PATH.write_text(backup)
        if services_stopped:
            start_services(stop_list)

    merged = merge_snapshots(snapshots)
    for fname, content in merged.items():
        (RESULTS_DIR / fname).write_text(json.dumps(content, indent=2))
    leaderboard_cmd = [sys.executable, str(ROOT / "bench" / "leaderboard.py"), "--baseline", args.baseline]
    subprocess.run(leaderboard_cmd, check=True, cwd=ROOT / "bench")
    print(f"\n=== HECHO: resultados por modelo en {CANDIDATES_DIR}/<id>/, tabla combinada en results/leaderboard.md ===")


if __name__ == "__main__":
    main()
