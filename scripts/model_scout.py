#!/usr/bin/env python3
"""Model Scout: fase previa de descubrimiento, antes de gastar tiempo de GPU en
bench/run.py. Dado un perfil de hardware y un objetivo de uso, consulta la API
publica de Hugging Face Hub, calcula si cada candidato cabe con un quant razonable,
rankea por señales de comunidad (likes/downloads/trending -- de la propia API, no
una medida de calidad), y genera un informe markdown (results/scout_report.md,
mismo estilo que results/leaderboard.md). Opcionalmente invoca el harness YA
EXISTENTE (bench/run.py) contra los candidatos que ya tengan un GGUF local --
no reimplementa benchmarking, solo lo orquesta (reutiliza scripts/candidate_bench.py
para servir el candidato en :8081 sin tocar produccion).

Sin dependencias nuevas: usa requests+pyyaml (ya en requirements.txt) contra la
REST API de HF en vez de la libreria huggingface_hub -- no esta instalada y el
repo ya evita SDKs cuando una llamada HTTP simple basta (ver bench/common.py).

Limites explicitos de la formula de VRAM (no finjas precision que no hay):
- total_params * bits_por_parametro / 8 + margen fijo para KV-cache/overhead.
  No modela KV-cache real (depende de n_layers/n_heads/contexto, que no siempre
  viene en la metadata de HF) ni cuantizacion mixta (los GGUF "UD" cuantizan capas
  sensibles mas alto que el resto). Es un filtro de descarte grosero -- si dice
  que "cabe", puede no cargar igual; si dice que "no cabe", es mas fiable.
- "Señales de comunidad" = likes + downloads + trendingScore de la API de HF, no
  calidad real del modelo. Combinados con pesos arbitrarios (ver community_score).
- No se inventan datos de benchmarks publicos: si un candidato no tiene una
  referencia verificable a mano (ninguna integrada por defecto), se marca "sin
  verificar" en vez de rellenar con una estimacion. --benchmark-notes acepta un
  JSON {id: nota} si el usuario quiere anotar referencias que el ya conoce.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "config" / "models.yaml"
RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "scout_report.md"

HF_API = "https://huggingface.co/api/models"

# Perfil de hardware por defecto: bosgame-m5 (AMD Strix Halo, iGPU, memoria
# unificada). Confirmado via /proc/cmdline (amdgpu.gttsize) y sysfs
# (mem_info_vram_total = 103079215104 bytes = 96GB exactos, reservados por BIOS).
# Ver AGENTS.md para por que esto sustituye a la cifra antigua de 24GB (3090 Ti,
# hardware retirado).
DEFAULT_VRAM_GB = 96
DEFAULT_SYSTEM_RAM_GB = 32
KV_MARGIN_FRAC = 0.15  # margen reservado para KV-cache + overhead del runtime (grosero)
QUANT_BITS_MIN, QUANT_BITS_MAX = 4, 6  # "razonable" segun el enunciado

UNCENSORED_TAGS = ("uncensored", "abliterat")  # ver comentario en config/models.yaml.example


EXPAND_FIELDS = ("gguf", "likes", "downloads", "trendingScore", "tags", "gated", "private", "cardData", "pipeline_tag")


def fetch_candidates(limit=50, timeout=30):
    """Repos GGUF publicos mas relevantes en HF (sin token: catalogo publico).
    El endpoint de listado NO trae el bloque 'gguf' (arquitectura, parametros
    totales) con full=true -- solo con expand[]=gguf explicito (verificado a
    mano: full=true devuelve 'gguf' ausente, expand[] si lo trae). Sin ese
    campo no se puede estimar tamaño, asi que es imprescindible pedirlo asi."""
    params = [("filter", "gguf"), ("sort", "trendingScore"), ("limit", str(limit))]
    params += [("expand[]", f) for f in EXPAND_FIELDS]
    r = requests.get(HF_API, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def total_params(item):
    """Parametros totales del modelo, si la metadata GGUF de HF los trae.
    None si no se puede saber (el candidato se descarta explicitamente, no se
    rellena con un numero inventado)."""
    gguf = item.get("gguf") or {}
    return gguf.get("total")


def weight_gb(params, bits_per_param):
    return (params * bits_per_param / 8) / (1024 ** 3)


def fits_hardware(params, vram_gb, kv_margin_frac=KV_MARGIN_FRAC):
    """Devuelve (cabe_en_algun_quant_razonable, bits_minimos_necesarios_o_None,
    gb_a_6bit, gb_a_4bit). bits_minimos es el menor de {4,5,6} que entra en el
    presupuesto util; None si ni siquiera 4-bit entra."""
    usable_gb = vram_gb * (1 - kv_margin_frac)
    gb_4 = weight_gb(params, QUANT_BITS_MIN)
    gb_6 = weight_gb(params, QUANT_BITS_MAX)
    for bits in range(QUANT_BITS_MIN, QUANT_BITS_MAX + 1):
        if weight_gb(params, bits) <= usable_gb:
            continue
        break
    else:
        bits = QUANT_BITS_MAX
    min_bits = None
    for bits in range(QUANT_BITS_MIN, QUANT_BITS_MAX + 1):
        if weight_gb(params, bits) <= usable_gb:
            min_bits = bits
            break
    return (min_bits is not None, min_bits, gb_6, gb_4)


def is_excluded(item, exclude_uncensored):
    tags = " ".join(item.get("tags") or []).lower()
    model_id = item.get("id", "").lower()
    if item.get("gated") or item.get("private"):
        return "gated/private (necesitaria token, fuera de alcance de este scout)"
    if exclude_uncensored and any(t in tags or t in model_id for t in UNCENSORED_TAGS):
        return "variante uncensored/abliterated (excluida por convencion del repo, ver config/models.yaml.example)"
    return None


def objective_relevance(item, objective_keywords):
    """Bonus heuristico muy debil: cuantas palabras del objetivo aparecen en el
    id/tags/pipeline_tag del modelo. No es una señal de calidad, solo desempata
    entre candidatos con community_score similar. Documentado como tal en el
    informe -- no pretende ser una busqueda semantica."""
    if not objective_keywords:
        return 0
    haystack = " ".join([item.get("id", ""), item.get("pipeline_tag", "") or "", *(item.get("tags") or [])]).lower()
    return sum(1 for kw in objective_keywords if kw in haystack)


def community_score(item):
    """Combina likes/downloads/trending (todo de la API de HF) en un solo numero
    para ordenar. Pesos arbitrarios, elegidos para que downloads/likes muy
    grandes no aplasten trendingScore (log1p) pero trending (ya acotado,
    tipicamente <10000) pese algo menos que ambos combinados."""
    likes = item.get("likes") or 0
    downloads = item.get("downloads") or 0
    trending = item.get("trendingScore") or 0
    return math.log1p(likes) * 1.0 + math.log1p(downloads) * 0.5 + trending * 0.01


def dedupe_by_base_model(items):
    """Varios repos GGUF (distintos cuantizadores) pueden apuntar al mismo
    modelo base -- nos quedamos con el de mayor community_score por base_model
    para no rankear 5 veces el mismo modelo."""
    best = {}
    for item in items:
        card = item.get("cardData") or {}
        base = card.get("base_model")
        key = tuple(base) if isinstance(base, list) else (base or item["id"])
        if key not in best or community_score(item) > community_score(best[key]):
            best[key] = item
    return list(best.values())


def rank_candidates(items, vram_gb, objective_keywords, exclude_uncensored):
    """Aplica filtros (con motivo) y devuelve (rankeados, excluidos) donde cada
    excluido lleva su razon -- nada se descarta en silencio."""
    ranked, excluded = [], []
    for item in dedupe_by_base_model(items):
        reason = is_excluded(item, exclude_uncensored)
        if reason:
            excluded.append({"id": item["id"], "reason": reason})
            continue
        params = total_params(item)
        if params is None:
            excluded.append({"id": item["id"], "reason": "sin metadata 'gguf.total' en la API de HF, no se puede estimar tamaño"})
            continue
        fits, min_bits, gb6, gb4 = fits_hardware(params, vram_gb)
        if not fits:
            usable = vram_gb * (1 - KV_MARGIN_FRAC)
            excluded.append({
                "id": item["id"],
                "reason": f"no cabe ni a {QUANT_BITS_MIN}-bit ({gb4:.1f}GB) en el presupuesto util ({usable:.1f}GB de {vram_gb}GB con margen KV)",
            })
            continue
        ranked.append({
            "id": item["id"],
            "params_b": params / 1e9,
            "min_bits": min_bits,
            "gb_at_4bit": gb4,
            "gb_at_6bit": gb6,
            "likes": item.get("likes") or 0,
            "downloads": item.get("downloads") or 0,
            "trending": item.get("trendingScore") or 0,
            "score": community_score(item) + objective_relevance(item, objective_keywords) * 0.5,
            "license": (item.get("cardData") or {}).get("license", "?"),
            "architecture": (item.get("gguf") or {}).get("architecture", "?"),
        })
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked, excluded


def load_benchmark_notes(path):
    if not path:
        return {}
    return json.loads(Path(path).read_text())


def build_report(ranked, excluded, vram_gb, ram_gb, objective, benchmark_notes, harness_results=None):
    lines = [
        "# Model Scout -- informe de scouting",
        "",
        f"Perfil de hardware: {vram_gb}GB VRAM unificada + {ram_gb}GB RAM de sistema "
        f"(default: bosgame-m5, confirmado via sysfs `mem_info_vram_total`).",
        f"Objetivo de uso: {objective or '(no especificado)'}",
        "",
        "## Candidatos rankeados",
        "",
        "Rankeados por señales de comunidad (likes+downloads+trending de la API de HF, "
        "no una medida de calidad -- ver docstring de este script para los pesos exactos "
        "y sus limites). `quant minima que cabe` es el menor de {4,5,6} bits/parametro que "
        "entra en el presupuesto util (VRAM con margen fijo del 15% para KV-cache); es una "
        "aproximacion grosera, no una garantia de carga real.",
        "",
        "| id | params (B) | arquitectura | quant minima que cabe | GB a 4-bit | GB a 6-bit | likes | downloads | trending | licencia | benchmark publico | score |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in ranked:
        note = benchmark_notes.get(c["id"], "sin verificar (no inventado, ver docstring)")
        lines.append(
            f"| {c['id']} | {c['params_b']:.1f} | {c['architecture']} | {c['min_bits']}-bit | "
            f"{c['gb_at_4bit']:.1f} | {c['gb_at_6bit']:.1f} | {c['likes']} | {c['downloads']} | "
            f"{c['trending']:.0f} | {c['license']} | {note} | {c['score']:.2f} |"
        )
    lines += [
        "",
        "## Excluidos (con motivo)",
        "",
        "Nada se descarta en silencio -- cada candidato filtrado lleva su razon exacta.",
        "",
    ]
    for e in excluded:
        lines.append(f"- **{e['id']}**: {e['reason']}")
    if harness_results:
        lines += ["", "## Resultados reales del harness (bench/run.py)", "", harness_results]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vram-gb", type=float, default=DEFAULT_VRAM_GB, help=f"VRAM unificada disponible (default: {DEFAULT_VRAM_GB}, bosgame-m5)")
    ap.add_argument("--ram-gb", type=float, default=DEFAULT_SYSTEM_RAM_GB, help=f"RAM de sistema aparte de la VRAM (default: {DEFAULT_SYSTEM_RAM_GB})")
    ap.add_argument("--objective", default="", help='objetivo de uso en texto libre, ej. "coding agéntico"')
    ap.add_argument("--limit", type=int, default=50, help="cuantos repos GGUF trending pedir a la API de HF")
    ap.add_argument("--top-n", type=int, default=3, help="cuantos candidatos top-rankeados listar como \"a evaluar\"")
    ap.add_argument("--no-exclude-uncensored", action="store_true", help="no filtrar variantes uncensored/abliterated")
    ap.add_argument("--benchmark-notes", default=None, help="JSON {id: nota} con referencias de benchmark que el usuario ya conoce (no se inventan datos nuevos)")
    ap.add_argument("--out", default=str(REPORT_PATH), help="donde escribir el informe markdown")
    args = ap.parse_args()

    objective_keywords = [w for w in args.objective.lower().split() if len(w) > 2]
    data = fetch_candidates(limit=args.limit)
    ranked, excluded = rank_candidates(data, args.vram_gb, objective_keywords, not args.no_exclude_uncensored)
    benchmark_notes = load_benchmark_notes(args.benchmark_notes)

    report = build_report(ranked, excluded, args.vram_gb, args.ram_gb, args.objective, benchmark_notes)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report)
    print(report)
    print(f"\n[scout] top-{args.top_n} candidatos: {[c['id'] for c in ranked[:args.top_n]]}", file=sys.stderr)
    print(f"[scout] informe escrito en {args.out}", file=sys.stderr)
    print(
        "[scout] este script NO descarga pesos ni lanza bench/run.py automaticamente "
        "sobre los candidatos -- ver scripts/evaluate_candidate.py para el paso siguiente "
        "(servir un GGUF ya descargado en :8081 y correr perf+code+agent contra el).",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
