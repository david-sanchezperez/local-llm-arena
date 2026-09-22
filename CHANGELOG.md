# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Columna "tool leaks" en `leaderboard.md` (`bench/leaderboard.py`):
  `agent_eval.py` ya detectaba cuándo un modelo volcaba el tool call como
  JSON crudo en el texto en vez de usar el campo `tool_calls` estructurado
  (`fallback_parser_used`), pero se quedaba sin salir en la tabla final.
  Es una métrica de *formato*, ortogonal a `tool errors` (fallo de lógica) --
  inspirado en el benchmark de 38 modelos de apellegr/Strix-Halo-Models
  (mismo chip, gfx1151), que separa ambas y encuentra modelos que razonan
  bien pero incumplen el formato de tool-calling.
- `config/models.yaml.example`: roster de candidatos para bosgame-m5 (Strix
  Halo, 128GB) -- Qwen3.5-122B-A10B (con entradas gemelas Vulkan/ROCm en
  puertos distintos para comparar backend de cara a cara con el harness tal
  cual), GPT-OSS-120B y Ornith-1.5-35B-A3B como opción conservadora. Incluye
  notas de flags de lanzamiento (`--reasoning-budget 0`, `--jinja`, fuente
  GGUF recomendada).

### Fixed

- `results/` no se creaba antes de escribir en ella en `perf.py`,
  `code_eval.py`, `agent_eval.py`, `humaneval_eval.py`, `gsm8k_eval.py` y
  `mmlu_eval.py`. En un clon nuevo del repo (`results/` está en
  `.gitignore` y no existe hasta la primera ejecución) el quick start del
  README (`python3 run.py`) fallaba con `FileNotFoundError` al intentar
  guardar el primer resultado. `swebench_agent.py` y
  `scripts/candidate_bench.py` ya creaban el directorio correctamente; se
  igualó el resto para que hagan lo mismo.
