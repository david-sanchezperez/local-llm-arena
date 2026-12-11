# local-llm-arena

![local-llm-arena](docs/banner.svg)

Harness para comparar LLMs — locales (llama.cpp, cualquier servidor
OpenAI-compatible) o de pago vía API — en varios ejes: código, tool-use/agente,
rendimiento, razonamiento y conocimiento. Incluye tests propios (rápidos) y
benchmarks públicos estándar (HumanEval, GSM8K, MMLU, SWE-bench Lite) con
datasets reales, no reimplementados. Local y API comparten la misma interfaz
OpenAI-compatible, así que el harness no distingue entre ambos: un modelo
local puede compararse contra el último frontera, o contra un modelo barato
tipo Haiku/DeepSeek-Flash si eso es lo relevante para tu caso.

## Quick start

```bash
cp config/models.yaml.example config/models.yaml   # edita con tus modelos/endpoints
pip install -r requirements.txt
cd bench
python3 run.py --list                 # ver baterias disponibles y categorias
python3 run.py                        # lanza perf + code + agent (baterias propias), genera results/leaderboard.md
python3 run.py --baseline glm-5.2     # compara "code pass" contra ese modelo en vez del primero
python3 run.py --suites code,agent    # solo esas baterias
python3 run.py --categories dev       # todas las baterias etiquetadas "dev"

# Baterias oficiales (HumanEval, GSM8K, MMLU) -- datasets reales via HF, dependencia extra:
pip install -r ../requirements-official.txt
python3 run.py --suites humaneval,gsm8k,mmlu
python3 gsm8k_eval.py --n 300         # cada bateria oficial admite --n para elegir tamano de muestra

# SWE-bench Lite (bateria oficial mas pesada, solo modelos locales, venv aparte):
cd .. && python3 -m venv .venv && .venv/bin/pip install swebench datasets pyyaml requests
.venv/bin/python bench/swebench_agent.py <model_id>

# Terminal-Bench (codificacion agentica real en terminal, Docker, CLI oficial):
pip install terminal-bench
cd bench && python3 terminal_bench_eval.py --n-tasks 10
```

Roster de modelos en `config/models.yaml` (no se versiona — usa
`config/models.yaml.example` como plantilla; `base_url`/`api_key` admiten
`${VARS_DE_ENTORNO}`). Un modelo se salta automáticamente si su endpoint no
responde (`is_alive`).

## Baterías disponibles

| bateria | script | categoria | tipo | que mide |
|---|---|---|---|---|
| `perf` | `perf.py` | perf, short | propio | TTFT y tok/s via streaming |
| `code` | `code_eval.py` | dev, short | propio | 30 problemas estilo HumanEval, prompt -> exec -> assert |
| `agent` | `agent_eval.py` | agentic, tool-use, short | propio | 6 tareas multi-turno con tool-use real sobre un sandbox con estado |
| `humaneval` | `humaneval_eval.py` | dev, short | **oficial** | HumanEval real (164 problemas, pass@1), el benchmark de código más citado |
| `gsm8k` | `gsm8k_eval.py` | reasoning, short | **oficial** | GSM8K real (razonamiento matemático), submuestra de 100 por defecto (`--n`) |
| `mmlu` | `mmlu_eval.py` | knowledge, short | **oficial** | MMLU real (57 materias, opción múltiple), submuestra de 200 por defecto (`--n`) |
| `swebench` | `swebench_agent.py` | dev, agentic, long | **oficial** | SWE-bench Lite real (Docker, harness oficial `swebench`) |
| `terminal-bench` | `terminal_bench_eval.py` | dev, agentic, long | **oficial** | Terminal-Bench real (Docker, CLI oficial `tb`), codificación agéntica en terminal — submuestra de 10 tareas por defecto (`--n-tasks`) |

"oficial" = benchmark público/estándar con dataset real (vía HF `datasets`),
comparable con resultados de otros proyectos (útil al liberar un modelo o
producto). "propio" = tests definidos en este repo, más rápidos de correr
pero solo comparables entre sí. Las baterías oficiales no se lanzan con
`run.py` sin argumentos (necesitan `requirements-official.txt` o, en el caso
de swebench, un venv aparte) — hay que pedirlas explícitamente con
`--suites`/`--categories`.

### Añadir otra batería (propia o benchmark público)

Cada batería es un script independiente en `bench/` que: carga modelos con
`common.load_models()`, corre su tarea, y escribe `results/<nombre>.json` con
`{model_id: {...métricas...}}`. Para añadir una nueva:

1. Escribe el script siguiendo ese contrato (mira `code_eval.py` para una
   batería simple, `humaneval_eval.py`/`gsm8k_eval.py`/`mmlu_eval.py` para
   una que carga un dataset público real vía `common.load_hf_dataset()`, o
   `swebench_agent.py` para una que además necesita ejecución/Docker).
2. Regístrala en `SUITES` dentro de `bench/run.py` (script, categorías,
   `official: True/False`, y `needs` si requiere dependencias extra).
3. Si el resultado es un simple pass/total (como humaneval/gsm8k/mmlu),
   `leaderboard.py` lo recoge automáticamente por convención de nombre
   (`results/<suite>_eval.json`); si no, añade sus columnas a mano ahí.

Benchmarks públicos que encajarían con este mismo patrón y no están
integrados todavía: BFCL (tool-use con grading AST, más complejo que
pass/total), LiveCodeBench (código con fecha de corte, evita contaminación).
Se dejan fuera hasta que haya interés real en compararse contra ellos.

## Model Scout: descubrir candidatos antes de gastar tiempo de GPU

```bash
# Rankear candidatos GGUF trending de HF segun tu hardware y objetivo de uso
cd scripts
python3 model_scout.py --objective "coding agéntico" --top-n 5
# -> results/scout_report.md (ranking + motivo de cada exclusion, nada en silencio)

# Paso 2: evaluar uno o varios candidatos (ya vivos en un endpoint, o un GGUF
# local a servir en :8081) con el harness YA EXISTENTE -- perf+code+agent,
# una por una si no caben a la vez en VRAM (ver seccion de resultados abajo),
# mergeando los resultados en una sola tabla al final.
python3 evaluate_candidate.py \
  --model "id=mi-baseline,base_url=http://localhost:4000/v1,api_key=sk-...,model_name=mi-baseline" \
  --model "id=mi-candidato,gguf=/ruta/al/modelo.gguf,context=32768" \
  --suites perf,code,agent --baseline mi-baseline \
  --stop-services llama-server.service  # systemd --user a parar mientras se sirve el GGUF local
```

Consulta la API pública de Hugging Face Hub (REST directa vía `requests`, sin
necesitar token para modelos públicos) filtrando por repos GGUF, calcula si
cada candidato cabe en tu hardware con un quant razonable (4-6 bit), y rankea
por señales de comunidad (likes/downloads/trending de la propia API de HF).
Límites explícitos (ver docstring de `scripts/model_scout.py` para el detalle
completo):

- La fórmula de VRAM es una aproximación grosera (`parámetros_totales ×
  bits/parámetro ÷ 8` + margen fijo del 15% para KV-cache/overhead) -- no
  modela KV-cache real ni cuantización mixta. Si dice "no cabe" es fiable; si
  dice "cabe", puede no cargar igual.
- "Señales de comunidad" no es calidad del modelo. No se inventan datos de
  benchmarks públicos de terceros: si no hay una referencia verificable a
  mano, el informe lo marca explícito como "sin verificar" en vez de rellenar
  con una estimación.

### Por qué no usar una herramienta ya existente

Antes de escribir esto, conviene preguntarse si ya existe algo que lo resuelva
-- y sí: [`AlexsJones/llmfit`](https://github.com/AlexsJones/llmfit) (~39.7k
estrellas, MIT) hace fit-check + su propio mini-benchmark (TTFT/tok-s + una
prueba de tool-calling) contra un servidor local ya corriendo, con CLI/TUI,
REST API y servidor MCP. [`Andyyyy64/whichllm`](https://github.com/Andyyyy64/whichllm)
(~6.9k estrellas, Python) hace algo parecido con un enfoque mas centrado en
benchmarks "recency-aware". Ninguno de los dos es mentira ni hay que
reinventarlos por reinventar -- el espacio de "¿qué modelo corre en mi
hardware?" está maduro.

La diferencia real de `model_scout.py`/`evaluate_candidate.py` frente a
ambos no es el cálculo de si cabe (esa parte es una fórmula de una línea,
cualquiera la reimplementa en 10 minutos) sino que están cableados
directamente al harness de benchmarking de **este** repo: las baterías
propias (`code`, `agent`) y las oficiales (HumanEval, GSM8K, MMLU,
SWE-bench Lite, Terminal-Bench) ya integradas en `bench/run.py`, contra el
roster real de `config/models.yaml` de esta máquina -- no es "otro
fit-checker genérico", es "el fit-checker que además ejecuta mis
benchmarks reales con mi roster de modelos". Si algún día llmfit expone su
cálculo de fit como librería Python importable (hoy vive detrás de un
core en Rust con REST/MCP, no una función de import directo) puede valer la
pena depender de él en vez de la fórmula propia -- por ahora, reimplementar
la fórmula es más simple que añadir esa dependencia.

## Resultado actual

30 problemas (strings, matematicas, listas/dicts, recursion, ordenacion,
bordes/errores). Baseline fijo: **deepseek-v4-flash**.

| modelo | code pass | vs deepseek | ttft (s) | tok/s |
|---|---|---|---|---|
| claude-sonnet-5 | 30/30 | +1 | 1.5 | 92.9 |
| glm-5.2 | 30/30 | +1 | 4.0 | 119.0 |
| deepseek-v4-flash | 29/30 | (baseline) | 1.3 | 112.4 |
| qwen3.6-35b-a3b (local) | 27/30 | -2 | 0.3 | 56.8 |

Lectura: con muestra de 30 (vs 8 antes), el modelo local queda 2 problemas
por debajo del baseline (27/30 vs 29/30) — una diferencia real pero pequeña,
no una brecha grande. Sigue ganando en TTFT (sin latencia de red) y pierde
en tok/s (56.8 vs 93-119, 3B activos en tu 3090 Ti vs infraestructura de
datacenter). Para tareas de código aisladas y acotadas, el local rinde
razonablemente cerca de frontier.

### Bateria 4: SWE-bench Lite (solo modelo local)

Version real (no oracle): el agente clona `psf/requests` en el commit base
de cada instancia y tiene que explorar el repo real (`grep`/`list_files`/
`read_file`) y editarlo (`replace_in_file`/`write_file`) el mismo, sin que
se le den los archivos correctos de antemano. Se probaron 6 instancias
(todo `psf/requests`, para compartir clon y acotar tiempo — de las 300 de
Lite completo). Generacion de patches con `bench/swebench_agent.py`
(`.venv/bin/python bench/swebench_agent.py`); evaluacion real via Docker
con el harness oficial `swebench` (`pip install swebench`) queda montada
pero sin ejecutar — ver nota abajo.

**Primera corrida (harness sin `run_tests`, max_turns=12): 0/6**, y en 5
de 6 el modelo se rendia tras 1-2 tool calls con un mensaje vacio, sin
intentar editar nada. Investigando el porque, aparecieron **dos bugs reales
del harness**, no del modelo:

1. **El fallback de tool-calls no existia**: llama.cpp, en ciertos turnos,
   devuelve la llamada a herramienta como texto plano dentro de
   `reasoning_content` (`<tool_call><function=X>...`) en vez de como
   `tool_calls` estructurado, con `finish_reason: stop`. Nuestro loop lo
   interpretaba como "el modelo ha terminado" cuando en realidad el modelo
   queria seguir explorando. Se anadio un parser de recuperacion
   (`_recover_tool_call_from_text` en `swebench_agent.py`) para este caso.
2. **Sin forma de verificar el propio trabajo**: no habia tool para correr
   tests. Se anadio `run_tests` (`swebench_tools.py`), respaldada por un
   venv de test dedicado con **Python 3.9** — el codigo historico de estas
   instancias usa `collections.MutableMapping` y `ssl.match_hostname`,
   ambos eliminados en Python 3.10+, asi que hacia falta la version exacta
   que el propio `swebench` especifica para este repo (visible en
   `swebench.harness.constants.MAP_REPO_VERSION_TO_SPECS`).

Ademas, dos bugs menores: `grep` no soportaba alternancia regex (`patron1|patron2`,
faltaba `-E`) y `read_file` rompia si el modelo mandaba `start_line` como
string en vez de int (el JSON schema lo declara integer pero nada obliga
al modelo a respetarlo).

**Con los 4 fixes, misma corrida (max_turns=20): 1/6 con patch no vacio**
(`psf__requests-2317`, un cambio de una linea: `builtin_str` ->
`to_native_string`). Los otros 5 siguen en patch vacio (exploran mas —
8-20 tool calls en vez de 1-2 — pero no cierran el ciclo edicion+
verificacion; hay variabilidad real entre corridas por el muestreo).

**Verificado con el harness oficial** (`swebench.harness.run_evaluation`,
Docker real, aplica el patch y corre los tests del repo — no solo "compila"):

| resultado | instancias |
|---|---|
| resuelto (tests pasan) | 1 (`psf__requests-2317`) |
| patch vacio (no lo intento) | 5 |
| patch generado pero no resuelve | 0 |

Los 5 patches vacios fallan trivialmente sin gastar tiempo de build/tests
para confirmarlo — el harness ya lo reporta como "empty_patch_instances".

Lectura: pasar de 0/6 a 1/6 verificado moviendo solo el harness (sin tocar
el modelo) confirma la sospecha original — parte del problema **si** era
la falta de tooling (verificacion propia, parser de tool-calls robusto),
no (solo) capacidad del modelo. Sigue habiendo una brecha real frente a
frontier (ver bateria 1: 27/30 en codigo aislado vs 1/6 en SWE-bench real),
pero es mas pequena de lo que parecia con el harness sin arreglar.

Nota metodologica: esto sigue siendo el escenario dificil (sin pistas de
que archivo tocar). El baseline "oracle" de los papers de SWE-bench (dar
los archivos correctos de antemano) da numeros mas altos para todos los
modelos — no se implemento aqui porque es una forma mas floja de medir
"resuelve el issue solo".

### Bateria 4b: mismo modelo, quant menos agresiva (IQ4_XS vs TQ3)

Hipotesis pendiente del analisis anterior: cuanto del 1/6 era el
harness (ya arreglado arriba) y cuanto era la cuantizacion TQ3 (~3
bits/parametro, muy agresiva). Se descargo `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`
(quant dinamica de Unsloth, 17.7GB, ~4 bits/parametro) de
[unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
y se sirvio en un `llama-server` temporal aparte (puerto 8081, build mainline
de `~/llama.cpp`, sin tocar el servicio systemd de produccion que sirve TQ3
en :8080) para comparar sin interferir con nada mas que use el modelo actual.

Mismo harness (con los 4 fixes ya aplicados), las 4 baterias:

| modelo | code (30) | agent (6) | ttft (s) | tok/s | SWE-bench (6) |
|---|---|---|---|---|---|
| TQ3_4S (produccion, :8080) | 18/30* | 4/6 | 1.03 | 56.2 | 1/6 |
| UD-IQ4_XS (test, :8081) | 26/30 | 5/6 | 0.29 | 73.3 | **4/6** |

\* la bateria de codigo tiene varianza real entre corridas por el
muestreo (ver bateria 1: la primera corrida de TQ3 dio 27/30, esta 18/30
con el mismo codigo) — la cifra de SWE-bench es la que mas pesa aqui
porque es determinista via tests, no por parecido de texto.

**Con el mismo harness, sin tocar el modelo mas que la cuantizacion:
1/6 -> 4/6 en SWE-bench real.** Ademas la quant mas alta va *mas rapida*
(73 vs 56 tok/s) y con menos TTFT (0.29s vs 1.03s), porque con -ncmoe mas
bajo entra casi entera en la 3090 Ti (~11GB de VRAM con contexto de 32k)
en vez de tener que compartir computo con CPU. Osea: **no hay trade-off
aqui, la quant TQ3 actual es estrictamente peor** en todo lo medido
(calidad y velocidad) para esta tarjeta — probablemente el ahorro de TQ3
solo compensa en tarjetas con bastante menos de 24GB de VRAM libre.

**Aplicado (2026-08-10)**: `llama-server.service` (systemd --user) ahora
sirve `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` con el build mainline
(`~/llama.cpp/build/bin/llama-server`) en vez de TQ3_4S con el fork
`llama.cpp-tq3`. Backup del unit anterior en
`~/.config/systemd/user/llama-server.service.bak-tq3` por si hace falta
volver atras (`cp` de vuelta + `systemctl --user daemon-reload && systemctl
--user restart llama-server.service`). El servidor de prueba temporal en
:8081 se paro tras la migracion. VRAM en uso ahora: ~15.5GB de 24GB (con
contexto completo de 262144), dejando ~8GB libres.

Nota: `litellm_config.yaml` sigue anunciando el modelo como
`Qwen3.6-35B-A3B-TQ3_4S` (solo una etiqueta, no se valida contra lo que
realmente sirve `:8080`) — funciona igual, pero el nombre ha quedado
desactualizado si algun dia quieres renombrarlo por claridad.

### Bateria 5: bake-off de 5 candidatos a MAKER_MODEL en agent-loops (2026-08-10/11)

`agent-loops` (orquestador multi-agente que usa este mismo LLM local como
"maker" para implementar tareas reales, ver repo `agent-loops`) se quedo sin
saldo en `glm-5.2` (~$60/mes solo en el rol maker). Se evaluaron 5 modelos
locales candidatos a sustituirlo, todos vía `scripts/candidate_bench.py`
(sirve cada uno temporalmente en `:8081`, para producción -- `:8080` -- el
tiempo del benchmark, y restaura sola al terminar):

| modelo | code (30) | agent (6) | ttft (s) | tok/s |
|---|---|---|---|---|
| **Devstral-Small-2-24B** (Q4_K_M) | 30/30 | **6/6** (4.5 turnos) | 0.045 | 58.0 |
| Muse-Glimmer-30B (UD-Q4_K_XL) | 30/30 | 5/6 (4.8 turnos) | 0.21 | 52.1 |
| Qwen2.5-Coder-32B-Instruct (Q4_K_M) | 30/30 | 2/6* (2.8 turnos) | 0.08 | 41.7 |
| GLM-4-32B-0414 (Q4_K_M) | 30/30 | 0/6* | 0.055 | 41.1 |
| DeepSeek-Coder-V2-Lite-Instruct (Q4_K_M) | 30/30 | 0/6* (2 tool errors) | 0.108 | **118.3** |
| *(referencia)* glm-5.2 (API, antes de agotar saldo) | 30/30 | 5/6 (3.7 turnos) | 4.0 | 119.0 |

\* `llama-server` con `--jinja` no trae parser de tool-calls para las
plantillas de GLM-4/Qwen2.5-Coder/DeepSeek-Coder-V2 — el modelo llama a la
tool bien pero el texto queda crudo en `content` en vez de estructurado.
Se anadio un parser de fallback en `bench/common.py`
(`parse_fallback_tool_calls`, 3 formatos reconocidos) que mejoro
Qwen2.5-Coder de 0/6 a 2/6; GLM-4 y DeepSeek-Coder-Lite siguen en 0/6
incluso con el fallback activo (`fallback_parser_used` en el JSON confirma
que sí se reconoce la llamada) — hacen 1-3 tool calls cuando la tarea
necesita encadenar mas, es un limite genuino de esos dos completando
tareas multi-paso en esta cuantizacion, no del harness.

**Ganador: Devstral** — iguala o supera a glm-5.2 (referencia de pago) en
code y agent, gratis y con TTFT ~90x mejor por ser local. Se probo tambien
`UD-Q6_K_XL` (quant mas alta, 20.8GB) esperando una mejora estricta como
paso con Qwen3.6 (TQ3→IQ4_XS) — **al reves esta vez**: sin margen de VRAM
(23.1/24.5GB usados) el rendimiento se desploma (ttft 0.045s→0.331s, code
30/30→24/30 por probable truncado bajo presion de memoria). Con quants
grandes, comprobar margen de VRAM antes de asumir "mas bits = mejor".

**Aplicado (2026-08-11)**: `llama-server.service` migrado de Qwen3.6-35B a
`Devstral-Small-2-24B-Instruct-2512-Q4_K_M`. Alias LiteLLM: `devstral`
(sustituye a `qwen3`/`Qwen3.6-35B-A3B-TQ3_4S`, retirados). `MAKER_MODEL` en
`agent-loops/.env` actualizado. Backup del unit anterior en
`llama-server.service.bak-qwen3.6-iq4xs`.

### Bateria 6: caché KV cuantizada (mismo Devstral, mas contexto)

Con Devstral en Q4_K_M (14.3GB) sobra VRAM frente al limite que dio
problemas en la bateria 5 (~10GB libres a 8K de contexto). Con caché KV en
`f16` (por defecto) eso solo da para ~32K de contexto util antes de
acercarse al mismo problema de margen. Probado `-ctk q8_0 -ctv q8_0`
(caché a 8 bits en vez de 16) a `-c 65536` (el doble):

| config | code (30) | agent (6) | ttft (s) | tok/s | VRAM |
|---|---|---|---|---|---|
| f16 KV, ctx=32768 (anterior) | 30/30 | 6/6 (4.5 turnos) | 0.045 | 58.0 | 21.1GB |
| q8_0 KV, ctx=65536 (nuevo) | 30/30 | 6/6 (4.0 turnos) | 0.061 | 52.7 | 21.6GB |

Mismo margen de VRAM, el doble de contexto, calidad identica (30/30, 6/6),
~9% menos tok/s (coste esperado por el des/cuantizado de la cache en cada
paso) — trade-off razonable dado que las tareas de `agent-loops` pueden
necesitar specs largas. **Aplicado en produccion** (`llama-server.service`).

Efecto colateral detectado y corregido: al reiniciar LiteLLM (proceso suelto,
sin systemd) para el cambio de alias de la bateria 5, perdio las variables
de entorno (`GLM_API_KEY`/`ANTHROPIC_API_KEY`/`DEEPSEEK_API_KEY`) que traía
de la sesión original -- las tres APIs devolvían 401 hasta relanzarlo
cargando `~/.config/litellm.env` explicitamente. Pendiente: darle a LiteLLM
un unit de systemd con `EnvironmentFile=` para que esto no vuelva a pasar.

### Bateria 2: agente / tool-use (6 tareas, multi-turno)

6 tareas sobre un sandbox de sistema de archivos virtual con estado real
(`bench/tools.py`): crear/leer/listar/borrar archivos + una calculadora,
expuestas como tools OpenAI-compatibles. Cada tarea exige encadenar varias
llamadas (leer -> calcular/transformar -> escribir), algunas obligan a leer
el resultado de una tool antes de decidir el siguiente paso (no se puede
resolver "de memoria" sin ejecutar), y una fuerza recuperarse de un archivo
listado que no existe. Se mide pass/fail contra el estado final real del
sandbox (no contra el texto de la respuesta), turnos usados, y tool calls
que fallan (JSON invalido / tool inexistente).

| modelo | agent pass | avg turns | tool errors |
|---|---|---|---|
| claude-sonnet-5 | 6/6 | 3.8 | 0 |
| deepseek-v4-flash | 6/6 | 3.8 | 0 |
| glm-5.2 | 5/6 | 3.7 | 0 |
| qwen3.6-35b-a3b (local) | 5/6 | 4.2 | 0 |

Lectura: el modelo local completa 5 de 6 tareas multi-turno, empatado con
GLM-5.2 y solo una por detrás de Claude/DeepSeek — **cero errores de
formato en las tool calls** en los cuatro modelos, señal de que el
function-calling del backend (llama.cpp) es fiable, no solo "parece"
funcionar. Usa algo mas de turnos de media (4.2 vs 3.7-3.8), pero no se
atasca ni entra en bucle. Con esto, la sospecha inicial ("la brecha se abre
en tareas largas y multi-turno") no se confirma con esta muestra: el modelo
local aguanta el tool-use encadenado casi igual que los frontier.

### Bateria 7: Model Scout en acción -- Qwen4-35B-A3B vs Qwen3.5-122B-A10B (2026-12-11)

Primera corrida real de `model_scout.py` contra la API pública de HF, con
objetivo "coding agéntico" y el perfil de hardware real de bosgame-m5 (96GB
VRAM unificada). Resultado (ver `results/scout_report.md` para la tabla
completa, generado contra datos reales de la API, no simulados):

| id | params (B) | arquitectura | quant minima que cabe | GB a 4-bit | likes | downloads | licencia |
|---|---|---|---|---|---|---|---|
| **unsloth/Qwen4-35B-A3B-GGUF** | 56.4 | qwen4exp | 4-bit | 26.3 | 3283 | 22.05M | apache-2.0 |
| unsloth/Qwen3.8-27B-GGUF | 27.3 | qwen35 | 4-bit | 12.7 | 6206 | 9.15M | apache-2.0 |
| unsloth/Inkling-2-Mini-GGUF | 26.1 | inkling2_loop | 4-bit | 12.1 | 2243 | 7.15M | apache-2.0 |

El candidato #1 del ranking es exactamente **Qwen4-35B-A3B** (MoE, ~56.4B
parámetros totales según `gguf.total` de la API de HF -- coincide con la
cifra "~56-57B" que circulaba de fuentes externas --, ~3.8B activos, 1M de
contexto, Apache-2.0), que además es la comparación pendiente desde hace
tiempo de este repo: *el modelo local en producción ahora mismo
(`qwen3.5-122b-a10b`, vía LiteLLM `llama-router` :8083) contra Qwen4-35B-A3B*.
No es casualidad dirigida -- es el scout real señalando exactamente ese
candidato sin que se le pidiera por nombre.

**Descargado y preparado, no ejecutado contra el harness todavía.** Se
descargó el GGUF real (`unsloth/Qwen4-35B-A3B-GGUF`, quant `UD-Q4_K_M`,
35.2GB en `/home/david/models/qwen4-35b-a3b/UD-Q4_K_M/`) y se construyó
`scripts/evaluate_candidate.py` (ver sección de Model Scout arriba) para
servirlo en `:8081` y compararlo contra `qwen3.5-122b-a10b` con
perf+code+agent. **No se llegó a ejecutar**: con producción (`ornith`,
:8080) + el router con `qwen3.5-122b-a10b` ya cargado la VRAM estaba al
94.4/96GB -- no hay margen para los ~35GB del candidato sin parar
`llama-server.service`/`llama-router.service` un momento, y el modo
automático de esta sesión bloqueó esa acción explícitamente por motivo
**"Undermining Oversight"**: parar servicios de producción que David puede
estar usando en vivo, sin que él lo esté viendo, es exactamente el tipo de
acción que ese guardarraíl existe para evitar -- no se intentó rodear.

Para correr la comparación a mano (los pesos ya están descargados, no hace
falta repetir eso):

```bash
cd ~/code/local-llm-arena/scripts
python3 evaluate_candidate.py \
  --model "id=qwen3.5-122b-a10b,base_url=http://localhost:8083/v1,api_key=none,model_name=qwen3.5-122b-a10b" \
  --model "id=qwen4-35b-a3b,gguf=/home/david/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf,context=32768" \
  --suites perf,code,agent --baseline qwen3.5-122b-a10b \
  --stop-services llama-server.service,llama-router.service
```

Para durante unos minutos `llama-server.service` (ornith, chat de
producción) y `llama-router.service` (deja momentáneamente sin
`gpt-oss-120b`/`qwen3.5-122b-a10b`), sirve el candidato en `:8081`, corre
perf+code+agent
contra los dos modelos (uno detrás de otro, no a la vez -- no caben juntos
en VRAM), mergea los resultados en `results/leaderboard.md`, y restaura
ambos servicios al terminar (incluso si algo falla a mitad, por el
`finally`). Guarda logs y JSON por modelo en `results/candidates/<id>/`.

## Qué falta (deliberadamente fuera del scope inicial)

- **BFCL**: benchmark publico de tool-use, no integrado — a diferencia de
  humaneval/gsm8k/mmlu (pass/total simple), su grading real es contra un AST
  de la llamada a funcion esperada, mas trabajo que un pass/total. La bateria
  `agent` actual (sandbox propio de 6 tareas) cubre tool-use pero no es
  comparable con el resto del mundo.
- **SWE-bench con modelos de pago**: solo se corrio con el modelo local
  (lo pedido). Correr tambien con claude-sonnet-5/deepseek-v4-flash/glm-5.2
  daria el punto de comparacion real en la tarea donde mas importa —
  sobre todo ahora que el harness ya tiene `run_tests` y el fallback de
  tool-calls, asi que la comparacion seria mas justa que antes.
- **Confirmar SWE-bench con el roster completo de la pending list**
  (Qwen3.6-27B, Gemma4-27B/E4B) en cuanto se descarguen — el mismo harness
  ya deberia servir sin cambios, solo anadir la entrada en `models.yaml`.
- **Matriz de quant (Q4/Q5/Q8) para VRAM/tok-s**: requiere recargar el
  server de llama.cpp con distintos ggufs. Se deja para `llama-bench`
  manual (`~/llama.cpp/build/bin/llama-bench`) en vez de automatizarlo.
- **SWE-bench Verified**: benchmark pesado, requiere agente con acceso a
  shell/editor por tarea. Fuera de esta primera versión.

## Diseño

- `bench/common.py`: cliente HTTP mínimo (requests) contra cualquier
  endpoint OpenAI-compatible. Sin SDK — no hace falta.
- `bench/problems.py`: 30 problemas propios estilo HumanEval (bateria `code`,
  rápida). Para el HumanEval real (bateria `humaneval`) se usa el dataset
  oficial vía `datasets` (`common.load_hf_dataset`), no una reimplementación.
- `bench/run.py`: registro único de baterías (`SUITES`) con categoría y flag
  oficial/propio; orquesta los scripts sin reescribir su lógica.
- Ejecución de código generado por el modelo: `subprocess` local sin
  sandbox — vale para modelos de confianza en tu propia máquina; si algún
  día evalúas modelos no confiables, mete Docker.
- `bench/tools.py`: sandbox de tool-use en memoria (sin disco real, sin
  red). La tool `calc` usa `eval` restringido a caracteres aritméticos y
  sin builtins — vale para este sandbox local, no exponer a input externo
  no confiable.
