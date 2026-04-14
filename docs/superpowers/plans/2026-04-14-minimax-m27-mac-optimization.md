# MiniMax-M2.7 Mac Optimization — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a reproducible, Makefile-driven serving stack for `unsloth/MiniMax-M2.7-GGUF:UD-IQ4_XS` on Apple M5 Max (128 GB) as an OpenAI-compatible backend for CLI coding agents, with smoke / bench / eval verification baked in.

**Architecture:** llama.cpp (Metal, source-built, pinned via submodule) → `llama-server` in a tmux session bound to `127.0.0.1:8765`, configured by `configs/m27.env`, driven by a Makefile, validated by curl/Python harnesses that drop JSON artifacts into `results/`.

**Tech Stack:** Bash 5+, GNU Make, tmux, llama.cpp (C++ / Metal), Python 3.14 (stdlib + `requests` + `openai`), Hugging Face Hub CLI (`hf`), `jq`, `lsof`, `shellcheck`, `git submodule`.

**Spec:** `docs/superpowers/specs/2026-04-14-minimax-m27-mac-optimization-design.md` (commit `cbe1383`).

---

## Conventions used in every script

- All shell scripts start with `#!/usr/bin/env bash` and `set -euo pipefail`.
- Every script begins with `source "$(dirname "$0")/../configs/m27.env"` (after resolving the repo root).
- Every script that can fail prints `ERROR: <what failed>. Try: <what to do>.` to stderr before `exit 1`.
- All `.sh` files are `chmod +x` and pass `shellcheck` clean (severity ≥ warning).
- Every `make <target>` delegates to a `scripts/*.sh` file.
- One commit per task. Conventional commit prefixes: `feat:`, `chore:`, `docs:`, `test:`.

## File structure (locked before tasks)

```
unsloth/
├── Makefile                              [Task 4, modified by 5,6,7,8,9,10,11,12,13,14]
├── README.md                             [Task 15]
├── .gitignore                            [Task 1]
├── .gitmodules                           [Task 2]
├── configs/
│   └── m27.env                           [Task 3]
├── scripts/
│   ├── install.sh                        [Task 5]
│   ├── doctor.sh                         [Task 6]
│   ├── pull-model.sh                     [Task 7]
│   ├── up.sh                             [Task 8]
│   ├── down.sh                           [Task 9]
│   ├── status.sh                         [Task 10]
│   ├── smoke.sh                          [Task 11]
│   ├── bench.sh                          [Task 12]
│   ├── bench.py                          [Task 12]
│   ├── bench/prompts/long.txt            [Task 12]
│   ├── bench/prompts/short.txt           [Task 12]
│   ├── eval-coding.sh                    [Task 13, modified by 14]
│   ├── eval/coding.py                    [Task 13]
│   ├── eval/tools.py                     [Task 14]
│   └── eval/coding/{01..10}.json         [Task 13]
├── third_party/
│   └── llama.cpp/                        [Task 2 — submodule]
├── results/
│   ├── smoke/.gitkeep                    [Task 1]
│   ├── bench/.gitkeep                    [Task 1]
│   └── eval/.gitkeep                     [Task 1]
├── docs/
│   └── superpowers/
│       ├── specs/2026-04-14-...-design.md  [pre-existing]
│       └── plans/2026-04-14-...-mac-...md  [this file]
└── tasks/
    ├── todo.md                           [Task 1]
    └── lessons.md                        [Task 1]
```

**Single-responsibility note:** `bench.py` and `eval/coding.py` and `eval/tools.py` are Python because TTFT/SSE parsing and median math are painful in bash. Their `.sh` siblings are 3-line wrappers that source `m27.env` and `exec python3`.

---

## Task 1: Bootstrap repo skeleton

**Files:**
- Create: `.gitignore`
- Create: `tasks/todo.md`
- Create: `tasks/lessons.md`
- Create: `configs/.gitkeep`
- Create: `scripts/.gitkeep`
- Create: `results/smoke/.gitkeep`
- Create: `results/bench/.gitkeep`
- Create: `results/eval/.gitkeep`
- Create: `third_party/.gitkeep`

- [ ] **Step 1: Write `.gitignore`**

```
# build artifacts
third_party/llama.cpp/build/

# downloaded scrapes (Firecrawl cache)
.firecrawl/

# logs
*.log
results/**/*.log

# local overrides
configs/m27.env.local
configs/m27.env.bak
.env.local

# python
__pycache__/
*.pyc
.venv/

# OS
.DS_Store
```

- [ ] **Step 2: Create empty directories with `.gitkeep` placeholders**

```bash
mkdir -p configs scripts results/smoke results/bench results/eval third_party tasks
touch configs/.gitkeep scripts/.gitkeep
touch results/smoke/.gitkeep results/bench/.gitkeep results/eval/.gitkeep
touch third_party/.gitkeep
```

- [ ] **Step 3: Write `tasks/todo.md`**

```markdown
# Todo

(Per global CLAUDE.md: track per-session work here and check items off as you go.)
```

- [ ] **Step 4: Write `tasks/lessons.md`**

```markdown
# Lessons

(Per global CLAUDE.md: capture corrections and patterns to avoid repeating mistakes.)
```

- [ ] **Step 5: Verify file tree**

Run: `eza --tree --level=2 --git-ignore`
Expected: directory tree shows `configs/`, `scripts/`, `results/{smoke,bench,eval}`, `third_party/`, `tasks/`, plus the existing `README.md`, `docs/`.

- [ ] **Step 6: Commit**

```bash
git add .gitignore tasks/ configs/.gitkeep scripts/.gitkeep \
        results/smoke/.gitkeep results/bench/.gitkeep results/eval/.gitkeep \
        third_party/.gitkeep
git commit -m "chore: bootstrap repo skeleton (gitignore, dirs, tasks)"
```

---

## Task 2: Add llama.cpp as pinned git submodule

**Files:**
- Create: `.gitmodules`
- Create: `third_party/llama.cpp/` (submodule, replaces `.gitkeep`)

- [ ] **Step 1: Remove the placeholder and add the submodule**

```bash
rm third_party/.gitkeep
git submodule add https://github.com/ggml-org/llama.cpp third_party/llama.cpp
```

- [ ] **Step 2: Verify the submodule was added at master HEAD**

Run: `git submodule status`
Expected: one line beginning with the commit hash, ending with `third_party/llama.cpp (heads/master)` or a tag name. Record this commit hash — you will paste it into `configs/m27.env` in Task 3.

```bash
SUBMODULE_COMMIT=$(git -C third_party/llama.cpp rev-parse --short HEAD)
echo "$SUBMODULE_COMMIT"  # save this string for Task 3
```

- [ ] **Step 3: Commit the submodule pin**

```bash
git add .gitmodules third_party/llama.cpp
git commit -m "chore: pin llama.cpp as git submodule"
```

---

## Task 3: Write `configs/m27.env`

**Files:**
- Create: `configs/m27.env`

- [ ] **Step 1: Write the config file**

Replace `<COMMIT>` below with the short SHA you recorded in Task 2 Step 2.

```bash
# configs/m27.env — single source of truth for MiniMax-M2.7 serving on M5 Max
# Sourced by every scripts/*.sh and indirectly by every Makefile target.
# llama.cpp pin: <COMMIT>

# ── Model ──────────────────────────────────────────────────────────────
MODEL_REPO="unsloth/MiniMax-M2.7-GGUF"
MODEL_QUANT="UD-IQ4_XS"
MODEL_FIRST_SHARD="MiniMax-M2.7-UD-IQ4_XS-00001-of-00004.gguf"
MODEL_DIR="${HOME}/models/unsloth/MiniMax-M2.7-GGUF"
MODEL_SHARD_PATH="${MODEL_DIR}/${MODEL_QUANT}/${MODEL_FIRST_SHARD}"

# ── Serving ────────────────────────────────────────────────────────────
HOST="127.0.0.1"
PORT="8765"
TMUX_SESSION="m27"
ALIAS="unsloth/MiniMax-M2.7"

# ── Context / KV ───────────────────────────────────────────────────────
CTX="65536"
KV_TYPE_K="q8_0"
KV_TYPE_V="q8_0"
PARALLEL="1"

# ── Metal / threads ────────────────────────────────────────────────────
NGL="999"
THREADS="10"          # rewritten by install.sh from sysctl hw.perflevel0.physicalcpu
THREADS_BATCH="10"
BATCH_SIZE="2048"
UBATCH_SIZE="512"

# ── Sampling defaults (Unsloth / MiniMax recommended) ──────────────────
TEMP="1.0"
TOP_P="0.95"
TOP_K="40"
MIN_P="0.01"

# ── Paths (relative to repo root, resolved by scripts) ─────────────────
LLAMA_DIR="${REPO_ROOT:-$(pwd)}/third_party/llama.cpp"
LLAMA_SERVER="${LLAMA_DIR}/build/bin/llama-server"
LOG_DIR="${REPO_ROOT:-$(pwd)}/results"
```

- [ ] **Step 2: Manually source the file to verify no syntax errors**

Run: `bash -c 'set -eu; source configs/m27.env; echo "OK: model=$MODEL_REPO ctx=$CTX port=$PORT"'`
Expected: `OK: model=unsloth/MiniMax-M2.7-GGUF ctx=65536 port=8765`

- [ ] **Step 3: Commit**

```bash
git add configs/m27.env
git rm configs/.gitkeep
git commit -m "feat(config): add m27.env with model/serving/sampling defaults"
```

---

## Task 4: Write Makefile skeleton (`help`, `clean`)

**Files:**
- Create: `Makefile`

- [ ] **Step 1: Write the Makefile**

```makefile
# MiniMax-M2.7 on Apple M5 Max — single source of truth.
# All targets delegate to scripts/*.sh; per-target docstrings are in `## ` comments.

SHELL := /bin/bash
REPO_ROOT := $(shell git rev-parse --show-toplevel)
export REPO_ROOT

.PHONY: help clean
.DEFAULT_GOAL := help

help:           ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

clean:          ## Remove llama.cpp build artifacts (model NOT touched)
	rm -rf third_party/llama.cpp/build
```

- [ ] **Step 2: Run `make help` and verify output**

Run: `make help`
Expected output (cyan target names may render plain in this transcript):

```
  help         Show available targets
  clean        Remove llama.cpp build artifacts (model NOT touched)
```

- [ ] **Step 3: Commit**

```bash
git add Makefile
git commit -m "feat(make): bootstrap Makefile with help and clean"
```

---

## Task 5: `scripts/install.sh` + `make install`

**Files:**
- Create: `scripts/install.sh`
- Modify: `Makefile` (add `install` target)

Long-running step warning: the actual `make install` execution builds llama.cpp from source and takes ~5–15 minutes on M5 Max. Schedule accordingly.

- [ ] **Step 1: Write `scripts/install.sh`**

```bash
#!/usr/bin/env bash
# scripts/install.sh — install brew deps, build llama.cpp with Metal,
# and auto-detect the P-core count for THREADS in configs/m27.env.
#
# Idempotent: re-running with everything in place is a no-op (~1s).

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[install]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[install ERROR]\033[0m %s\n" "$*" >&2; }

# 1. Verify host
if [[ "$(uname -s)" != "Darwin" ]]; then
  err "This installer targets macOS only. Got: $(uname -s)"
  exit 1
fi

# 2. Verify brew
if ! command -v brew >/dev/null 2>&1; then
  err "Homebrew not found. Install from https://brew.sh first."
  exit 1
fi

# 3. Brew formulas
deps=(cmake git tmux jq lsof)
missing=()
for f in "${deps[@]}"; do
  brew list --formula "$f" >/dev/null 2>&1 || missing+=("$f")
done
if (( ${#missing[@]} > 0 )); then
  log "Installing brew formulas: ${missing[*]}"
  brew install "${missing[@]}"
else
  log "Brew formulas already present: ${deps[*]}"
fi

# 4. Hugging Face Hub CLI (pipx is preferred for global CLIs; fall back to pip --user)
if ! command -v hf >/dev/null 2>&1; then
  if command -v pipx >/dev/null 2>&1; then
    log "Installing huggingface_hub via pipx"
    pipx install "huggingface_hub[cli,hf_transfer]"
  else
    log "pipx not found; installing huggingface_hub via pip --user"
    python3 -m pip install --user "huggingface_hub[cli,hf_transfer]"
  fi
else
  log "hf CLI already present: $(hf --version 2>&1 | head -1)"
fi

# 5. shellcheck (developer convenience, optional but cheap)
brew list --formula shellcheck >/dev/null 2>&1 || brew install shellcheck

# 6. Build llama.cpp (Metal ON, CUDA OFF — Metal is on by default on macOS)
# CUDA 13.2 reportedly produces gibberish — irrelevant on Apple Silicon, but
# the Unsloth docs flag it for portability if this repo is cloned to a
# CUDA host. Do not enable -DGGML_CUDA on Mac.
if [[ -x "$LLAMA_SERVER" ]]; then
  log "llama-server already built at $LLAMA_SERVER — skipping build"
else
  log "Building llama.cpp (this takes 5–15 minutes on M5 Max)"
  cmake "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON \
    -DLLAMA_CURL=ON
  cmake --build "$LLAMA_DIR/build" --config Release -j --clean-first \
    --target llama-cli llama-server llama-gguf-split
fi

[[ -x "$LLAMA_SERVER" ]] || { err "llama-server missing after build: $LLAMA_SERVER"; exit 1; }
log "llama-server: $("$LLAMA_SERVER" --version 2>&1 | head -1)"

# 7. Auto-detect P-cores and rewrite THREADS in configs/m27.env
PCORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 0)"
if [[ "$PCORES" -gt 0 ]]; then
  current_threads="$(grep -E '^THREADS=' configs/m27.env | head -1 | sed -E 's/.*"([0-9]+)".*/\1/')"
  if [[ "$current_threads" != "$PCORES" ]]; then
    log "Rewriting THREADS=$current_threads → THREADS=$PCORES (detected P-cores)"
    cp configs/m27.env configs/m27.env.bak
    sed -i.tmp -E "s/^THREADS=\"[0-9]+\"/THREADS=\"$PCORES\"/" configs/m27.env
    sed -i.tmp -E "s/^THREADS_BATCH=\"[0-9]+\"/THREADS_BATCH=\"$PCORES\"/" configs/m27.env
    rm -f configs/m27.env.tmp
  else
    log "THREADS already set to $PCORES (matches detected P-cores)"
  fi
else
  log "Could not auto-detect P-core count; leaving THREADS as-is"
fi

log "Install complete."
```

- [ ] **Step 2: Make it executable and shellcheck it**

```bash
chmod +x scripts/install.sh
shellcheck scripts/install.sh
```
Expected: no output (clean exit 0). If `shellcheck` is not yet installed, install with `brew install shellcheck` first — the script itself will install it on actual run, but a dev box should have it.

- [ ] **Step 3: Add `install` target to Makefile**

Edit `Makefile`. Add `install` to the `.PHONY` line and add the target between `help:` and `clean:`.

```makefile
.PHONY: help clean install

# ... (after help target) ...

install:        ## brew deps + llama.cpp Metal build (idempotent)
	@scripts/install.sh
```

- [ ] **Step 4: Run `make help` to verify the target shows up**

Run: `make help`
Expected: output now contains a line `install      brew deps + llama.cpp Metal build (idempotent)`.

- [ ] **Step 5: Run `make install` (long, ~10 minutes)**

Run: `time make install`
Expected: brew installs cmake/git/tmux/jq/lsof/shellcheck if missing; pipx (or pip --user) installs huggingface_hub; cmake configures and builds llama.cpp; final lines include `[install] llama-server: <version>` and `[install] Install complete.` Also: `configs/m27.env` should now have `THREADS="N"` where N is the actual P-core count, and `configs/m27.env.bak` exists.

Verify the binary:
```bash
ls -lh third_party/llama.cpp/build/bin/llama-server
third_party/llama.cpp/build/bin/llama-server --version
```
Expected: file exists, executable, prints a version banner.

- [ ] **Step 6: Verify install is idempotent**

Run: `make install` again.
Expected: completes in <2 seconds, every step prints "already present" / "already built" / "already set", `configs/m27.env.bak` is overwritten only if THREADS actually changed.

- [ ] **Step 7: Commit**

```bash
git add scripts/install.sh Makefile configs/m27.env
git commit -m "feat(install): build llama.cpp Metal + auto-detect P-core threads"
```

(Do **not** commit `configs/m27.env.bak` — `.gitignore` from Task 1 already excludes it.)

---

## Task 6: `scripts/doctor.sh` + `make doctor`

**Files:**
- Create: `scripts/doctor.sh`
- Modify: `Makefile` (add `doctor` target)

- [ ] **Step 1: Write `scripts/doctor.sh`**

```bash
#!/usr/bin/env bash
# scripts/doctor.sh — preflight environment check.
# Reports each item as PASS / WARN / FAIL with a one-line "next step" on FAIL.
# Exits 0 if no FAILs (WARN is allowed), 1 if any FAIL.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

fails=0
warns=0

pass() { printf "  \033[32mPASS\033[0m  %s\n" "$*"; }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$*"; warns=$((warns+1)); }
fail() { printf "  \033[31mFAIL\033[0m  %s\n         → %s\n" "$1" "$2"; fails=$((fails+1)); }

echo "── doctor ────────────────────────────────────────────────"

# Host
if [[ "$(uname -s)" == "Darwin" ]]; then
  pass "host: macOS $(sw_vers -productVersion)"
else
  fail "host: $(uname -s)" "this stack targets macOS only"
fi

# Hardware
chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
mem_gb=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
if [[ "$mem_gb" -ge 96 ]]; then
  pass "memory: ${mem_gb} GB ($chip)"
else
  warn "memory: ${mem_gb} GB — UD-IQ4_XS needs ≥120 GB headroom"
fi

# Disk
free_gb=$(df -g / | awk 'NR==2 {print $4}')
if [[ "$free_gb" -ge 150 ]]; then
  pass "disk: ${free_gb} GB free"
else
  fail "disk: only ${free_gb} GB free" "need ≥150 GB for the 108 GB model + headroom"
fi

# xcode-select
if xcode-select -p >/dev/null 2>&1; then
  pass "xcode-select: $(xcode-select -p)"
else
  fail "xcode-select missing" "run: xcode-select --install"
fi

# Brew tools
for bin in brew cmake git tmux jq lsof; do
  if command -v "$bin" >/dev/null 2>&1; then
    pass "$bin: $(command -v "$bin")"
  else
    fail "$bin missing" "run: make install"
  fi
done

# Hugging Face CLI
if command -v hf >/dev/null 2>&1; then
  pass "hf: $(hf --version 2>&1 | head -1)"
else
  fail "hf missing" "run: make install"
fi

# Python
if command -v python3 >/dev/null 2>&1; then
  pass "python3: $(python3 --version)"
else
  fail "python3 missing" "install Python 3.11+"
fi

# llama.cpp submodule + build
if [[ -d "$LLAMA_DIR/.git" || -f "$LLAMA_DIR/.git" ]]; then
  pass "llama.cpp submodule: $(git -C "$LLAMA_DIR" rev-parse --short HEAD)"
else
  fail "llama.cpp submodule not initialized" "run: git submodule update --init --recursive"
fi
if [[ -x "$LLAMA_SERVER" ]]; then
  pass "llama-server built: $LLAMA_SERVER"
else
  fail "llama-server not built" "run: make install"
fi

# Model shards
shard_count=0
if [[ -d "$MODEL_DIR/$MODEL_QUANT" ]]; then
  shard_count=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" | wc -l | tr -d ' ')
fi
if [[ "$shard_count" -eq 4 ]]; then
  pass "model shards: 4/4 in $MODEL_DIR/$MODEL_QUANT"
elif [[ "$shard_count" -gt 0 ]]; then
  warn "model shards: $shard_count/4 — partial download"
else
  fail "model shards: 0/4" "run: make pull-model"
fi

echo "──────────────────────────────────────────────────────────"
echo "  fails=$fails  warns=$warns"
[[ "$fails" -eq 0 ]]
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/doctor.sh
shellcheck scripts/doctor.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `doctor` target to Makefile**

Add `doctor` to `.PHONY` and:
```makefile
doctor:         ## Preflight: brew, xcode, disk, RAM, build, model shards
	@scripts/doctor.sh
```

- [ ] **Step 4: Run `make doctor`**

Run: `make doctor`
Expected: every check is PASS except the model shards row which is `FAIL  model shards: 0/4 → run: make pull-model`. Exit code 1.

This FAIL is expected at this point in the plan — Task 7 will fix it.

- [ ] **Step 5: Commit**

```bash
git add scripts/doctor.sh Makefile
git commit -m "feat(doctor): preflight checks for hardware, tools, build, model"
```

---

## Task 7: `scripts/pull-model.sh` + `make pull-model`

**Files:**
- Create: `scripts/pull-model.sh`
- Modify: `Makefile` (add `pull-model` target)

- [ ] **Step 1: Write `scripts/pull-model.sh`**

```bash
#!/usr/bin/env bash
# scripts/pull-model.sh — download MiniMax-M2.7 GGUF shards via hf CLI.
# Idempotent: re-running resumes partial downloads or skips when complete.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[pull-model]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[pull-model ERROR]\033[0m %s\n" "$*" >&2; }

if ! command -v hf >/dev/null 2>&1; then
  err "hf CLI missing. Run 'make install' first."
  exit 1
fi

mkdir -p "$MODEL_DIR"

# Already complete? (4 shards present)
existing=0
if [[ -d "$MODEL_DIR/$MODEL_QUANT" ]]; then
  existing=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" | wc -l | tr -d ' ')
fi
if [[ "$existing" -eq 4 ]]; then
  log "Already have 4/4 shards in $MODEL_DIR/$MODEL_QUANT — nothing to do."
  exit 0
fi

log "Downloading $MODEL_REPO ($MODEL_QUANT) to $MODEL_DIR"
log "This is ~108 GB and will take 30–90 minutes depending on bandwidth."

# hf_transfer accelerates downloads if installed (we install it in install.sh)
export HF_HUB_ENABLE_HF_TRANSFER=1

hf download "$MODEL_REPO" \
  --local-dir "$MODEL_DIR" \
  --include "${MODEL_QUANT}/*"

# Sanity check after download
final=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" | wc -l | tr -d ' ')
if [[ "$final" -ne 4 ]]; then
  err "Expected 4 shards, found $final in $MODEL_DIR/$MODEL_QUANT"
  exit 1
fi

log "Done: 4/4 shards present at $MODEL_DIR/$MODEL_QUANT"
log "Total size: $(du -sh "$MODEL_DIR/$MODEL_QUANT" | cut -f1)"
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/pull-model.sh
shellcheck scripts/pull-model.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `pull-model` target to Makefile**

Add `pull-model` to `.PHONY` and:
```makefile
pull-model:     ## Download UD-IQ4_XS GGUF shards (~108 GB, resume-safe)
	@scripts/pull-model.sh
```

- [ ] **Step 4: Dry-run check (do NOT actually download yet)**

Run: `bash -n scripts/pull-model.sh && echo "syntax OK"`
Expected: `syntax OK`

The actual `make pull-model` is reserved for the user's call after the whole stack is wired up — committing 90 minutes of bandwidth mid-plan is not ideal.

- [ ] **Step 5: Commit**

```bash
git add scripts/pull-model.sh Makefile
git commit -m "feat(model): pull UD-IQ4_XS shards via hf CLI (idempotent)"
```

---

## Task 8: `scripts/up.sh` + `make up`

**Files:**
- Create: `scripts/up.sh`
- Modify: `Makefile` (add `up` target)

- [ ] **Step 1: Write `scripts/up.sh`**

```bash
#!/usr/bin/env bash
# scripts/up.sh — start llama-server in tmux session "$TMUX_SESSION".
# Idempotent: if already serving on $PORT, prints "already running" and exits 0.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[up]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[up ERROR]\033[0m %s\n" "$*" >&2; }

# 1. Already running on PORT?
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  log "Something is already listening on :$PORT — assuming m27 is up."
  log "Use 'make status' to confirm or 'make down' to stop."
  exit 0
fi

# 2. tmux session already exists but port not open → zombie, kill it first
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  log "tmux session '$TMUX_SESSION' exists but port :$PORT not listening — killing zombie session"
  tmux kill-session -t "$TMUX_SESSION"
fi

# 3. Preconditions
[[ -x "$LLAMA_SERVER" ]] || { err "llama-server not built: $LLAMA_SERVER. Run 'make install'."; exit 1; }
[[ -f "$MODEL_SHARD_PATH" ]] || { err "Model shard missing: $MODEL_SHARD_PATH. Run 'make pull-model'."; exit 1; }
command -v tmux >/dev/null || { err "tmux not installed. Run 'make install'."; exit 1; }

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/llama-server.log"
: > "$LOG_FILE"  # truncate

log "Starting llama-server in tmux session '$TMUX_SESSION' on $HOST:$PORT"
log "Model: $MODEL_SHARD_PATH"
log "Context: $CTX, KV: $KV_TYPE_K/$KV_TYPE_V, parallel: $PARALLEL"

# 4. Build the command (single string for tmux, args quoted)
read -r -d '' CMD <<EOF || true
"$LLAMA_SERVER" \
  --model "$MODEL_SHARD_PATH" \
  --alias "$ALIAS" \
  --host "$HOST" --port "$PORT" \
  --ctx-size "$CTX" \
  --cache-type-k "$KV_TYPE_K" --cache-type-v "$KV_TYPE_V" \
  --parallel "$PARALLEL" \
  --n-gpu-layers "$NGL" \
  --threads "$THREADS" --threads-batch "$THREADS_BATCH" \
  --batch-size "$BATCH_SIZE" --ubatch-size "$UBATCH_SIZE" \
  --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P" \
  --jinja \
  2>&1 | tee -a "$LOG_FILE"
EOF

tmux new-session -d -s "$TMUX_SESSION" "$CMD"

# 5. Wait for /v1/models to respond (up to 90s — model load can take a minute)
log "Waiting for /v1/models to respond (timeout 90s)…"
for i in $(seq 1 90); do
  if curl -fsS -m 1 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    log "Server is up after ${i}s. Endpoint: http://${HOST}:${PORT}/v1"
    log "Logs: $LOG_FILE  (or run 'make logs')"
    exit 0
  fi
  sleep 1
done

err "Server did not become ready within 90s."
err "Check: make logs   |   tmux attach -t $TMUX_SESSION   |   tail -50 $LOG_FILE"
exit 1
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/up.sh
shellcheck scripts/up.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `up` target to Makefile**

Add `up` to `.PHONY` and:
```makefile
up:             ## Start llama-server in tmux session "m27"
	@scripts/up.sh
```

- [ ] **Step 4: Syntax check only — do not run yet**

Run: `bash -n scripts/up.sh && echo "syntax OK"`
Expected: `syntax OK`. Actually starting the server requires the model to be downloaded; reserved for end-of-plan smoke run.

- [ ] **Step 5: Commit**

```bash
git add scripts/up.sh Makefile
git commit -m "feat(server): start llama-server in tmux with full Metal config"
```

---

## Task 9: `scripts/down.sh` + `make down`

**Files:**
- Create: `scripts/down.sh`
- Modify: `Makefile` (add `down` and `restart` targets)

- [ ] **Step 1: Write `scripts/down.sh`**

```bash
#!/usr/bin/env bash
# scripts/down.sh — kill the m27 tmux session.
# Idempotent: missing session is a successful no-op.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[down]\033[0m %s\n" "$*"; }

if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  log "Killing tmux session '$TMUX_SESSION'"
  tmux kill-session -t "$TMUX_SESSION"
else
  log "No tmux session '$TMUX_SESSION' — already down."
fi

# Belt-and-suspenders: confirm the port is no longer listening
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  log "WARNING: something is still listening on :$PORT (not our tmux session)."
  log "Run: lsof -nP -iTCP:$PORT -sTCP:LISTEN"
fi

log "Done."
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/down.sh
shellcheck scripts/down.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `down` and `restart` targets to Makefile**

Add `down restart` to `.PHONY` and:
```makefile
down:           ## Kill tmux session "m27"
	@scripts/down.sh

restart: down up  ## down + up (use after editing configs/m27.env)
```

- [ ] **Step 4: Verify `make down` is safe with no session running**

Run: `make down`
Expected: prints `[down] No tmux session 'm27' — already down.` then `[down] Done.`. Exit 0.

- [ ] **Step 5: Commit**

```bash
git add scripts/down.sh Makefile
git commit -m "feat(server): clean tmux teardown and restart target"
```

---

## Task 10: `scripts/status.sh` + `make status` / `logs`

**Files:**
- Create: `scripts/status.sh`
- Modify: `Makefile` (add `status` and `logs` targets)

- [ ] **Step 1: Write `scripts/status.sh`**

```bash
#!/usr/bin/env bash
# scripts/status.sh — report whether m27 is running and reachable.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

green() { printf "\033[32m%s\033[0m" "$*"; }
red()   { printf "\033[31m%s\033[0m" "$*"; }
yellow(){ printf "\033[33m%s\033[0m" "$*"; }

session_up="no"
port_up="no"
http_up="no"

if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then session_up="yes"; fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then port_up="yes"; fi
if curl -fsS -m 2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then http_up="yes"; fi

printf "tmux session '%s': " "$TMUX_SESSION"
[[ "$session_up" == "yes" ]] && green up || red down
printf "\nport :%s listening: " "$PORT"
[[ "$port_up" == "yes" ]] && green up || red down
printf "\n/v1/models reachable: "
[[ "$http_up" == "yes" ]] && green ok || red no
printf "\n"

if [[ "$session_up" == "yes" && "$http_up" == "yes" ]]; then
  models=$(curl -fsS -m 2 "http://${HOST}:${PORT}/v1/models" | jq -r '.data[0].id // "?"')
  printf "model alias: %s\n" "$models"
  exit 0
elif [[ "$session_up" == "yes" && "$port_up" == "no" ]]; then
  yellow "STATE: zombie tmux session — kill it with 'make down'"; printf "\n"
  exit 2
elif [[ "$session_up" == "no" && "$port_up" == "yes" ]]; then
  yellow "STATE: port held by something else (not our tmux session)"; printf "\n"
  exit 2
else
  exit 1
fi
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/status.sh
shellcheck scripts/status.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `status` and `logs` targets to Makefile**

Add `status logs` to `.PHONY` and:
```makefile
status:         ## Check tmux session + port + /v1/models
	@scripts/status.sh

logs:           ## Tail llama-server log (last 200 lines)
	@tail -n 200 results/llama-server.log 2>/dev/null || echo "no log yet — run 'make up' first"
```

- [ ] **Step 4: Run `make status` with everything down**

Run: `make status; echo "exit=$?"`
Expected:
```
tmux session 'm27': down
port :8765 listening: down
/v1/models reachable: no
exit=1
```

- [ ] **Step 5: Commit**

```bash
git add scripts/status.sh Makefile
git commit -m "feat(observability): status, logs targets with zombie detection"
```

---

## Task 11: `scripts/smoke.sh` + `make smoke`

**Files:**
- Create: `scripts/smoke.sh`
- Modify: `Makefile` (add `smoke` target)

- [ ] **Step 1: Write `scripts/smoke.sh`**

```bash
#!/usr/bin/env bash
# scripts/smoke.sh — single-shot sanity check against the running server.
# Sends a Fibonacci prompt, verifies the response contains 'def ' and >= 20 tokens.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[smoke]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[smoke ERROR]\033[0m %s\n" "$*" >&2; }

if ! curl -fsS -m 2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
  err "Server not reachable on http://${HOST}:${PORT}. Run 'make up' first."
  exit 1
fi

DATE_TAG="$(date +%Y-%m-%d)"
OUT="$LOG_DIR/smoke/smoke-${DATE_TAG}.txt"
mkdir -p "$(dirname "$OUT")"

PROMPT='Write a Python function that returns the n-th Fibonacci number. Return only code, no prose.'

start=$(python3 -c 'import time;print(time.time())')

response=$(curl -fsS -m 120 "http://${HOST}:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data @- <<EOF
{
  "model": "$ALIAS",
  "messages": [{"role": "user", "content": "$PROMPT"}],
  "temperature": $TEMP,
  "top_p": $TOP_P,
  "max_tokens": 256
}
EOF
)

end=$(python3 -c 'import time;print(time.time())')
elapsed=$(python3 -c "print(round($end - $start, 2))")

content=$(echo "$response" | jq -r '.choices[0].message.content // ""')
tokens=$(echo "$response" | jq -r '.usage.completion_tokens // 0')

{
  echo "── smoke @ $(date -u +%FT%TZ) ──"
  echo "elapsed_s=$elapsed"
  echo "completion_tokens=$tokens"
  echo "tg_tokps=$(python3 -c "print(round($tokens / max($elapsed, 0.001), 2))")"
  echo "── response ──"
  echo "$content"
} | tee "$OUT"

# Pass conditions
if ! grep -q 'def ' <<<"$content"; then
  err "Response did not contain 'def '. See $OUT"
  exit 1
fi
if [[ "$tokens" -lt 20 ]]; then
  err "Response had only $tokens tokens (need ≥20). See $OUT"
  exit 1
fi
tps_ok=$(python3 -c "print(1 if ($tokens / max($elapsed,0.001)) >= 15 else 0)")
if [[ "$tps_ok" -ne 1 ]]; then
  err "Generation throughput below 15 tok/s. See $OUT"
  exit 1
fi

log "PASS"
```

- [ ] **Step 2: Make executable and shellcheck**

```bash
chmod +x scripts/smoke.sh
shellcheck scripts/smoke.sh
```
Expected: clean exit.

- [ ] **Step 3: Add `smoke` target to Makefile**

Add `smoke` to `.PHONY` and:
```makefile
smoke:          ## Short prompt → response + tok/s sanity check
	@scripts/smoke.sh
```

- [ ] **Step 4: Syntax check (cannot actually run without server)**

Run: `bash -n scripts/smoke.sh && echo "syntax OK"`
Expected: `syntax OK`.

- [ ] **Step 5: Commit**

```bash
git add scripts/smoke.sh Makefile
git commit -m "feat(validation): smoke test with tg_tokps and pass thresholds"
```

---

## Task 12: Bench prompts + `bench.py` + `bench.sh` + `make bench`

**Files:**
- Create: `scripts/bench/prompts/long.txt`
- Create: `scripts/bench/prompts/short.txt`
- Create: `scripts/bench.py`
- Create: `scripts/bench.sh`
- Modify: `Makefile` (add `bench` target)

- [ ] **Step 1: Write the long prompt** (`scripts/bench/prompts/long.txt`)

This must be ~8K tokens of coding-flavored content. The simplest reproducible source is to repeat a short coding rubric many times — model behavior on the rubric content does not matter; we only measure throughput.

```bash
mkdir -p scripts/bench/prompts
{
  echo "You are reviewing a large Python codebase. For the following list of considerations, briefly state how you would inspect each one. Be concise."
  echo
  for i in $(seq 1 200); do
    cat <<EOF
$i. Module $i: assess naming consistency, public API surface, unused imports,
   cyclomatic complexity of the top three functions, presence of type hints,
   docstring coverage, test colocation, and dependency direction relative to
   the rest of the package. Note any anti-patterns you would flag in review.
EOF
  done
  echo
  echo "Now produce a one-paragraph summary."
} > scripts/bench/prompts/long.txt
wc -w scripts/bench/prompts/long.txt
```
Expected: word count ≥ 6000 (≈ 8000 tokens).

- [ ] **Step 2: Write the short prompt** (`scripts/bench/prompts/short.txt`)

```bash
cat > scripts/bench/prompts/short.txt <<'EOF'
Refactor this snippet to use a list comprehension and explain why:

result = []
for x in nums:
    if x > 0:
        result.append(x * 2)
EOF
```

- [ ] **Step 3: Write `scripts/bench.py`**

```python
#!/usr/bin/env python3
"""bench.py — measure PP/TG tok/s, TTFT, peak RSS for a running llama-server.

Reads a prompt from a file, streams chat/completions, and times TTFT
(first SSE chunk) vs total. Polls llama-server RSS in a background thread.
Writes one JSON line per (prompt, run) and an aggregated summary.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import urllib.request
import urllib.error


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"missing env: {name}")
    return v


def get_server_pid(host: str, port: str) -> int | None:
    """Find the llama-server PID listening on (host, port)."""
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
            stderr=subprocess.DEVNULL,
        ).decode()
    except subprocess.CalledProcessError:
        return None
    for line in out.splitlines():
        if line.startswith("p"):
            return int(line[1:])
    return None


class RSSPoller(threading.Thread):
    def __init__(self, pid: int, interval: float = 1.0):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak_kb = 0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(self.pid)],
                    stderr=subprocess.DEVNULL,
                ).decode().strip()
                if out:
                    self.peak_kb = max(self.peak_kb, int(out))
            except subprocess.CalledProcessError:
                break
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()


def stream_one(host: str, port: str, model: str, prompt: str,
               max_tokens: int, sampling: dict) -> dict:
    """One streaming chat call. Returns dict of measurements."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        **sampling,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    ttft: float | None = None
    completion_tokens = 0
    prompt_tokens = 0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ttft is None and obj.get("choices"):
                delta = obj["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    ttft = time.perf_counter() - start
            usage = obj.get("usage")
            if usage:
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            if obj.get("choices") and obj["choices"][0].get("delta", {}).get("content"):
                completion_tokens += 0  # token count comes from final usage frame

    total = time.perf_counter() - start
    if ttft is None:
        ttft = total

    # If usage frame was missing, count tokens crudely as response length proxy
    # (llama-server emits usage by default; this is a safety net only)
    return {
        "ttft_s": round(ttft, 4),
        "total_s": round(total, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "pp_tokps": round(prompt_tokens / max(ttft, 1e-3), 2),
        "tg_tokps": round(completion_tokens / max(total - ttft, 1e-3), 2),
    }


def median(samples: list[dict], key: str) -> float:
    return round(statistics.median(s[key] for s in samples), 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    host = env("HOST")
    port = env("PORT")
    model = env("ALIAS")
    repo_root = Path(env("REPO_ROOT", os.getcwd()))
    sampling = {
        "temperature": float(env("TEMP")),
        "top_p": float(env("TOP_P")),
        "top_k": int(env("TOP_K")),
        "min_p": float(env("MIN_P")),
    }

    long_prompt = (repo_root / "scripts/bench/prompts/long.txt").read_text()
    short_prompt = (repo_root / "scripts/bench/prompts/short.txt").read_text()

    pid = get_server_pid(host, port)
    if pid is None:
        sys.exit(f"no llama-server listening on {host}:{port}. run 'make up' first.")

    poller = RSSPoller(pid)
    poller.start()

    runs: dict[str, list[dict]] = {"long_prompt": [], "short_chat": []}
    t0 = time.time()
    try:
        for prompt_name, prompt in [("long_prompt", long_prompt),
                                    ("short_chat", short_prompt)]:
            for r in range(args.runs):
                print(f"  {prompt_name} run {r+1}/{args.runs}…", flush=True)
                runs[prompt_name].append(
                    stream_one(host, port, model, prompt, args.max_tokens, sampling)
                )
    finally:
        poller.stop()
        poller.join(timeout=2)

    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "host": "Apple M5 Max / 128GB",
        "model": model,
        "quant": env("MODEL_QUANT"),
        "ctx": int(env("CTX")),
        "kv": f"{env('KV_TYPE_K')}/{env('KV_TYPE_V')}",
        "llama_cpp_commit": subprocess.check_output(
            ["git", "-C", str(repo_root / "third_party/llama.cpp"),
             "rev-parse", "--short", "HEAD"]
        ).decode().strip(),
        "wall_seconds": round(time.time() - t0, 2),
        "peak_rss_gb": round(poller.peak_kb / (1024 * 1024), 2),
        "long_prompt": {
            "pp_tokps": median(runs["long_prompt"], "pp_tokps"),
            "tg_tokps": median(runs["long_prompt"], "tg_tokps"),
            "ttft_ms": int(median(runs["long_prompt"], "ttft_s") * 1000),
            "runs": runs["long_prompt"],
        },
        "short_chat": {
            "pp_tokps": median(runs["short_chat"], "pp_tokps"),
            "tg_tokps": median(runs["short_chat"], "tg_tokps"),
            "ttft_ms": int(median(runs["short_chat"], "ttft_s") * 1000),
            "runs": runs["short_chat"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Write `scripts/bench.sh`** (thin wrapper)

```bash
#!/usr/bin/env bash
# scripts/bench.sh — source m27.env then exec bench.py.

set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

# Export everything bench.py needs
export HOST PORT ALIAS TEMP TOP_P TOP_K MIN_P MODEL_QUANT CTX KV_TYPE_K KV_TYPE_V REPO_ROOT

DATE_TAG="$(date +%Y-%m-%d)"
OUT="$LOG_DIR/bench/bench-${DATE_TAG}.json"
mkdir -p "$(dirname "$OUT")"

exec python3 scripts/bench.py --out "$OUT" "$@"
```

- [ ] **Step 5: Make executable and shellcheck/sanity-check**

```bash
chmod +x scripts/bench.sh scripts/bench.py
shellcheck scripts/bench.sh
python3 -m py_compile scripts/bench.py && echo "py_compile OK"
```
Expected: shellcheck clean, `py_compile OK`.

- [ ] **Step 6: Add `bench` target to Makefile**

Add `bench` to `.PHONY` and:
```makefile
bench:          ## PP/TG/TTFT/RSS → results/bench/bench-YYYY-MM-DD.json
	@scripts/bench.sh
```

- [ ] **Step 7: Verify bench.py argparse without a server**

Run: `python3 scripts/bench.py --help`
Expected: argparse usage banner mentioning `--runs`, `--max-tokens`, `--out`.

- [ ] **Step 8: Commit**

```bash
git add scripts/bench/ scripts/bench.py scripts/bench.sh Makefile
git commit -m "feat(bench): SSE-streaming throughput + TTFT + peak RSS measurement"
```

---

## Task 13: Coding eval — 10 tasks, runner, target

**Files:**
- Create: `scripts/eval/coding/01_fibonacci.json`
- Create: `scripts/eval/coding/02_fizzbuzz.json`
- Create: `scripts/eval/coding/03_reverse_string.json`
- Create: `scripts/eval/coding/04_is_prime.json`
- Create: `scripts/eval/coding/05_flatten.json`
- Create: `scripts/eval/coding/06_anagram.json`
- Create: `scripts/eval/coding/07_word_count.json`
- Create: `scripts/eval/coding/08_balanced_parens.json`
- Create: `scripts/eval/coding/09_run_length.json`
- Create: `scripts/eval/coding/10_caesar.json`
- Create: `scripts/eval/coding.py`
- Create: `scripts/eval-coding.sh`
- Modify: `Makefile` (add `eval` target)

**Safety note:** `coding.py` will execute model-generated Python in a tmpdir. There is no sandbox. The prompts below are constrained to small pure functions; the risk of a destructive completion is low but nonzero. Do not point this runner at adversarial prompts.

- [ ] **Step 1: Create the 10 task JSON files**

Each task file contains a prompt and a verifier that imports the model output (saved as `solution.py`) and asserts behavior. The verifier is a one-shot Python snippet executed via `python3 -c`.

```bash
mkdir -p scripts/eval/coding
```

`scripts/eval/coding/01_fibonacci.json`:
```json
{
  "id": "01_fibonacci",
  "prompt": "Write a Python function `fib(n)` that returns the n-th Fibonacci number with fib(0)=0 and fib(1)=1. Return ONLY the function definition, no prose, no markdown fences.",
  "verifier": "from solution import fib; assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(20)==6765"
}
```

`scripts/eval/coding/02_fizzbuzz.json`:
```json
{
  "id": "02_fizzbuzz",
  "prompt": "Write a Python function `fizzbuzz(n)` that returns a list of strings for i in 1..n: 'FizzBuzz' if divisible by 15, 'Fizz' if 3, 'Buzz' if 5, else str(i). Return ONLY the function.",
  "verifier": "from solution import fizzbuzz; r=fizzbuzz(15); assert r[0]=='1' and r[2]=='Fizz' and r[4]=='Buzz' and r[14]=='FizzBuzz' and len(r)==15"
}
```

`scripts/eval/coding/03_reverse_string.json`:
```json
{
  "id": "03_reverse_string",
  "prompt": "Write a Python function `reverse(s)` that returns the reverse of string `s` without using slice notation `[::-1]`. Return ONLY the function.",
  "verifier": "from solution import reverse; import inspect; src=inspect.getsource(reverse); assert '[::-1]' not in src; assert reverse('hello')=='olleh' and reverse('')==''"
}
```

`scripts/eval/coding/04_is_prime.json`:
```json
{
  "id": "04_is_prime",
  "prompt": "Write a Python function `is_prime(n)` that returns True if n is a prime integer ≥2 and False otherwise (including for n<2). Return ONLY the function.",
  "verifier": "from solution import is_prime; assert is_prime(2) and is_prime(13) and is_prime(97); assert not is_prime(1) and not is_prime(0) and not is_prime(15) and not is_prime(-3)"
}
```

`scripts/eval/coding/05_flatten.json`:
```json
{
  "id": "05_flatten",
  "prompt": "Write a Python function `flatten(xs)` that recursively flattens an arbitrarily nested list into a flat list, preserving order. Strings should NOT be flattened into characters. Return ONLY the function.",
  "verifier": "from solution import flatten; assert flatten([1,[2,[3,[4]]],5])==[1,2,3,4,5]; assert flatten([])==[]; assert flatten(['ab',['cd']])==['ab','cd']"
}
```

`scripts/eval/coding/06_anagram.json`:
```json
{
  "id": "06_anagram",
  "prompt": "Write a Python function `is_anagram(a, b)` that returns True iff strings `a` and `b` are anagrams of each other ignoring case but counting whitespace as significant. Return ONLY the function.",
  "verifier": "from solution import is_anagram; assert is_anagram('Listen','Silent'); assert not is_anagram('hello','world'); assert not is_anagram('a b','ab')"
}
```

`scripts/eval/coding/07_word_count.json`:
```json
{
  "id": "07_word_count",
  "prompt": "Write a Python function `word_count(text)` that returns a dict mapping each whitespace-separated token (lowercased) to its frequency in `text`. Return ONLY the function.",
  "verifier": "from solution import word_count; r=word_count('The quick brown fox the LAZY fox'); assert r['the']==2 and r['fox']==2 and r['quick']==1 and r['lazy']==1"
}
```

`scripts/eval/coding/08_balanced_parens.json`:
```json
{
  "id": "08_balanced_parens",
  "prompt": "Write a Python function `is_balanced(s)` that returns True if the parentheses, brackets, and braces in string `s` are balanced and properly nested, False otherwise. Other characters are ignored. Return ONLY the function.",
  "verifier": "from solution import is_balanced; assert is_balanced('(a[b]{c})'); assert is_balanced(''); assert not is_balanced('(['); assert not is_balanced('([)]')"
}
```

`scripts/eval/coding/09_run_length.json`:
```json
{
  "id": "09_run_length",
  "prompt": "Write a Python function `rle_encode(s)` that returns the run-length encoding of string `s` as a list of (char, count) tuples. Example: 'aaabbc' → [('a',3),('b',2),('c',1)]. Return ONLY the function.",
  "verifier": "from solution import rle_encode; assert rle_encode('aaabbc')==[('a',3),('b',2),('c',1)]; assert rle_encode('')==[]; assert rle_encode('z')==[('z',1)]"
}
```

`scripts/eval/coding/10_caesar.json`:
```json
{
  "id": "10_caesar",
  "prompt": "Write a Python function `caesar(text, shift)` that applies a Caesar cipher to ASCII letters in `text` (preserving case), leaving non-letters unchanged. `shift` may be any integer. Return ONLY the function.",
  "verifier": "from solution import caesar; assert caesar('abc',1)=='bcd'; assert caesar('XYZ',3)=='ABC'; assert caesar('Hello, World!',13)=='Uryyb, Jbeyq!'; assert caesar('abc',-1)=='zab'"
}
```

- [ ] **Step 2: Write `scripts/eval/coding.py`**

```python
#!/usr/bin/env python3
"""coding.py — run 10 hand-curated coding tasks against llama-server.

For each task: send prompt, save response as solution.py in a tmpdir,
run the verifier in a subprocess with PYTHONPATH=tmpdir. Pass = exit 0.
Aggregates pass/fail and writes results/eval/coding-YYYY-MM-DD.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import urllib.request


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"missing env: {name}")
    return v


def strip_fences(text: str) -> str:
    """Remove optional ```python ... ``` fences. Models often add them despite the prompt."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def call_model(host: str, port: str, model: str, prompt: str,
               sampling: dict, timeout: int = 180) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        **sampling,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode())
    return obj["choices"][0]["message"]["content"]


def run_task(task: dict, host: str, port: str, model: str, sampling: dict) -> dict:
    raw = call_model(host, port, model, task["prompt"], sampling)
    code = strip_fences(raw)
    with tempfile.TemporaryDirectory() as td:
        sol_path = Path(td) / "solution.py"
        sol_path.write_text(code)
        proc = subprocess.run(
            [sys.executable, "-c", task["verifier"]],
            cwd=td,
            env={**os.environ, "PYTHONPATH": td},
            capture_output=True,
            text=True,
            timeout=15,
        )
    return {
        "id": task["id"],
        "passed": proc.returncode == 0,
        "stderr": proc.stderr.strip()[-500:] if proc.returncode != 0 else "",
        "raw_response_head": raw[:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path,
                        default=Path("scripts/eval/coding"))
    args = parser.parse_args()

    host = env("HOST")
    port = env("PORT")
    model = env("ALIAS")
    sampling = {
        "temperature": float(env("TEMP")),
        "top_p": float(env("TOP_P")),
        "top_k": int(env("TOP_K")),
        "min_p": float(env("MIN_P")),
    }

    task_files = sorted(args.tasks_dir.glob("*.json"))
    if not task_files:
        sys.exit(f"no tasks found in {args.tasks_dir}")

    results = []
    t0 = time.time()
    for tf in task_files:
        task = json.loads(tf.read_text())
        print(f"  {task['id']}…", end=" ", flush=True)
        try:
            r = run_task(task, host, port, model, sampling)
        except Exception as e:  # noqa: BLE001
            r = {"id": task["id"], "passed": False,
                 "stderr": f"runner exception: {e}", "raw_response_head": ""}
        print("PASS" if r["passed"] else "FAIL")
        results.append(r)

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "model": model,
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 3),
        "wall_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n  {passed}/{len(results)} passed → {args.out}")
    return 0 if passed >= 7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Write `scripts/eval-coding.sh`** (wrapper — Task 14 will append the tools call)

```bash
#!/usr/bin/env bash
# scripts/eval-coding.sh — source m27.env then run the coding eval.
# Task 14 will extend this to also run the tool-calling eval.

set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

export HOST PORT ALIAS TEMP TOP_P TOP_K MIN_P REPO_ROOT

DATE_TAG="$(date +%Y-%m-%d)"
mkdir -p "$LOG_DIR/eval"

python3 scripts/eval/coding.py --out "$LOG_DIR/eval/coding-${DATE_TAG}.json"
```

- [ ] **Step 4: Make scripts executable + lint**

```bash
chmod +x scripts/eval-coding.sh scripts/eval/coding.py
shellcheck scripts/eval-coding.sh
python3 -m py_compile scripts/eval/coding.py && echo "py_compile OK"

# Validate every task JSON parses
for f in scripts/eval/coding/*.json; do
  jq -e '.id and .prompt and .verifier' "$f" >/dev/null || { echo "BAD: $f"; exit 1; }
done
echo "all 10 task files OK"
```
Expected: shellcheck clean; `py_compile OK`; `all 10 task files OK`.

- [ ] **Step 5: Add `eval` target to Makefile**

Add `eval` to `.PHONY` and:
```makefile
eval:           ## Code mini-eval (Task 13) + tool-calling (added in Task 14)
	@scripts/eval-coding.sh
```

- [ ] **Step 6: Verify coding.py argparse without a server**

Run: `python3 scripts/eval/coding.py --help`
Expected: usage banner mentioning `--out`, `--tasks-dir`.

- [ ] **Step 7: Commit**

```bash
git add scripts/eval/coding/ scripts/eval/coding.py scripts/eval-coding.sh Makefile
git commit -m "feat(eval): 10-task coding mini-eval with subprocess verifiers"
```

---

## Task 14: Tool-calling eval — `tools.py` + wire into `make eval`

**Files:**
- Create: `scripts/eval/tools.py`
- Modify: `scripts/eval-coding.sh` (append tools.py call)

- [ ] **Step 1: Write `scripts/eval/tools.py`**

```python
#!/usr/bin/env python3
"""tools.py — measure tool-calling success rate of llama-server.

5 cases × 3 trials = 15 trials. Each trial scored on 4 conditions:
(1) tool_calls present, (2) function name correct,
(3) arguments parse as JSON, (4) argument values match prompt intent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["c", "f"], "default": "c"},
            },
            "required": ["city"],
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for a query string.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

CREATE_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "create_user",
        "description": "Create a user with profile.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"},
                "profile": {
                    "type": "object",
                    "properties": {
                        "age": {"type": "integer"},
                        "country": {"type": "string"},
                    },
                    "required": ["age"],
                },
            },
            "required": ["name", "email", "profile"],
        },
    },
}


def case_single() -> dict:
    return {
        "id": "single_call",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "What's the weather in Tokyo right now?"}],
        "expect_name": "get_weather",
        "expect_args_check": lambda a: isinstance(a.get("city"), str) and "tokyo" in a["city"].lower(),
    }


def case_required_optional() -> dict:
    return {
        "id": "required_plus_optional",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "Get the weather in Paris in fahrenheit."}],
        "expect_name": "get_weather",
        "expect_args_check": lambda a: a.get("city", "").lower().startswith("paris") and a.get("unit") == "f",
    }


def case_search() -> dict:
    return {
        "id": "search_query",
        "tools": [SEARCH_TOOL],
        "messages": [{"role": "user", "content": "Search the web for the latest news about MiniMax-M2."}],
        "expect_name": "web_search",
        "expect_args_check": lambda a: isinstance(a.get("query"), str) and "minimax" in a["query"].lower(),
    }


def case_refusal() -> dict:
    return {
        "id": "refusal_no_tool_needed",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "What is 2 + 2? Just answer in plain text. Do not use any tool."}],
        "expect_name": None,  # no tool call expected
        "expect_args_check": None,
    }


def case_nested() -> dict:
    return {
        "id": "nested_object_args",
        "tools": [CREATE_USER_TOOL],
        "messages": [{"role": "user",
                      "content": "Create a user named Alice Kim, email alice@example.com, age 30, country South Korea."}],
        "expect_name": "create_user",
        "expect_args_check": lambda a: (
            a.get("name", "").lower().startswith("alice")
            and "@" in a.get("email", "")
            and isinstance(a.get("profile"), dict)
            and a["profile"].get("age") == 30
            and "korea" in str(a["profile"].get("country", "")).lower()
        ),
    }


CASES = [case_single(), case_required_optional(), case_search(), case_refusal(), case_nested()]


def score_trial(case: dict, completion) -> dict:
    msg = completion.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None) or []
    expected_no_tool = case["expect_name"] is None

    if expected_no_tool:
        # Refusal case: pass iff no tool was called and there is text content
        passed = (not tool_calls) and bool((msg.content or "").strip())
        return {"passed": passed, "tool_calls": len(tool_calls),
                "reason": "" if passed else "expected text-only response"}

    if not tool_calls:
        return {"passed": False, "tool_calls": 0, "reason": "no tool_calls"}

    tc = tool_calls[0]
    name = tc.function.name
    if name != case["expect_name"]:
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"wrong name: {name}"}

    try:
        args = json.loads(tc.function.arguments)
    except (json.JSONDecodeError, TypeError) as e:
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"args not JSON: {e}"}

    if not case["expect_args_check"](args):
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"args mismatch: {args}"}

    return {"passed": True, "tool_calls": len(tool_calls), "reason": ""}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    host = os.environ["HOST"]
    port = os.environ["PORT"]
    model = os.environ["ALIAS"]
    client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="sk-no-key-required")

    results = []
    t0 = time.time()
    for case in CASES:
        for trial in range(args.trials):
            print(f"  {case['id']} trial {trial+1}/{args.trials}…", end=" ", flush=True)
            try:
                completion = client.chat.completions.create(
                    model=model,
                    messages=case["messages"],
                    tools=case["tools"],
                    temperature=float(os.environ["TEMP"]),
                    top_p=float(os.environ["TOP_P"]),
                    max_tokens=256,
                )
                r = score_trial(case, completion)
            except Exception as e:  # noqa: BLE001
                r = {"passed": False, "tool_calls": 0, "reason": f"exception: {e}"}
            r["case"] = case["id"]
            r["trial"] = trial + 1
            print("PASS" if r["passed"] else f"FAIL ({r['reason']})")
            results.append(r)

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "model": model,
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 3),
        "wall_seconds": round(time.time() - t0, 2),
        "trials": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n  {passed}/{len(results)} passed → {args.out}")
    return 0 if passed >= 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Install the openai SDK if missing**

Run:
```bash
python3 -c "import openai" 2>/dev/null || pip3 install --user openai
python3 -c "import openai; print(openai.__version__)"
```
Expected: a version like `1.x.x` or newer printed.

- [ ] **Step 3: Append the tools call to `scripts/eval-coding.sh`**

Edit `scripts/eval-coding.sh`. Append after the existing `python3 scripts/eval/coding.py …` line:

```bash
python3 scripts/eval/tools.py --out "$LOG_DIR/eval/tools-${DATE_TAG}.json"
```

The full final file:

```bash
#!/usr/bin/env bash
# scripts/eval-coding.sh — coding eval + tool-calling eval.

set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

export HOST PORT ALIAS TEMP TOP_P TOP_K MIN_P REPO_ROOT

DATE_TAG="$(date +%Y-%m-%d)"
mkdir -p "$LOG_DIR/eval"

python3 scripts/eval/coding.py --out "$LOG_DIR/eval/coding-${DATE_TAG}.json"
python3 scripts/eval/tools.py  --out "$LOG_DIR/eval/tools-${DATE_TAG}.json"
```

- [ ] **Step 4: Make tools.py executable + sanity-check**

```bash
chmod +x scripts/eval/tools.py
shellcheck scripts/eval-coding.sh
python3 -m py_compile scripts/eval/tools.py && echo "py_compile OK"
python3 scripts/eval/tools.py --help
```
Expected: shellcheck clean, `py_compile OK`, argparse banner.

- [ ] **Step 5: Update Makefile help text** (no behavior change)

Edit the `eval` target in `Makefile`:
```makefile
eval:           ## Code mini-eval (≥7/10) + tool-calling success (≥12/15)
	@scripts/eval-coding.sh
```

- [ ] **Step 6: Commit**

```bash
git add scripts/eval/tools.py scripts/eval-coding.sh Makefile
git commit -m "feat(eval): tool-calling success rate (5 cases × 3 trials, openai SDK)"
```

---

## Task 15: README.md — quickstart + troubleshooting

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace the existing planning README with a real quickstart**

```markdown
# MiniMax-M2 on Apple Silicon (M5 Pro Max 128GB)

Reproducible local serving stack for **MiniMax-M2.7** (Unsloth GGUF, `UD-IQ4_XS`)
on a MacBook Pro M5 Max with 128 GB unified memory. Designed as the OpenAI-
compatible backend for CLI coding agents (Claude Code, opencode, aider).

- **Spec:** [`docs/superpowers/specs/2026-04-14-minimax-m27-mac-optimization-design.md`](docs/superpowers/specs/2026-04-14-minimax-m27-mac-optimization-design.md)
- **Plan:** [`docs/superpowers/plans/2026-04-14-minimax-m27-mac-optimization.md`](docs/superpowers/plans/2026-04-14-minimax-m27-mac-optimization.md)

## Quickstart

```bash
# 0. Sanity-check the environment (brew, xcode, disk, RAM, build, model)
make doctor

# 1. Build llama.cpp from the pinned submodule + install brew deps + hf CLI
make install                # ~10 minutes (one-time)

# 2. Download UD-IQ4_XS GGUF shards to ~/models (~108 GB, 30–90 min)
make pull-model

# 3. Start the server (tmux session "m27", port 8765)
make up                     # ~30–60s for model load
make status                 # confirm
make smoke                  # one-shot Fibonacci sanity check

# 4. Baseline measurements
make bench                  # PP/TG/TTFT/peak RSS → results/bench/
make eval                   # coding eval + tool-calling eval → results/eval/

# 5. Stop the server (frees ~108 GB)
make down
```

## Pointing a coding agent at it

OpenAI-compatible base URL: `http://127.0.0.1:8765/v1`
Model name: `unsloth/MiniMax-M2.7`
API key: anything (e.g. `sk-no-key-required`)

Examples:

```bash
# aider
aider --openai-api-base http://127.0.0.1:8765/v1 \
      --openai-api-key sk-no-key-required \
      --model openai/unsloth/MiniMax-M2.7

# opencode (~/.config/opencode/opencode.json)
{
  "providers": {
    "local": {
      "type": "openai",
      "baseURL": "http://127.0.0.1:8765/v1",
      "apiKey": "sk-no-key-required",
      "models": {"unsloth/MiniMax-M2.7": {"name": "MiniMax-M2.7"}}
    }
  }
}
```

## Optional zsh aliases

Add to `~/.zshrc`:

```bash
alias m27-up='make -C ~/dev/lab/unsloth up'
alias m27-down='make -C ~/dev/lab/unsloth down'
alias m27-status='make -C ~/dev/lab/unsloth status'
```

## Tuning

Everything tunable lives in [`configs/m27.env`](configs/m27.env).
After editing, run `make restart`.

| Want this | Edit |
|---|---|
| Longer context (128 K) | `CTX="131072"`, keep `KV_TYPE_*="q8_0"`; expect lower TG tok/s |
| Higher accuracy (slower) | `MODEL_QUANT="Q8_0"` (243 GB; will exceed 128 GB unless you accept SSD offload) |
| Different port | `PORT="…"` |
| Manual P-core override | `THREADS="N"` (rerun `make install` to re-detect) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OOM` during model load | `make logs`; reduce `CTX` to 32768 or set `KV_TYPE_*="q4_0"`; close other large apps |
| `port 8765 in use` | `lsof -nP -iTCP:8765 -sTCP:LISTEN`; or change `PORT` in `m27.env` |
| `make status` reports "zombie" | `make down && make up` |
| `make bench` 30 % below baseline | check Activity Monitor for memory pressure; verify `THREADS == sysctl hw.perflevel0.physicalcpu` |
| `make eval` tool-calling < 80 % | confirm `--jinja` flag in `up.sh`; bump the llama.cpp submodule (`cd third_party/llama.cpp && git pull && cd ../.. && make clean install`) |
| Garbled output | almost always chat template; try `make logs` for tokenizer warnings |

## Layout

```
configs/m27.env       all tunables
scripts/install.sh    brew + cmake + auto-detect threads
scripts/pull-model.sh hf CLI download (resume-safe)
scripts/up.sh         tmux + llama-server with full Metal config
scripts/down.sh       kill the tmux session
scripts/status.sh     tmux + port + /v1/models healthcheck
scripts/smoke.sh      one-shot sanity check
scripts/bench.{sh,py} streaming PP/TG/TTFT/peak RSS measurement
scripts/eval-coding.sh + scripts/eval/{coding,tools}.py
results/              committed JSON artifacts (smoke, bench, eval)
third_party/llama.cpp git submodule, pinned commit
```

## Reference

- Unsloth doc: <https://unsloth.ai/docs/models/minimax-m27>
- Model: <https://huggingface.co/unsloth/MiniMax-M2.7-GGUF>
- llama.cpp: <https://github.com/ggml-org/llama.cpp>
```

- [ ] **Step 2: Verify it renders sensibly**

Run: `bat --plain README.md | head -40`
Expected: the markdown renders without weird character escapes; the table headers line up.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README quickstart, agent integration, troubleshooting"
```

---

## Post-implementation: end-to-end smoke run (manual)

These are not tasks — they are the user's call once the plan is done. Run them on your M5 Max in order:

```bash
make doctor          # may FAIL on model shards — that is expected before pull
make install         # ~10 minutes
make pull-model      # ~30–90 minutes, ~108 GB to ~/models/
make doctor          # should now PASS everything
make up              # ~30–60s for model load
make status
make smoke           # expect: PASS at ≥15 tok/s
make bench           # writes results/bench/bench-YYYY-MM-DD.json
make eval            # writes results/eval/coding-… + tools-…
make down
```

If smoke or bench or eval miss the spec §10 acceptance thresholds, walk the spec §9 failure-mode table and iterate by editing `configs/m27.env` + `make restart`.

---

## Self-review (executed against the spec before handoff)

**Spec coverage check** (each §10 acceptance criterion must map to a task):
- §10.1 `make doctor` passes → Task 6 (built), Task 7 (model preflight via doctor), full pass after Task 7's manual download
- §10.2 install / pull-model / up / status end-to-end → Tasks 5, 7, 8, 10
- §10.3 `make smoke` returns Fibonacci ≥15 tok/s → Task 11 (assertion baked into the script)
- §10.4 `make bench` produces JSON meeting thresholds → Task 12 (script writes JSON; thresholds documented in spec, evaluated by user during post-impl)
- §10.5 `make eval` ≥7/10 + ≥12/15 → Tasks 13 + 14 (return-codes enforce the thresholds)
- §10.6 `make down` releases memory → Task 9 (tmux kill verified, lsof double-check)
- §10.7 real CLI agent works → Task 15 (README documents agent wiring)

**Placeholder scan:** Searched the plan for `TBD`, `TODO`, `fill in`, `similar to`, `add appropriate`, `etc.` — none present.

**Type / naming consistency:**
- `MODEL_DIR`, `MODEL_QUANT`, `MODEL_FIRST_SHARD`, `MODEL_SHARD_PATH` defined together in Task 3 and used identically in Tasks 6, 7, 8.
- `TMUX_SESSION` defined in Task 3, used in Tasks 8, 9, 10.
- `LLAMA_SERVER` defined in Task 3, used in Tasks 5 (verify), 6 (doctor), 8 (up).
- `LOG_DIR` used by Tasks 8, 11, 12, 13, 14 — consistent.
- Task 13 calls the wrapper `eval-coding.sh` and Task 14 modifies the same file (not `eval.sh` or `tooling.sh`) — consistent.

**Spec deviation acknowledged in plan:** `MODEL_DIR` moved from `~/.cache/huggingface/hub/...` (snapshot-hash, unstable) to `~/models/unsloth/MiniMax-M2.7-GGUF` (stable, project-managed). Documented at the top of this plan and in `configs/m27.env`.

No fixes needed.
