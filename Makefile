# MiniMax-M2.7 on Apple M5 Max — single source of truth.
# All targets delegate to scripts/*.sh; per-target docstrings are in `## ` comments.

SHELL := /bin/bash
REPO_ROOT := $(patsubst %/,%,$(abspath $(dir $(lastword $(MAKEFILE_LIST)))))
export REPO_ROOT

.PHONY: help clean install doctor pull-model up down restart status logs smoke bench eval persist-iogpu
.DEFAULT_GOAL := help

help:           ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

install:        ## brew deps + llama.cpp Metal build (idempotent)
	@scripts/install.sh

pull-model:     ## Download UD-IQ4_XS GGUF shards (~108 GB, resume-safe)
	@scripts/pull-model.sh

doctor:         ## Preflight: brew, xcode, disk, RAM, build, model shards
	@scripts/doctor.sh

persist-iogpu:  ## Install LaunchDaemon that pins iogpu.wired_limit_mb at boot (sudo)
	@scripts/persist-iogpu.sh

up:             ## Start llama-server in tmux session "m27"
	@scripts/up.sh

down:           ## Kill the m27 tmux session
	@scripts/down.sh

restart: down up  ## down + up (use after editing configs/m27.env)

status:         ## Check tmux session + port + /v1/models
	@scripts/status.sh

logs:           ## Tail llama-server log (last 200 lines)
	@tail -n 200 $(REPO_ROOT)/results/llama-server.log 2>/dev/null || echo "no log yet — run 'make up' first"

smoke:          ## Short prompt → response + tok/s sanity check
	@scripts/smoke.sh

bench:          ## PP/TG/TTFT/RSS → results/bench/bench-YYYY-MM-DD.json
	@scripts/bench.sh

eval:           ## Code mini-eval (≥7/10) + tool-calling success (≥12/15)
	@scripts/eval-coding.sh

clean:          ## Remove llama.cpp build artifacts (model NOT touched)
	rm -rf third_party/llama.cpp/build
