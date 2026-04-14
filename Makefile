# MiniMax-M2.7 on Apple M5 Max — single source of truth.
# All targets delegate to scripts/*.sh; per-target docstrings are in `## ` comments.

SHELL := /bin/bash
REPO_ROOT := $(patsubst %/,%,$(abspath $(dir $(lastword $(MAKEFILE_LIST)))))
export REPO_ROOT

.PHONY: help clean install
.DEFAULT_GOAL := help

help:           ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

install:        ## brew deps + llama.cpp Metal build (idempotent)
	@scripts/install.sh

clean:          ## Remove llama.cpp build artifacts (model NOT touched)
	rm -rf third_party/llama.cpp/build
