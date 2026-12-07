# Changelog

## v0.3.1 (2026-12-07)

### Fixes

- **engine:** give a lent LLM back when the job that lent it is killed (f424bf8)
- **skills:** use terminal's notify=true so a finished render is reported (f9c5b10)
- **engine:** tell an LLM on the Intel card from one on the NVIDIA render card (d72ec30)

## v0.3.0 (2026-11-20)

### Features

- **gpushare:** add a finish hook for presets (4d6fd1c)
- **vidgen:** let a machine replace the non-NVIDIA speed note (de89596)
- **imggen:** let a machine disable image models (e15d115)

### Fixes

- **engine:** give a lent LLM back only once the card is empty (7fceed9)
- **vidgen:** tell the user an LLM on another card keeps serving during a render (e973fb9)

## v0.2.0 (2026-11-04)

### Features

- **gpushare:** use both cards of a two-card machine (19618f5)

### Fixes

- **engine:** leave an LLM on another card alone (1608921)
- **vidgen:** take only saved files from ComfyUI's history (c8d3f9f)

## v0.1.0 (2026-11-02)

First release.
