[🇬🇧 English](../en/TESTING.md) | 🇧🇷 Português

# TESTES & QUALITY GATES — Arc-Forge

Derivado de [QUALITY.md](../../QUALITY.md). A CI automatizada roda via [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml) em todo push e pull request para `main`.

## Gates

1. **Testes verdes.** `python -m pytest tests/ -m "not e2e" -q` e `cd rust-ui && cargo test` passam sem falhas e sem artefatos vazados (ex.: diretório `MagicMock/` na raiz).
2. **Sintaxe JS da Web UI limpa.** `node --check rust-ui/web/app.js` retorna código `0`.
3. **Bench sem regressão >5%.** Comparar `it/s` e VRAM pico contra a linha correspondente em [BENCHMARKS.md](BENCHMARKS.md) (mesma GPU + modelo + resolução + steps). Regressão >5% deve ser revertida ou justificada em [DECISIONS.md](DECISIONS.md).
4. **Zero warnings novos.** Startup limpo + geração sem warnings ou tracebacks novos.
5. **Docs atualizados.** Mudanças em comportamento, APIs HTTP/MCP ou arquitetura atualizam `README*`, `docs/pt-BR/*`, `docs/en/*`, `docs/MCP.md` e `STATE.md` no mesmo PR.
6. **Funcional em 8GB VRAM.** Cenário mínimo suportado: Arc A750/A580 (8GB). SDXL 1024×1024 deve completar sem OOM via isolamento de estágios e tiled VAE.

## Verificação Rápida

```bash
# 1. Testes Python (rodam sem GPU física)
python -m pytest tests/ -m "not e2e" -q

# 2. Testes e build release do Gateway Rust + Motor MCP
cd rust-ui && cargo test && cargo build --release

# 3. Checagem de sintaxe JS da Web UI
node --check rust-ui/web/app.js
```

## Regra de Ouro

Mudanças em `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py` ou `backend/openvino.py` exigem benchmark (Gate 3) + smoke test em hardware Intel Arc real antes de reivindicar validação em GPU. Mocks validam lógica de host, não throughput em silício.
