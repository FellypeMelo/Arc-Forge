# QUALITY GATES — Arc-Forge

Nenhum merge/entrega sem passar TODOS os gates. Exceções só documentadas explicitamente em [STATE.md](STATE.md).

## Gates

1. **Testes verdes.** `python -m pytest tests/ -m "not e2e" -q` e `cd rust-ui && cargo test` sem falhas. Testes XPU usam mocks e rodam sem GPU. Não deixar artefatos (ex.: `MagicMock/` na raiz).
2. **Sintaxe da Web UI limpa.** `node --check rust-ui/web/app.js` passa sem erros.
3. **Bench sem regressão >5%.** `it/s` e VRAM pico vs última linha de `docs/pt-BR/BENCHMARKS.md` no mesmo cenário (GPU + modelo + resolução + steps). Regrediu >5%: reverter ou justificar em `docs/pt-BR/DECISIONS.md`.
4. **Zero warnings novos.** Startup do Gateway Rust + worker Python + 1 geração limpa sem warnings ou tracebacks novos.
5. **Docs atualizados.** Mudou comportamento, rotas HTTP/MCP ou arquitetura → atualizar `docs/pt-BR/*`, `docs/en/*`, `docs/MCP.md` e `STATE.md` no mesmo changeset.
6. **Funcional em 8GB VRAM.** Cenário mínimo suportado: Arc A750/A580 (8GB). SDXL 1024×1024 deve completar sem OOM via isolamento de estágios e tiled VAE.

## Como verificar (rápido)

```bash
# 1. Testes Python (sem GPU)
python -m pytest tests/ -m "not e2e" -q

# 2. Testes e build do Gateway Rust + Motor MCP
cd rust-ui && cargo test && cargo build --release

# 3. Checagem de sintaxe da UI
node --check rust-ui/web/app.js
```

## Regra de ouro

Mudança em `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py` ou `backend/openvino.py` exige benchmark (gate 3) + smoke test em hardware Intel Arc real antes de ser considerada validada em GPU. Mock não substitui hardware físico.
