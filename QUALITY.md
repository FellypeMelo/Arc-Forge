# QUALITY GATES — Arc-Forge

Nenhum merge/entrega sem passar TODOS os gates. Sem exceção silenciosa — exceção só documentada em STATE.md.

## Gates

1. **Testes verdes.** `python -m pytest tests/ -x -q` sem falha. Testes XPU usam mocks — rodam sem GPU. Não deixar artefatos (ex.: diretório `MagicMock/` na raiz = mock mal configurado, corrigir o teste).
2. **Bench sem regressão >5%.** it/s e VRAM pico vs última linha de `docs/pt-BR/BENCHMARKS.md` no mesmo cenário (gpu+modelo+resolução+steps). Regrediu >5%: reverter ou justificar por escrito em `docs/pt-BR/DECISIONS.md`.
3. **Zero warnings novos.** Log de startup + 1 geração limpa: nenhum warning/traceback novo vs baseline. Warnings pré-existentes documentados, não ampliados.
4. **Docs atualizados.** Mudou comportamento/interface/arquitetura → atualizar `docs/pt-BR/ARCHITECTURE.md` (+ `docs/en/ARCHITECTURE.md`), `docs/pt-BR/API.md` (+ `docs/en/API.md`) ou `docs/pt-BR/DECISIONS.md` (+ `docs/en/DECISIONS.md`) no MESMO changeset.
5. **STATE.md atualizado.** Toda sessão de trabalho termina com STATE.md refletindo estado real, backlog e bloqueios.
6. **Funcional em 8GB VRAM.** Cenário mínimo suportado: Arc A750/A580 (8GB). SDXL 1024x1024 com tiled VAE deve completar sem OOM em modo low-vram. Feature que só funciona em 12GB+ precisa fallback ou gate explícito.

## Como verificar (rápido)

```bash
# 1. Testes
python -m pytest tests/ -q

# 2. Lint JS (UI)
npm run lint

# 3. Geração smoke (manual, GPU real)
#    txt2img 512x512/20 steps SD1.5 + 1024x1024 SDXL tiled VAE
#    conferir: sem traceback, it/s anotado em docs/pt-BR/BENCHMARKS.md
```

## Regra de ouro

Mudança em `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py` ou `backend/openvino.py` = obrigatório bench (gate 2) + smoke em hardware real antes de considerar pronto. Mock não prova performance.
