[🇬🇧 English](../en/TESTING.md) | 🇧🇷 Português

# TESTES & QUALITY GATES — Arc-Forge

Este documento é derivado do [QUALITY.md](../../QUALITY.md), o checklist de quality gates do projeto (na raiz do repositório). O QUALITY.md é a versão autoritativa; este é o mesmo conteúdo reorganizado na árvore bilíngue de docs, com instruções de execução.

Nenhum merge/entrega sem passar TODOS os gates. Sem exceção silenciosa — exceção só documentada em [ROADMAP.md](ROADMAP.md) (que espelha o STATE.md).

**Nota de honestidade:** nenhum dos gates abaixo é verificado por máquina. Não existe pipeline de CI neste repositório — o Forge original deletou o diretório `.github/` inteiro (workflows, issue templates, PR template) em 2024, e este fork ainda não o restaurou. Todo gate é hoje auto-verificado por quem faz a mudança, manualmente, antes do merge.

## Gates

1. **Testes verdes.** `python -m pytest tests/ -x -q` sem falha. Testes XPU usam mocks — rodam sem GPU. Não deixar artefatos (ex.: diretório `MagicMock/` na raiz = mock mal configurado, corrigir o teste).
2. **Bench sem regressão >5%.** it/s e VRAM pico vs última linha de [BENCHMARKS.md](BENCHMARKS.md) no mesmo cenário (gpu+modelo+resolução+steps). Regrediu >5%: reverter ou justificar por escrito em [DECISIONS.md](DECISIONS.md).
3. **Zero warnings novos.** Log de startup + 1 geração limpa: nenhum warning/traceback novo vs baseline. Warnings pré-existentes documentados, não ampliados.
4. **Docs atualizados.** Mudou comportamento/interface/arquitetura → atualizar [ARCHITECTURE.md](ARCHITECTURE.md), [API.md](API.md) ou [DECISIONS.md](DECISIONS.md) no MESMO changeset.
5. **STATE.md atualizado.** Toda sessão de trabalho termina com STATE.md (raiz) refletindo estado real, backlog e bloqueios. (O [ROADMAP.md](ROADMAP.md) desta árvore de docs é uma reorganização periódica, não substitui manter o STATE.md em si atualizado.)
6. **Funcional em 8GB VRAM.** Cenário mínimo suportado: Arc A750/A580 (8GB). SDXL 1024x1024 com tiled VAE deve completar sem OOM em modo low-vram. Feature que só funciona em 12GB+ precisa fallback ou gate explícito.

## Como verificar (rápido)

```bash
# 1. Testes
python -m pytest tests/ -q

# 2. Lint JS (UI)
npm run lint

# 3. Geração smoke (manual, GPU real)
#    txt2img 512x512/20 steps SD1.5 + 1024x1024 SDXL tiled VAE
#    conferir: sem traceback, it/s anotado em docs/pt-BR/BENCHMARKS.md (e docs/en/BENCHMARKS.md)
```

## Regra de ouro

Mudança em `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py` ou `backend/openvino.py` = obrigatório bench (gate 2) + smoke em hardware real antes de considerar pronto. Mock não prova performance.
