# Arc-Forge internal documentation / Documentação interna

This directory holds Arc-Forge's own internal engineering documentation, mirrored in two languages with the same filenames, structure, and section order in both trees.

Este diretório contém a documentação de engenharia própria do Arc-Forge, espelhada em dois idiomas, com os mesmos nomes de arquivo, estrutura e ordem de seções nas duas árvores.

## 🇬🇧 [docs/en/](en/)

| Doc | Content |
|---|---|
| [ARCHITECTURE.md](en/ARCHITECTURE.md) | System architecture, layers, and the txt2img data flow |
| [API.md](en/API.md) | CLI flags and the `/sdapi/v1/*` REST API reference |
| [BENCHMARKS.md](en/BENCHMARKS.md) | Benchmark methodology and the results log |
| [DECISIONS.md](en/DECISIONS.md) | ADR-001..ADR-011, plus pending decisions P-1..P-6 |
| [ROADMAP.md](en/ROADMAP.md) | Gap analysis, known issues, and prioritized backlog (derived from STATE.md) |
| [TESTING.md](en/TESTING.md) | Quality gates and how to run them locally (derived from QUALITY.md) |

## 🇧🇷 [docs/pt-BR/](pt-BR/)

| Doc | Conteúdo |
|---|---|
| [ARCHITECTURE.md](pt-BR/ARCHITECTURE.md) | Arquitetura do sistema, camadas e fluxo de dados do txt2img |
| [API.md](pt-BR/API.md) | Flags de CLI e referência da API REST `/sdapi/v1/*` |
| [BENCHMARKS.md](pt-BR/BENCHMARKS.md) | Metodologia de benchmark e log de resultados |
| [DECISIONS.md](pt-BR/DECISIONS.md) | ADR-001..ADR-011, mais decisões pendentes P-1..P-6 |
| [ROADMAP.md](pt-BR/ROADMAP.md) | Gap analysis, problemas conhecidos e backlog priorizado (derivado do STATE.md) |
| [TESTING.md](pt-BR/TESTING.md) | Quality gates e como rodá-los localmente (derivado do QUALITY.md) |

## Not mirrored here / Não espelhados aqui

Two living, dated engineering documents stay at the repository root, in pt-BR only, and are not duplicated into this tree — ROADMAP.md/TESTING.md above are periodic restatements of them, not replacements:

Dois documentos vivos e datados de engenharia continuam na raiz do repositório, só em pt-BR, e não são duplicados nesta árvore — os ROADMAP.md/TESTING.md acima são reorganizações periódicas deles, não substitutos:

- [STATE.md](../STATE.md) — current status, backlog, blockers / estado atual, backlog, bloqueios (pt-BR).
- [QUALITY.md](../QUALITY.md) — quality gates for every change / quality gates para toda mudança (pt-BR).
- [XPU_JOURNAL.md](../XPU_JOURNAL.md) — dated engineering-learning entries / entradas datadas de aprendizado de engenharia (English).
