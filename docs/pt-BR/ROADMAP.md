[🇬🇧 English](../en/ROADMAP.md) | 🇧🇷 Português

# ROADMAP — Arc-Forge (v2.2)

Derivado do [STATE.md](../../STATE.md).

## Entregas Concluídas (v2.0 → v2.2)

- **Arquitetura Independente Pure-XPU:** Runtime exclusivo Intel Arc XPU (`server.py` + `backend/`) integrado ao estúdio Rust/Axum Liquid Glass (`rust-ui/`).
- **Endpoint OpenAI (`/v1/images/generations`):** Implementado no worker Python.
- **Motor MCP Nativo em Rust:** Streamable HTTP (`POST /mcp`) e `--mcp-stdio` com 42 tools, 8 resources, 3 templates e 3 prompts ([MCP.md](../MCP.md)).
- **Civitai + HuggingFace Hub:** Busca compacta com `trained_words` e `sha256`, filtro `base_models`, `HF_TOKEN`/`CIVITAI_API_KEY` via ambiente, retomada HTTP `Range`, bloqueio de sobrescrita e cancelamento.
- **Fila Assíncrona + Presets + Segurança:** Fila FIFO compartilhada (`jobs.rs` + SSE `/api/v1/jobs/events`), presets salvos (`presets.rs`), sync ao vivo na Web UI e autenticação opcional via `--api-token`.

## Próximos Passos / Pendências

1. **Validação E2E em GPU Intel Arc física (B580 / 8GB):** executar `pytest tests/` no `venv` com PyTorch XPU e validar geração E2E (SDXL, Flux, Z-Image, MOSS-Image, Inpaint, Upscale Spandrel, 2K–4K tiled).
2. **Benchmarks atualizados:** preencher métricas em [BENCHMARKS.md](BENCHMARKS.md).
3. **OpenVINO `CACHE_DIR` & NNCF INT8:** validar cache de blob compilado e compressão de UNet no runtime atual.
4. **ControlNet / IP-Adapter na API v2.2:** expor condicionamento estrutural (canny/depth/pose/referência) em `schemas.py` e no motor MCP.
