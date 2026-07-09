# e2e-bench — bench de geração headless (SD1.5, Intel Arc XPU)

Doc caveman. Objetivo: medir **it/s** (iterações por segundo) e VRAM de geração
real, sem UI, de forma repetível. Preenche a lacuna "no headless generation
harness" do `STATE.md`.

Peças:

- `tests/e2e/bench_txt2img.py` — cliente standalone do bench. Bate na API REST,
  cronometra, tira mediana, escreve JSON.
- `tests/e2e/xpu_mem_probe.py` — helper de VRAM XPU (`torch.xpu.max_memory_allocated`).
- `tests/test_e2e_generation.py` — pytest de aceite (`@pytest.mark.e2e`). SKIPA
  sem XPU/checkpoint; senão sobe a API e ASSERTA it/s >= 4.0 (alvo 5.0).

---

## 1. Subir a API headless (porta 7861)

A API sobe com `--api --nowebui` (só API, sem Gradio). Porta padrão nesse modo =
**7861**. Args de XPU vêm do `webui-user.bat`
(`--skip-torch-cuda-test --pin-shared-memory --cuda-stream`).

Comando EXATO (rodar na raiz `G:/Programas/Arc-Forge`), capturando o stdout num
log pro cross-check de it/s:

```bat
venv\Scripts\python.exe launch.py --api --nowebui --port 7861 ^
  --ckpt "G:\Programas\Arc-Forge\models\Stable-diffusion\perfectdeliberate_v50A.safetensors" ^
  --skip-install --skip-torch-cuda-test --pin-shared-memory --cuda-stream ^
  > api_server.log 2>&1
```

Equivalente Git Bash / PowerShell (uma linha):

```bash
venv/Scripts/python.exe launch.py --api --nowebui --port 7861 \
  --ckpt "G:/Programas/Arc-Forge/models/Stable-diffusion/perfectdeliberate_v50A.safetensors" \
  --skip-install --skip-torch-cuda-test --pin-shared-memory --cuda-stream \
  2>&1 | tee api_server.log
```

Espera o log mostrar que a API subiu (rota `GET /sdapi/v1/samplers` responde
200). A **primeira** geração carrega checkpoint + faz warmup de kernels XPU —
por isso o bench descarta 1 warmup.

---

## 2. Rodar o bench

Cenário primário (SD1.5 512x512 / 20 passos), 1 warmup + 3 repeats, com
cross-check do it/s que o Forge imprime no `api_server.log`:

```bash
venv/Scripts/python.exe tests/e2e/bench_txt2img.py \
  --api-url http://127.0.0.1:7861 \
  --width 512 --height 512 --steps 20 \
  --repeats 3 --warmup 1 \
  --forge-log api_server.log \
  --out docs/bench-512x512x20.json
```

Prompt fixo `a photo of a cat, highly detailed`, sampler `Euler a`, cfg 7,
batch 1, seed 12345 (tudo travado pra runs comparáveis). O bench:

1. faz `POST /sdapi/v1/txt2img`;
2. descarta o warmup (absorve load + compile);
3. cronometra N repeats, calcula `it/s = steps / gen_time` por run e tira a
   **mediana**;
4. tenta VRAM peak via `GET /sdapi/v1/memory` (ver seção 4);
5. faz cross-check com o it/s do stdout do Forge (`--forge-log`);
6. escreve JSON `{gpu, scenarios:[{name,width,height,steps,its,gen_time_s,
   vram_peak_mb,repeats,source}]}`.

### Os 3 cenários da fase Run

| name         | W×H     | steps | papel               |
|--------------|---------|-------|---------------------|
| 512x512x20   | 512×512 | 20    | primário (aceite)   |
| 512x512x30   | 512×512 | 30    | escala de passos    |
| 768x768x20   | 768×768 | 20    | escala de resolução |

Basta repetir o comando trocando `--steps` / `--width` / `--height` / `--out`.

---

## 3. Teste de aceite (pytest)

```bash
venv/Scripts/python.exe -m pytest tests/test_e2e_generation.py -m e2e -s
```

- SKIPA se não houver XPU ou o checkpoint.
- Se houver: sobe a API sozinho (subprocess), roda 512x512/20 e ASSERTA
  `it/s >= 4.0` (alvo 5.0). Sem XPU o teste não roda — a suíte normal
  (`pytest -m "not e2e"`) segue verde.

Coleta sem rodar:

```bash
venv/Scripts/python.exe -m pytest tests/test_e2e_generation.py --collect-only
```

---

## 4. VRAM peak (nota XPU)

A rota `GET /sdapi/v1/memory` de fábrica só reporta pico de GPU sob a chave
`cuda`, **gated em `torch.cuda.is_available()`** — que é `False` no build
torch-XPU nativo. Então `vram_peak_mb` pode sair `null` no Arc até existir uma
rota de memória XPU-aware.

Pico real por processo no XPU: `tests/e2e/xpu_mem_probe.py`
(`torch.xpu.max_memory_allocated`). Só reflete o pico do processo onde roda —
útil quando instrumentado **dentro** do processo do servidor:

```python
from tests.e2e.xpu_mem_probe import reset_peak, read_peak_mb
reset_peak()          # antes da geração
# ... gera ...
peak_mb = read_peak_mb()
```

CLI (snapshot no mesmo venv):

```bash
venv/Scripts/python.exe tests/e2e/xpu_mem_probe.py
```
