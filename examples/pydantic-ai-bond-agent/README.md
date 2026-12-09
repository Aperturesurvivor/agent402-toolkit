# PydanticAI agent: buy a job with a seller bond, claim it when nothing arrives

A [PydanticAI](https://ai.pydantic.dev) agent uses the `@agent402-dev/pay-mcp` Bond v2 tools over stdio MCP on a local
Surfpool fork of Solana mainnet. It runs on a local model (Qwen3 8B through Ollama), so no API key or other secret is needed.

- **Scene 1, `no-deliver`:** the agent opens a deal and finds nothing delivered. It tries to settle early, and the program
  refuses. After the fork clock passes `deliver_by + grace`, the agent settles. It gets its 0.2 USDC deposit and the
  seller's 0.5 USDC bond back, so the buyer goes -0.2 at open, +0.7 at settle and +0.5 net.
- **Scene 2, delivered:** the agent checks the work against the on-chain output hash (`bond_v2_result`). Then it accepts
  (`bond_v2_accept`) and closes the deal (`bond_v2_settle`). The buyer is -2.5 net.

The model decides every tool call. Each scene's prompt gives only the goal (seller URL, job input, what to achieve). Both
scenes offer the same tools: `wallet_status`, `bond_v2_quote`, `bond_v2_start`, `bond_v2_result`, `bond_v2_accept`,
`bond_v2_settle`. There is no step order and no forced tool choice. At the end of each scene the agent returns a typed
report (deal, USDC before and after, delivered, accepted). The harness compares that report with the balances it reads
from the fork.

Nothing here touches mainnet or real funds. The demo makes throwaway wallets on the fork and deletes the throwaway key
when `--serve` stops. This example never opens the key file: the buyer address comes from `wallet_status`.

## You need

- Node.js 20 or newer, git
- [Surfpool](https://solana.com/docs/tools/surfpool/toolchain/getting-started) 1.7.0 (see the
  [bond-v2-demo README](../../packages/pay-mcp/examples/bond-v2-demo/README.md))
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11+ and the pinned packages from `uv.lock`)
- [Ollama](https://ollama.com) with a tool-calling model: `ollama pull qwen3:8b` (5.2 GB; it runs on a 16 GB Mac)

## Run

Use four terminals. Run the first three from the repository root.

1. Start the fork and leave it running:

   ```
   surfpool start --network mainnet --no-tui
   ```

2. Install the packages and start the demo seller. Leave it running:

   ```
   git clone https://github.com/agent402-dev/agent402-toolkit
   cd agent402-toolkit
   npm install
   npx tsx packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve
   ```

3. Start Ollama with a 16k context. The default 4096 is too small: Ollama would silently drop the start of the
   conversation, and the harness refuses to run with it. If the Ollama app is running, quit it first.

   ```
   OLLAMA_CONTEXT_LENGTH=16384 ollama serve
   ```

4. Run the agent (a fourth terminal):

   ```
   cd examples/pydantic-ai-bond-agent
   uv run main.py
   ```

`main.py` finds the newest `mcp-config.json` that `--serve` wrote in the temp folder. Use `--config <path>` to give the
path that `--serve` printed. Use `--scene no-deliver` or `--scene delivered` to run one scene only. Both scenes can use
one `--serve` session. A full run takes about 3 to 6 minutes on an M-series Mac.

The exit code is 0 only when every check passes. The script prints `all checks passed` at the end.

### Use another model

Any OpenAI-compatible endpoint with tool calling works:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 MODEL=qwen3-8b uv run main.py           # llama.cpp server
OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... MODEL=gpt-5-mini REASONING_EFFORT=low uv run main.py
```

`REASONING_EFFORT` defaults to `none`, which turns off Qwen3's thinking on Ollama. Thinking makes a scene about 5 times
slower and does not improve the calls.

If you use pip instead of uv: `pip install -r requirements.txt`, then `python main.py`.

## What the harness does, and what it does not do

| | |
|---|---|
| MCP server | It starts pay-mcp with the `command`, `args` and `env` that `--serve` printed. The only change is `X402_BOND_CONFIRM_ABOVE_USD=3`, as issue #26 and the demo README allow on the local fork, because PydanticAI's MCP client does not show elicitation forms. |
| Guards | It refuses an RPC or seller host that is not `127.0.0.1`, `localhost` or `::1`. Tool calls must use the demo seller URL and a deal that the agent opened in this scene. `bond_v2_start` runs at most once per scene, so a deal is never opened twice. A scene is never replayed after a state-changing call succeeded. |
| Clock | Between the two prompts of scene 1, it sends `POST /fork/advance` with the deal. On mainnet this is a real wait of about 65 minutes. |
| Early settle | If the model did not try `bond_v2_settle` before the clock moves, the harness calls it once to show the program's refusal. The log marks this with `[harness]`. |
| Checks | It reads the buyer's USDC on the fork (read-only RPC) before, right after `bond_v2_start`, and at the end. It checks -0.2 / +0.7 / +0.5 (scene 1) and -0.2 / -2.5 (scene 2). It checks that the deal account is closed, and that the agent's own report matches the fork. |
| Does not | It does not read the key file, sign anything, send to mainnet, or change any payment code, limit or rule. |

Each tool call and result is printed in full as `[agent -> tool]` / `[tool <- tool]`. Tool errors are passed back to the
model; for example, `not_delivered`, or `refused` before the deadline.

## Tested with

macOS 27 (Apple M4, 16 GB). Node 26.10.0, Python 3.15.2, uv 0.11.14, surfpool 1.7.0, Ollama 0.40.21 with `qwen3:8b`
(Q4_K_M, digest `500a1f067a9f`). Python packages: pydantic-ai-slim 2.79.0, mcp 2.3.0, fastmcp-slim 4.2.5,
openai 3.66.0, httpx 0.28.1 (all pinned in `uv.lock` and `requirements.txt`).
