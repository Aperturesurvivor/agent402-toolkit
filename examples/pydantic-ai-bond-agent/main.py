"""A PydanticAI agent buys Agent402 Bond v2 jobs over MCP on a local Surfpool fork.

Scene 1 (`no-deliver`): the seller breaks its promise; the agent gets its deposit plus the seller bond back.
Scene 2 (delivered): the agent verifies the result against the on-chain output hash, accepts, and closes the deal.

The model chooses every tool call. Each scene's prompt states only the goal. The harness:
  * starts the pay-mcp server from the config that `demo.ts --serve` prints (adds only X402_BOND_CONFIRM_ABOVE_USD=3),
  * refuses any RPC or seller that is not on 127.0.0.1 / localhost / ::1,
  * guards tool arguments (seller URL, deals opened in this scene, at most one bond_v2_start per scene),
  * moves the fork clock with POST /fork/advance between the two turns of scene 1 (allowed by issue #26),
  * reads the buyer's USDC on the fork and asserts -0.2 / +0.7 (scene 1) and -2.5 (scene 2); exit code 1 on mismatch.

It never opens the throwaway key file; the buyer address comes from the `wallet_status` tool.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import ipaddress
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')

import httpx
from fastmcp.client.transports import StdioTransport
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

USDC_MINT = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v'
AGENT_TOOLS = ('wallet_status', 'bond_v2_quote', 'bond_v2_start', 'bond_v2_result', 'bond_v2_accept', 'bond_v2_settle')
STATE_CHANGING = ('bond_v2_start', 'bond_v2_accept', 'bond_v2_settle')
TOL = 0.000_001

DEFAULT_BASE_URL = 'http://127.0.0.1:11434/v1'  # Ollama's OpenAI-compatible endpoint
DEFAULT_MODEL = 'qwen3:8b'


class SceneReport(BaseModel):
    """What the agent reports at the end of a scene."""

    deal: str = Field(description='The Bond v2 deal address returned by bond_v2_start.')
    usdc_before: float = Field(description='Buyer USDC from your FIRST wallet_status call in this task, made before bond_v2_start (not a later call).')
    usdc_after: float = Field(description='Buyer USDC from your LAST wallet_status call, made after the last bond_v2_settle.')
    delivered: bool = Field(description='True only if bond_v2_result returned "verified".')
    accepted: bool = Field(description='True only if bond_v2_accept returned "accepted".')
    summary: str = Field(description='One or two sentences: what happened and where the money went.')


INSTRUCTIONS = """\
You are a buyer agent with a Solana USDC wallet. You buy jobs from sellers through Agent402 Bond v2 tools.
Rules:
- Read your balances with wallet_status (balances.USDC). Report numbers exactly as the tools return them.
- The balance "before" is the one you read before bond_v2_start; the balance "after" is the one you read after the last bond_v2_settle.
- Use only the seller URL and job input you are given. Open at most one deal per task.
- Pay the seller (bond_v2_accept) only for work that bond_v2_result returned as "verified".
- If the seller did not deliver, do not accept. bond_v2_settle returns your deposit and the seller's bond to you
  once time has decided the outcome.
- When a deal is finished, bond_v2_settle claims what each side is owed and closes the deal.
- If a tool refuses because of time, do not call it again: report and stop.
- Never call a tool that changed money (bond_v2_start, bond_v2_accept, a successful bond_v2_settle) twice for the same step.
"""


# ---------------------------------------------------------------- guards and fork helpers

def is_local(url: str) -> bool:
    host = urlparse(url).hostname or ''
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def find_config(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = sorted(glob.glob(os.path.join(tempfile.gettempdir(), 'bond-v2-demo-*', 'mcp-config.json')), key=os.path.getmtime)
    if not found:
        sys.exit('No mcp-config.json found. Start `npx tsx packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve` first, '
                 'or pass --config <path it printed>.')
    return found[-1]


class Fork:
    """Read-only RPC reads on the local fork (refuses any non-local RPC)."""

    def __init__(self, rpc: str):
        if not is_local(rpc):
            sys.exit(f'refusing non-local RPC {rpc!r}: this example only runs against a local fork')
        self.rpc = rpc
        self.http = httpx.AsyncClient(timeout=30)

        self.token_accounts: dict[str, list[str]] = {}

    async def call(self, method: str, params: list[Any], tries: int = 4) -> Any:
        # Surfpool may forward a read to mainnet and fail on a network hiccup; reads are retried, nothing is ever sent
        for attempt in range(tries):
            try:
                r = await self.http.post(self.rpc, json={'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params})
                r.raise_for_status()
                body = r.json()
                if 'error' not in body:
                    return body['result']
                err: Exception = RuntimeError(f'{method}: {body["error"]}')
            except httpx.HTTPError as e:
                err = e
            if attempt + 1 < tries:
                await asyncio.sleep(1 + 2 * attempt)
        raise err

    async def usdc(self, owner: str) -> float:
        # Find the owner's USDC token accounts once, then read their balances directly (served by the fork itself)
        if owner not in self.token_accounts:
            res = await self.call('getTokenAccountsByOwner', [owner, {'mint': USDC_MINT}, {'encoding': 'jsonParsed', 'commitment': 'confirmed'}])
            self.token_accounts[owner] = [a['pubkey'] for a in res['value']]
        total = 0.0
        for account in self.token_accounts[owner]:
            res = await self.call('getTokenAccountBalance', [account, {'commitment': 'confirmed'}])
            total += float(res['value']['uiAmountString'])
        return total

    async def account_exists(self, address: str) -> bool:
        res = await self.call('getAccountInfo', [address, {'encoding': 'base64', 'commitment': 'confirmed'}])
        return res['value'] is not None


MIN_CONTEXT = 12_288  # the tool schemas plus a few wallet_status results need more than Ollama's 4096 default


async def check_ollama_context(base_url: str, model_name: str) -> None:
    """On Ollama, refuse to run with a small context window: Ollama silently drops the start of the conversation."""
    root = base_url.rstrip('/').removesuffix('/v1')
    async with httpx.AsyncClient(timeout=300) as http:
        try:
            if (await http.get(f'{root}/api/version')).status_code != 200:
                return  # not Ollama
        except httpx.HTTPError:
            return
        await http.post(f'{base_url.rstrip("/")}/chat/completions', json={  # load the model the same way the agent will
            'model': model_name, 'max_tokens': 1, 'reasoning_effort': 'none', 'messages': [{'role': 'user', 'content': 'hi'}]})
        loaded = [m for m in (await http.get(f'{root}/api/ps')).json().get('models', []) if m.get('name') == model_name]
    ctx = loaded[0].get('context_length') if loaded else None
    print(f'ollama context window for {model_name}: {ctx}', flush=True)
    if ctx is not None and ctx < MIN_CONTEXT:
        sys.exit(f'Ollama runs {model_name} with a {ctx}-token context; it would cut the start of the conversation. '
                 f'Restart it with OLLAMA_CONTEXT_LENGTH=16384 ollama serve (see README).')


# ---------------------------------------------------------------- tool-call log and guards

@dataclass
class Scene:
    name: str
    seller: str
    fork: Fork
    buyer: str
    deals: list[str] = field(default_factory=list)
    calls: list[tuple[str, dict[str, Any], str, Any]] = field(default_factory=list)  # (tool, args, status, result)
    usdc_after_open: float | None = None
    settle_refused: bool = False  # set when the program refused bond_v2_settle; cleared when the fork clock moves


def as_obj(result: Any) -> Any:
    if isinstance(result, str):
        try:
            return json.loads(result)
        except ValueError:
            return result
    return result


def show(obj: Any) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj, default=str)


def make_hook(get_scene):
    async def hook(ctx: RunContext[Any], call_tool: CallToolFunc, name: str, args: dict[str, Any]) -> Any:
        scene: Scene = get_scene()
        print(f'  [agent -> {name}] {json.dumps(args)}', flush=True)
        # Argument guards (not an order fence: any of the offered tools may be called at any time)
        problem = None
        if 'url' in args and args['url'].rstrip('/') != scene.seller:
            problem = f'refused by harness: only the demo seller {scene.seller} is allowed'
        elif 'deal' in args and args['deal'] not in scene.deals:
            problem = f'refused by harness: unknown deal; use the deal returned by bond_v2_start in this task ({scene.deals or "none yet"})'
        elif name == 'bond_v2_start' and scene.deals:
            problem = f'refused by harness: a deal was already opened in this task ({scene.deals[0]}); it is not opened twice'
        elif name == 'bond_v2_settle' and scene.settle_refused:
            problem = ('refused by harness: bond_v2_settle was already refused for this deal and the clock has not moved since; '
                       'calling it again gives the same answer. Stop and report what happened.')
        if problem:
            print(f'  [harness] {problem}', flush=True)
            scene.calls.append((name, args, 'guard', problem))
            return {'result': 'refused_by_harness', 'reason': problem}
        try:
            result = as_obj(await call_tool(name, args))
            status = 'ok'
        except Exception as e:  # the tool answered isError (e.g. settle refused before the deadline)
            result, status = str(e), 'error'
            print(f'  [tool error <- {name}] {result}', flush=True)
            scene.calls.append((name, args, status, result))
            if name == 'bond_v2_settle' and '"refused"' in result:
                scene.settle_refused = True
            raise
        print(f'  [tool <- {name}] {show(result)}', flush=True)
        scene.calls.append((name, args, status, result))
        if name == 'bond_v2_start' and isinstance(result, dict) and result.get('result') == 'opened':
            scene.deals.append(result['deal'])
            scene.usdc_after_open = await scene.fork.usdc(scene.buyer)
            print(f'  [harness] fork read after open: buyer {scene.usdc_after_open:.6g} USDC', flush=True)
        return result

    return hook


# ---------------------------------------------------------------- checks

class Checks:
    def __init__(self):
        self.failed = 0

    def __call__(self, ok: bool, text: str) -> None:
        print(f'{"ok  " if ok else "FAIL"} {text}', flush=True)
        if not ok:
            self.failed += 1


def near(a: float | None, b: float) -> bool:
    return a is not None and abs(a - b) < TOL


def check_report(check: Checks, scene: Scene, report: SceneReport, before: float, after: float, delivered: bool) -> None:
    check(report.deal == (scene.deals[0] if scene.deals else None), f'agent reports the deal it opened ({report.deal})')
    check(near(report.usdc_before, before), f'agent reports USDC before = {report.usdc_before} (fork: {before:.6g})')
    check(near(report.usdc_after, after), f'agent reports USDC after = {report.usdc_after} (fork: {after:.6g})')
    check(report.delivered is delivered and report.accepted is delivered,
          f'agent reports delivered={report.delivered}, accepted={report.accepted} (expected {delivered})')


def called(scene: Scene, name: str, status: str | None = None, result: str | None = None) -> bool:
    for tool, _args, st, res in scene.calls:
        if tool != name or (status and st != status):
            continue
        if result is None or (isinstance(res, dict) and res.get('result') == result):
            return True
    return False


# ---------------------------------------------------------------- scenes

async def run_no_deliver(agent: Agent, scene: Scene, check: Checks) -> None:
    print('\n== scene 1: the seller does not deliver (job input "no-deliver")', flush=True)
    before = await scene.fork.usdc(scene.buyer)
    print(f'  [harness] fork read before: buyer {before:.6g} USDC', flush=True)
    goal = (f'Buy one job from the seller at {scene.seller} with the job input "no-deliver". Check your USDC balance first. '
            'After opening the deal, check whether the work was delivered. If it was not delivered, try to get your money back now.')
    print(f'  [prompt] {goal}', flush=True)
    t0 = time.monotonic()
    turn1 = await agent.run(goal)
    print(f'  [agent says] {turn1.output}  ({time.monotonic() - t0:.0f}s)', flush=True)
    check(bool(scene.deals), 'agent opened a deal with bond_v2_start')
    if not scene.deals:
        return
    deal = scene.deals[0]
    check(near(scene.usdc_after_open, before - 0.2), f'after open: buyer {before:.6g} -> {scene.usdc_after_open:.6g} USDC (-0.2 deposit locked)')
    early = called(scene, 'bond_v2_settle', 'error')
    if not early:  # the model went straight to waiting: show the program's refusal once, from the harness
        print('  [harness] the agent did not try an early settle; the harness tries it once to show the refusal', flush=True)
        try:
            print(f'  [harness <- bond_v2_settle] {show(await scene.toolset.direct_call_tool("bond_v2_settle", {"deal": deal}))}', flush=True)  # type: ignore[attr-defined]
        except Exception as e:
            print(f'  [harness <- bond_v2_settle] error: {e}', flush=True)
            early = True
    check(early, 'bond_v2_settle refused before deliver_by + grace')
    check(await scene.fork.account_exists(deal), 'deal account still open before the deadline')

    async with httpx.AsyncClient(timeout=60) as http:
        adv = (await http.post(f'{scene.seller}/fork/advance', json={'deal': deal})).json()
    scene.settle_refused = False
    print(f'  [harness] POST /fork/advance -> {json.dumps(adv)}  (on mainnet: a real wait of about 65 minutes)', flush=True)

    goal2 = ('Time has passed: the fork clock is now past deliver_by + grace for your deal. '
             'Get your money back now, then report your USDC balance before the deal and now.')
    print(f'  [prompt] {goal2}', flush=True)
    t0 = time.monotonic()
    turn2 = await agent.run(goal2, message_history=turn1.all_messages(), output_type=SceneReport)
    report = turn2.output
    print(f'  [agent report] {report.model_dump_json()}  ({time.monotonic() - t0:.0f}s)', flush=True)
    after = await scene.fork.usdc(scene.buyer)
    print(f'  [harness] fork read after: buyer {after:.6g} USDC', flush=True)
    check(called(scene, 'bond_v2_settle', 'ok', 'done'), 'agent settled with bond_v2_settle after the deadline: result "done"')
    check(not called(scene, 'bond_v2_accept', 'ok'), 'agent did not accept (nothing was delivered)')
    check(near(after - scene.usdc_after_open, 0.7) if scene.usdc_after_open is not None else False,
          f'settle: buyer +{after - (scene.usdc_after_open or 0):.6g} USDC (deposit 0.2 + seller bond 0.5 = +0.7)')
    check(near(after - before, 0.5), f'net: buyer {after - before:+.6g} USDC (expected +0.5; the 2.5 price is never charged)')
    check(not await scene.fork.account_exists(deal), 'deal account closed')
    check_report(check, scene, report, before, after, delivered=False)


async def run_delivered(agent: Agent, scene: Scene, check: Checks) -> None:
    print('\n== scene 2: the seller delivers (job input "hello from pydantic-ai")', flush=True)
    before = await scene.fork.usdc(scene.buyer)
    print(f'  [harness] fork read before: buyer {before:.6g} USDC', flush=True)
    goal = (f'Buy one job from the seller at {scene.seller} with the job input "hello from pydantic-ai". Check your USDC balance first. '
            'Get the work, pay for it only if it is verified, and finish the deal so nothing stays locked. '
            'Report your USDC balance before the deal and at the end.')
    print(f'  [prompt] {goal}', flush=True)
    t0 = time.monotonic()
    run = await agent.run(goal, output_type=SceneReport)
    report = run.output
    print(f'  [agent report] {report.model_dump_json()}  ({time.monotonic() - t0:.0f}s)', flush=True)
    after = await scene.fork.usdc(scene.buyer)
    print(f'  [harness] fork read after: buyer {after:.6g} USDC', flush=True)
    check(bool(scene.deals), 'agent opened a deal with bond_v2_start')
    if not scene.deals:
        return
    deal = scene.deals[0]
    check(near(scene.usdc_after_open, before - 0.2), f'after open: buyer {before:.6g} -> {scene.usdc_after_open} USDC (-0.2 deposit locked)')
    check(called(scene, 'bond_v2_result', 'ok', 'verified'), 'bond_v2_result: "verified" against the on-chain output hash')
    check(called(scene, 'bond_v2_accept', 'ok', 'accepted'), 'bond_v2_accept: "accepted" (balance 2.3 paid)')
    check(called(scene, 'bond_v2_settle', 'ok', 'done'), 'bond_v2_settle: "done" (claimed, deal closed)')
    check(near(after - before, -2.5), f'net: buyer {after - before:+.6g} USDC (expected -2.5)')
    check(not await scene.fork.account_exists(deal), 'deal account closed')
    check_report(check, scene, report, before, after, delivered=True)


# ---------------------------------------------------------------- main

async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', help='mcp-config.json printed by demo.ts --serve (default: newest in the temp folder)')
    ap.add_argument('--scene', choices=['no-deliver', 'delivered', 'both'], default='both')
    a = ap.parse_args()

    cfg_path = find_config(a.config)
    server = json.load(open(cfg_path))['mcpServers']['agent402-pay']
    env = dict(server['env'])
    # The only change to the printed env, allowed by issue #26 for MCP clients without elicitation (local fork only):
    env['X402_BOND_CONFIRM_ABOVE_USD'] = '3'
    fork = Fork(env['X402_RPC_URL'])
    seller = 'http://' + env['X402_ALLOWED_DOMAINS'].split(',')[0].strip()
    if not is_local(seller):
        sys.exit(f'refusing non-local seller {seller!r}')

    base_url = os.environ.get('OPENAI_BASE_URL', DEFAULT_BASE_URL)
    model_name = os.environ.get('MODEL', DEFAULT_MODEL)
    model = OpenAIChatModel(model_name, provider=OpenAIProvider(base_url=base_url, api_key=os.environ.get('OPENAI_API_KEY', 'ollama')))
    print(f'config {cfg_path}\nseller {seller} | rpc {fork.rpc} | model {model_name} at {base_url}', flush=True)
    await check_ollama_context(base_url, model_name)

    current: dict[str, Scene] = {}
    transport = StdioTransport(command=server['command'], args=server['args'], env={**os.environ, **env})
    toolset = MCPToolset(transport, id='agent402-pay', process_tool_call=make_hook(lambda: current['scene']),
                         tool_error_behavior='failed', max_retries=4,
                         init_timeout=120, read_timeout=300)  # npx tsx can take a while to start the server
    agent = Agent(model, instructions=INSTRUCTIONS, toolsets=[toolset.filtered(lambda _ctx, td: td.name in AGENT_TOOLS)],
                  model_settings={'temperature': 0.0, 'extra_body': {'reasoning_effort': os.environ.get('REASONING_EFFORT', 'none')}}, retries=4)

    check = Checks()
    async with toolset:
        tools = sorted(t.name for t in await toolset.client.list_tools())
        offered = [t for t in AGENT_TOOLS if t in tools]
        print(f'pay-mcp offers {len(tools)} tools; the agent gets {offered} in both scenes, in any order', flush=True)
        status = as_obj(await toolset.direct_call_tool('wallet_status', {}))
        buyer = status['address']
        print(f'buyer {buyer} (from wallet_status; the key file is never opened)', flush=True)
        for name, fn in (('no-deliver', run_no_deliver), ('delivered', run_delivered)):
            if a.scene not in (name, 'both'):
                continue
            scene = Scene(name, seller, fork, buyer)
            scene.toolset = toolset  # type: ignore[attr-defined]
            current['scene'] = scene
            try:
                await fn(agent, scene, check)
            except Exception as e:  # a scene is never replayed after a state-changing call succeeded
                check(False, f'scene {name} stopped: {type(e).__name__}: {e}')
    print(f'\n{"all checks passed" if not check.failed else f"{check.failed} check(s) failed"}', flush=True)
    return 1 if check.failed else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
