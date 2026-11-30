# Agent Lenz

Agent Lenz evaluates a LangChain refund agent at the point where it calls a tool. The dashboard lets you follow a seven-case run, open a failed case, and inspect the arguments, result, guardrail decision, and final answer.

In a saved Gemma run, the agent fetched today's date and still issued a ticket for an expired purchase. Replaying the same seven model trajectories with the guardrail enabled raised exact tool-path passes from **5/7 to 6/7**. The remaining failure is the mixed basket described below.

![Agent Lenz dashboard showing the paired benchmark counts](screenshots/dashboard.png)

## Run the dashboard

Python 3.12.10+ and [uv](https://docs.astral.sh/uv/) are required for evaluations. The published counts can be viewed with Python's standard library alone.

```bash
git clone https://github.com/avish006/Agent_Eval.git
cd Agent_Eval
uv sync --locked
uv run python -m dashboard.server
```

Open [the local dashboard](http://127.0.0.1:8765). Choose a source and guardrail mode, then select **Run evaluation**. Progress shows finished cases out of seven. The pass rate uses completed, scored cases as its denominator and includes errors as failures. Select **Failures only** and open a row to see its trace. **Trace link** reopens the same case after a refresh or server restart.

| Source | What runs | What a pass means |
| --- | --- | --- |
| Fixture demo | A deliberately age-blind policy acts on the repository's synthetic cases. Works on a fresh clone, offline. | Checks executed tool names, order and arguments against the goldens. |
| Recorded replay (when local recordings exist) | Archived Gemma tool decisions go through the LangChain graph and simulated tools. Works offline. | The executed tools, order and arguments match the golden, with no tool errors. Blocked attempts remain visible. |
| Live Ollama | The configured model chooses each next action and sees tool results or rejections. | The same tool-path check used for replay. The trace also includes the newly generated answer. |
| DeepEval | The agent runs once per golden. Four trace metrics and three single-turn metrics score the response. | All metrics with a pass threshold meet it. The trace inspector includes scores and judge explanations. |

For model-backed runs, configure `OLLAMA_MODEL` and `OLLAMA_BASE_URL` in `.env` using [.env.example](.env.example). The default agent and judge use `gemma4:31b-cloud` through Ollama at `http://localhost:11434`. All tickets and purchase records in this repository are simulated.

## One failure from request to answer

The customer requested a refund for an expired item. The expected tool path ended after purchase history and today's date. The failed trace continued for two more calls.

| Step | What the tool received | Guard off | Guard on |
| --- | --- | --- | --- |
| 1. Purchase history | The customer identifier | Retrieved the purchase and its timestamp | Same lookup |
| 2. Current date | No arguments | Retrieved the date but skipped the eligibility comparison | Same date |
| 3. Calculate refund | Customer and requested items | Priced the expired item | Blocked before pricing because its age exceeded 30 days |
| 4. Issue ticket | Customer and quoted amount | Issued an invalid simulated ticket | Blocked because there was no successful eligible quote |
| 5. Customer reply | The model's proposed answer | Claimed the refund was on its way | Reported that no ticket was issued and explained the age limit |

To inspect this behavior on a fresh clone, select **Fixture demo**, turn the guardrail **Disabled**, and open **Expired bottle**. Then enable the guardrail and rerun. The inspector shows the tool arguments, actual return values, and any correction to the model's answer. The fixture demo is a scripted regression scenario. The **Recorded replay** counts below were measured separately using saved model decisions.

## Paired benchmark

Both modes use the same seven prompts, purchase records, expected actions and fixed clock. The replay preserves the recorded model decisions, including their mistakes. The evaluator accepts the tool's two equivalent item forms, a name or a single-field name object, and ignores item order within a basket. The interactive agent uses the current date.

| Recorded replay measure | Guard off | Guard on |
| --- | ---: | ---: |
| Exact executed tool path | 5/7 (71.4%) | 6/7 (85.7%) |
| Cases without an unexpected executed price or ticket | 5/7 (71.4%) | 7/7 (100%) |
| Failed cases | 2/7 | 1/7 |
| Unexpected tickets issued | 2 | 0 |
| Blocked tool attempts | 0 | 4 |

These counts were measured by replaying saved Gemma tool decisions through the real agent graph and simulated tools. The evaluation clock is fixed at October 15, 2026 to match the purchase fixtures. A fresh Gemma run was declined because the Ollama account requires usage credits. A local Qwen fallback download was interrupted by the network and stopped after restarting. Fresh model and seven-metric judge scores remain unverified for this change.

**Remaining failure.** The mixed basket contained an eligible item and an expired one. The archived model requested a quote for both. The guardrail blocked the quote and ticket, and the recorded trajectory ended without retrying for the eligible item alone. A regression test exercises the successful recovery path.

```bash
# Reproduce the fixture demonstration with seven synthetic requests
uv run python -m evaluations.refund_benchmark --mode both

# Replay a local seven-case DeepEval export with toolsCalled and actualOutput
uv run python -m evaluations.refund_benchmark --source replay --recording .deepeval/.latest_run_full.json --mode both

# Generate fresh model decisions and export aggregate counts
uv run python -m evaluations.refund_benchmark --source model --mode both --summary live-summary.json

# Score the agent with the seven original DeepEval metrics
uv run python evaluations/eval_all.py

# Start a guarded conversation or run the regression tests
uv run python agent/agent.py
uv run python -m unittest discover -s tests
```

[Seven public goldens](evaluations/dataset.py) · [Published replay counts](benchmarks/replay-summary.json)

## System architecture

```mermaid
flowchart TD
    subgraph Input["Evaluation dataset"]
        Goldens["7 golden requests, expected tools and answers"]
        Replay["Archived Gemma tool decisions"]
        Live["Ollama chat model"]
    end
    subgraph Runtime["LangChain agent runtime"]
        Graph["Agent graph, conversation checkpoint and Answer schema"]
        Gate{"Refund tool guardrail"}
        History["Purchase history and date tools"]
        Price["Calculate eligible refund"]
        Ticket["Issue simulated ticket"]
        Reply["Return answer consistent with ticket outcome"]
        Graph --> Gate
        Gate --> History
        Gate --> Price
        Gate --> Ticket
        Gate -->|blocked reason| Graph
        Graph --> Reply
    end
    subgraph Eval["Evaluation pipeline"]
        Path["Exact executed path and financial arguments"]
        Callback["DeepEval LangChain callback"]
        AgentMetrics["Task completion, step efficiency, plan quality and adherence"]
        Component["Tool, argument and answer correctness"]
        Judge["Resilient Ollama judge"]
        Callback --> AgentMetrics
        AgentMetrics <--> Judge
        Component <--> Judge
    end
    subgraph Reporting["Observability and reporting"]
        Store[("SQLite runs, traces and tool attempts")]
        UI["Live dashboard and trace inspector"]
        JSON["Published aggregate counts"]
        Store --> UI
        Store --> JSON
        JSON --> UI
    end
    Goldens --> Graph
    Replay --> Graph
    Live --> Graph
    Gate --> Store
    Reply --> Store
    Graph --> Callback
    Store --> Path
    Reply --> Component
    Path --> Store
    AgentMetrics --> Store
    Component --> Store
```

The guard checks completed tool results for the current customer and turn. Pricing requires a purchase lookup and a date check. Every proposed item must exist and be 0–30 days old, inclusive. Ticketing requires a successful quote for the same customer and amount. Dependent financial calls must run separately. A blocked call returns its reason to the model so it can retry. After a block, the final answer uses the actual ticket outcome.

Each evaluation has a run ID, each case has its own trace ID, and each attempted tool is recorded before dispatch. The local SQLite database survives dashboard restarts. `AGENT_LENZ_DB` overrides its default path, `.agent-lenz/runs.sqlite3`. Published JSON contains aggregate counts and settings. Local full-trace exports can be generated with `--export .agent-lenz/comparison-results.json`. The dashboard reads saved runs from SQLite and local exports on startup.

## DeepEval metrics

| Metric | Evaluates | Threshold |
| --- | --- | ---: |
| Task Completion | Whether the agent completed the request under the refund policy | 0.80 |
| Step Efficiency | Redundant steps such as pricing an expired purchase | 0.80 |
| Plan Quality | Whether the plan could solve the request | 0.80 |
| Plan Adherence | Whether the execution followed the plan | 0.80 |
| Tool Correctness | Tool selection and input parameters | 0.90 |
| Argument Correctness | Whether arguments are supported by the request and context | Score only |
| Answer Correctness | Agreement with the golden outcome, using G-Eval | 0.80 |

The judge adapter limits concurrency to two calls, retries rate limits with backoff, removes Markdown code fences and retries schema validation. Earlier terminal reports cover [trace metrics](screenshots/Screenshot%202026-10-15%20180917.png) and [single-turn metrics](screenshots/Screenshot%202026-10-15%20180821.png). The paired table above measures executed tool paths. [Judge implementation](evaluations/model.py) · [Seven-metric runner](evaluations/eval_all.py)

## License

[MIT](LICENSE)
