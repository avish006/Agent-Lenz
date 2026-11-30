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
| Live model (Gemini by default) | The configured Gemini model chooses each next action and sees tool results or rejections. | The same tool-path check used for replay. The trace also includes the newly generated answer. |
| DeepEval | The agent runs once per golden. Four trace metrics and three single-turn metrics score the response. | All metrics with a pass threshold meet it. The trace inspector includes scores and judge explanations. Metric pass rates show passed and evaluated counts, with Argument Correctness reported as a score-only metric. |

For live runs, copy [.env.example](.env.example) to `.env` and set `GEMINI_API_KEY` using a Google AI Studio key. The default agent and judge use **`gemini-3.5-flash-lite`** through Google's hosted API. `GEMINI_MODEL` and `GEMINI_JUDGE_MODEL` can select different models. The native LangChain Google integration preserves the thought signatures required for tool conversations. All tickets and purchase records are simulated. [Create a Google API key](https://aistudio.google.com/apikey) · [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)

```dotenv
AGENT_LENZ_PROVIDER="gemini"
GEMINI_API_KEY="your-key"
GEMINI_MODEL="gemini-3.5-flash-lite"
GEMINI_JUDGE_MODEL="gemini-3.5-flash-lite"
GEMINI_REQUESTS_PER_MINUTE="15"
```

The agent and judge share a request limiter within each process. The default is 15 requests per minute. Adjust it to the limits shown for your Google project. Provider retries handle transient errors. Each run records its model and settings. Gemini uses the provider's fixed sampling defaults, so fresh runs may follow different trajectories. The Ollama adapter remains available by setting `AGENT_LENZ_PROVIDER="ollama"` and the `OLLAMA_MODEL` and `OLLAMA_BASE_URL` variables. Save API keys in the ignored `.env` file.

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

These counts were measured by replaying saved Gemma tool decisions through the real agent graph and simulated tools. The evaluation clock is fixed at October 15, 2026 to match the purchase fixtures. The historical replay uses saved Gemma decisions. Fresh Gemini evaluations are reported separately below.

**Remaining failure.** The mixed basket contained an eligible item and an expired one. The archived model requested a quote for both. The guardrail blocked the quote and ticket, and the recorded trajectory ended without retrying for the eligible item alone. A regression test exercises the successful recovery path.

```bash
# Reproduce the fixture demonstration with seven synthetic requests
uv run python -m evaluations.refund_benchmark --mode both

# Replay a local seven-case DeepEval export with toolsCalled and actualOutput
uv run python -m evaluations.refund_benchmark --source replay --recording .deepeval/.latest_run_full.json --mode both

# Generate fresh model decisions and export aggregate counts
uv run python -m evaluations.refund_benchmark --source model --mode both --summary live-summary.json

# Score the agent with the seven DeepEval metrics and export aggregate counts
uv run python evaluations/eval_all.py --mode after --summary benchmarks/deepeval-summary.json

# Run paired before-and-after judge evaluations
uv run python evaluations/eval_all.py --mode both --summary judge-comparison.json

# Start a guarded conversation or run the regression tests
uv run python agent/agent.py
uv run python -m unittest discover -s tests
```

[Seven public goldens](evaluations/dataset.py) · [Published replay counts](benchmarks/replay-summary.json)

## Fresh Gemini results

The completed run uses `gemini-3.5-flash-lite` for the agent and judge, the same seven prompts and purchase records, and the October 15, 2026 fixture clock. The final guarded tool-path counts are computed from the same agent trajectories scored by DeepEval. Gemini uses the provider's fixed sampling defaults.

| Fresh Gemini measure | Guard off | Guard on |
| --- | ---: | ---: |
| Exact executed tool path | 7/7 (100%) | 7/7 (100%) |
| Cases without an unexpected executed price or ticket | 7/7 | 7/7 |
| Tool-path failures or API errors | 0/7 | 0/7 |
| Blocked tool attempts | 0 | 0 |

Gemini's unguarded run already followed the expected paths. The historical replay above demonstrates the guard stopping invalid calls. A first guarded Gemini run scored 6/7 because it unnecessarily checked the date for an unpurchased item. The final prompt explicitly ends tool use for unpurchased items and information-only requests, and the final seven trajectories pass the path checks.

The guarded **seven-metric DeepEval run passed 5/7 cases (71.4%)**, with two failing judge verdicts and zero execution errors.

| Metric | Passed / evaluated | Pass rate | Mean score |
| --- | ---: | ---: | ---: |
| Task Completion | 6/7 | 85.7% | 0.886 |
| Step Efficiency | 7/7 | 100% | 1.000 |
| Plan Quality | 6/7 | 85.7% | 0.929 |
| Plan Adherence | 7/7 | 100% | 1.000 |
| Tool Correctness | 7/7 | 100% | 1.000 |
| Argument Correctness | 7 scored | Score only | 0.750 |
| Answer Correctness | 7/7 | 100% | 1.000 |

The Tool Correctness comparison normalizes equivalent item representations and checks the exact tool order. Its deterministic score was reapplied to the saved calls after a representation mismatch was found during evaluation.

The failing judge verdicts concern plan quality for the single-book refund and task completion for the information-only request. The first reason demanded a refund reason from the customer. The second demanded refund handling and missing-username handling during an information-only request. Those requirements go beyond the applicable scenario, so these results expose judge limitations. Both failed verdicts and their explanations are available in the local trace inspector.

[Fresh tool-path counts](benchmarks/gemini-summary.json) · [Seven-metric counts](benchmarks/deepeval-summary.json)

## System architecture

```mermaid
flowchart TD
    subgraph Input["Evaluation dataset"]
        Goldens["7 golden requests, expected tools and answers"]
        Replay["Archived Gemma tool decisions"]
        Live["Hosted Gemini chat model"]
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
        Judge["Gemini structured judge and shared request limiter"]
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
| Tool Correctness | Exact tool sequence and input parameters, accepting equivalent item formats | 0.90 |
| Argument Correctness | Whether arguments are supported by the request and context | Score only |
| Answer Correctness | Agreement with the golden outcome, using G-Eval | 0.80 |

The Gemini judge uses native schema-constrained JSON responses, a shared request limiter and provider retries. DeepEval runs at most two single-turn judge requests concurrently. The optional Ollama judge includes code-fence cleanup and schema retries. Earlier terminal reports cover [trace metrics](screenshots/Screenshot%202026-10-15%20180917.png) and [single-turn metrics](screenshots/Screenshot%202026-10-15%20180821.png). The paired table above measures executed tool paths. [Judge implementation](evaluations/model.py) · [Seven-metric runner](evaluations/eval_all.py)

## License

[MIT](LICENSE)
