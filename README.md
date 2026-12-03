# cot-validation

Tools for checking whether an LLM's chain-of-thought (CoT) reasoning actually supports
its answer. A reasoning model writes a CoT, a second model formalizes it into
first-order logic, and the result is checked with an LLM grounding judge plus
automated theorem provers (Vampire and E). Errors found by the checks can be fed back
to the model as repair instructions.

The repo contains three pipelines:

| Directory          | What it does                                                                                   |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| `main_pipeline/`   | CoT, then structured FOL, then verification and TPTP proving, with a repair loop. Math word problems (GSM8K, SVAMP). |
| `rule_pipeline/`   | The same loop for ProofWriter, where the CoT must reason only from the given facts and rules.  |
| `graph_pipeline/`  | Experimental. Turns a CoT into an editable inference graph and checks each step individually.  |

## Setup

Python 3.12 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai anthropic boto3 python-dotenv datasets requests graphviz
```

`visualize_trees.py` also needs the Graphviz system package (`brew install graphviz`
on macOS).

### Theorem provers

- **Vampire** is used for arithmetic checks and TPTP proving. It is looked up in this
  order: `$VAMPIRE_PATH`, `vampire` on `PATH`, then `tools/vampire`. `tools/` is
  gitignored, so download a binary for your platform from the
  [Vampire releases](https://github.com/vprover/vampire/releases) and put it there.
  If Vampire is missing, arithmetic is checked with exact Python fractions instead.
- **E** (`eprover`) is used for TPTP syntax checking and proving. The binary in `bin/`
  is a Linux x86-64 build for the cluster; on macOS install it with `brew install eprover`.

### API keys

Put keys in a `.env` file at the repo root (it is gitignored). Only the clients you use
need keys.

```bash
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
KIMI_API_KEY=...
KIMI_BASE_URL=...
BEDROCK_API_KEY=...          # or AWS_BEARER_TOKEN_BEDROCK / standard AWS credentials
```

## LLM clients

All pipelines take a client name, defined in `main_pipeline/clients.py`:

| Name                  | Backend                    | Default model (env var to override)              |
| --------------------- | -------------------------- | ------------------------------------------------ |
| `openai`              | OpenAI Responses API       | `gpt-5-nano`                                     |
| `claude`, `anthropic` | Anthropic Messages API     | `claude-opus-5-5` (`ANTHROPIC_MODEL`)            |
| `bedrock`             | Claude on Amazon Bedrock   | `anthropic.claude-sonnet-5-5` (`BEDROCK_MODEL`)  |
| `deepseek`            | DeepSeek                   | `deepseek-chat` (`DEEPSEEK_MODEL`)               |
| `kimi`                | Moonshot / Kimi            | `moonshot-v1-8k` (`KIMI_MODEL`)                  |
| `vllm`                | Local vLLM server          | `Qwen/Qwen2.5-1.5B-Instruct` (`VLLM_MODEL`, `VLLM_BASE_URL`) |
| `charmchat`           | CharmChat backend (tool-using agent) | backend settings (`CHARMCHAT_PROVIDER`, `CHARMCHAT_MODEL`, `CHARMCHAT_SERVERS`, `CHARMCHAT_API_BASE`) |

Every call records token usage and estimated USD cost; benchmark runs print a cost
summary at the end.

## Data

Datasets live in `data/` as `{"name": ..., "items": [{"id", "question", "answer"}, ...]}`.

- `data/dataset.json`: GSM8K test split (1,319 items)
- `data/math_word_problems.json`: SVAMP
- `data/proofwriter.json`: ProofWriter (items have `theory`, rules and a statement to label)

To regenerate them:

```bash
cd data
python load_data.py --gsm8k --split test -o dataset.json
python load_data.py --proofwriter --split test --limit 100 -o proofwriter.json
```

## Running

Run everything from the repo root with `PYTHONPATH=.` so the `main_pipeline` package
resolves.

### Main pipeline (single question)

```bash
PYTHONPATH=. python main_pipeline/main.py -q "Sam has 3 boxes of 12 pencils..." -o out/sam
PYTHONPATH=. python main_pipeline/main.py --plain -q "..."     # direct answer, no CoT/FOL
```

The steps are:

1. **CoT.** The reasoning client answers with a syllogism-style argument ending in
   `The answer is: X`.
2. **Structured FOL.** The verifier client converts the CoT into a fixed vocabulary
   (at most 5 predicates) and four labelled sections: `FACT-n`, `OP-n` (arithmetic using
   the built-in `Sum`/`Difference`/`Product`/`Quotient`), `RULE-n` and `INF-n`.
3. **Verification** (`verify.py`). An LLM judge checks that each fact is grounded in the
   question and each rule is plausible.
4. **Arithmetic** (`arithmetic.py`). Each `OP` line is compiled to TPTP-TFF over `$rat`
   and Vampire proves either the claim or its negation.
5. **TPTP** (`tptp.py`). The FOL is converted to TPTP and each inference is checked with
   E or Vampire.

If verification or arithmetic fails, the CoT is regenerated using the error report. If
the prover fails, only the FOL is repaired. This repeats up to `--max-retries` times
(default 5); if it never passes, the answer is reported as unverified.

### Benchmarks

```bash
# Accuracy of a plain prompt vs. the full repair pipeline
PYTHONPATH=. python main_pipeline/benchmark.py --dataset data/dataset.json \
    -n 20 --client openai --verifier-client openai

# Verify-only: no repair; measures how well verification flags wrong CoTs
PYTHONPATH=. python main_pipeline/verify_benchmark.py --dataset data/dataset.json \
    -n 20 --client openai --verifier claude [--skip-tptp]

# HTML report with derivation trees for a verify-only run
python visualize_trees.py benchmark_outputs/verify_run_<timestamp>
```

`benchmark.py` writes to `main_pipeline/benchmark_outputs/run_<timestamp>/` and
`verify_benchmark.py` to `benchmark_outputs/verify_run_<timestamp>/`. Each run folder
has `summary.json`, `results.json` and one subfolder per item with the question, CoT,
FOL, verification and prover reports. The verify-only summary reports a confusion
matrix: correct/incorrect answers against verified/flagged.

### CureBench with a CharmChat verifier

`main_pipeline/curebench_benchmark.py` runs the same pipeline on CureBench
(`data/curebench_valset_phase1.jsonl`, 459 multiple-choice drug-label questions). The
verifier is a [CharmChat](https://github.com/charm-bdf/charmchat) agent (`CharmChatClient`),
which can call MCP tools. `main_pipeline/curebench.py` supplies the CureBench prompts
(the CoT ends with `ANSWER: X`, and the FOL prompt has a drug-label example) and a
tool-backed fact/rule check:

- A fact is supported if the question states it, or a tool result confirms it.
- A rule is plausible if it is purely logical, or a tool result backs it.
- A verdict that relies on a tool counts only if CharmChat verified the agent's quoted
  excerpt against the real tool output (its `<provenance>` check). Otherwise it becomes
  `UNVERIFIED`, which is reported separately from `CONTRADICTED`. Both flag the item.

The report quotes the tool output, so in repair mode the reasoning model gets the evidence.

```bash
# In the charmchat repo: start the backend (port 3001) with the ToolUniverse MCP server configured
npm run dev:backend

# Verify-only confusion matrix (default), or the full repair loop with --mode repair
PYTHONPATH=. python main_pipeline/curebench_benchmark.py -n 20 --client openai \
    --provider anthropic --model claude-sonnet-4-6 --servers tooluniverse [--skip-tptp]
PYTHONPATH=. python main_pipeline/curebench_benchmark.py --mode repair -n 20 --max-retries 3
# DSPy-optimized FOL + TPTP prompts (CharmChat still does the tool-backed fact/rule check)
PYTHONPATH=. python main_pipeline/curebench_benchmark.py -n 20 --client openai \
    --servers tooluniverse \
    --program formal_dspy/runs/retraceqa_20261202_213333/program.json \
    --formal-client bedrock
```

`--program` accepts a math `FormalVerifier` or ReTraceQA `RetraceVerifier` `program.json`. Only
FOL extraction and TPTP conversion are replaced; the ReTraceQA `judge_lines` prompt is not used
on CureBench. `--formal-client` is the LLM that runs those prompts (default `bedrock`).

`--servers` lists the MCP servers the agent may use; all others are blocked. Each item
folder also gets `charmchat_calls.jsonl`, which holds every agent call with its tool calls,
tool results and provenance report. CharmChat does not report token usage, so these calls
show as unpriced in the cost summary.

### FOLIO: scoring the extracted FOL against gold FOL

`main_pipeline/folio_benchmark.py` runs the verify-only pipeline on FOLIO (v0.0 validation
split, 204 premises/conclusion problems, downloaded to `data/folio/` on first use). The
CoT answers True, False or Uncertain. `main_pipeline/folio.py` has the FOLIO prompts: one
predicate per property, compound ground premises allowed as facts, and a logic version of the
fact/rule check.

`main_pipeline/folio_score.py` then compares the extracted FOL with FOLIO's annotated FOL.
The checker model maps each extracted predicate and constant to a formula over the gold
symbols, by meaning only. Vampire then checks:

- **gold label**: whether the gold premises give the gold label. FOLIO v0.0 has annotation
  errors: Vampire reproduces 191 of 199 parseable items, and 5 items do not parse.
- **recall**: the gold premises that the extracted facts and rules entail.
- **soundness**: the extracted facts and rules that the gold premises entail. An unsupported
  one is a misreading, an invented rule such as a converse, or outside knowledge.
- **inference truth**: the extracted inferences that the gold premises entail. Case-split
  assumptions count as not entailed.
- **conclusion**: for a True or False answer, the last inference against the gold
  conclusion or its negation (equivalent, stronger, weaker or different).
- **label from FOL**: the label that the extracted facts and rules give the gold conclusion.

`main_pipeline/fol_logic.py` parses the pipeline's and FOLIO's Unicode FOL and prints TPTP.

```bash
PYTHONPATH=. python -m main_pipeline.folio_benchmark -n 20 --client openai --verifier bedrock
PYTHONPATH=. python -m main_pipeline.folio_benchmark --labels True False --skip-tptp
```

Each item folder has `gold_score.txt` (the symbol mapping and every check) and
`gold_score.json`. `summary.json` averages the scores over items whose gold FOL reproduces
its label, and separately over verified and flagged items.

### ReTraceQA: verifying human-annotated commonsense traces

`main_pipeline/retraceqa_benchmark.py` runs the verify-only pipeline on
[ReTraceQA](https://arxiv.org/abs/2510.09351): 2,419 reasoning traces from 1-8B models on CommonsenseQA,
OpenBookQA, QASC and StrategyQA (downloaded to `data/retraceqa/` on first use). Annotators marked the
first wrong paragraph of each trace (or none) and its error class: misinterpretation, hallucination or
reasoning. No CoT is generated; the pipeline formalizes the given trace. `main_pipeline/retraceqa.py` has
the prompts: world-knowledge claims become facts and rules, unstated assumptions are added as rules, and
every FOL line is tagged with its source paragraph. The fact/rule judge checks that facts read the
question correctly or are true of the world, and that rules are true general knowledge.

A trace counts as flagged if any check fails, and its predicted first error is the earliest paragraph
among the flagged lines. The summary reports detection precision and recall against the annotations,
recall by error class and on traces that reach the right answer despite the flaw, and the paper's
Table 3 metric (correct traces left unflagged, flawed traces localized to the exact paragraph, and their
harmonic mean).

```bash
# Held-out eval (default): traces never used in DSPy train/val/test, with the optimized prompts
PYTHONPATH=. python -m main_pipeline.retraceqa_benchmark --split held-out -n 200 --verifier bedrock
PYTHONPATH=. python -m main_pipeline.retraceqa_benchmark --split optimize-test --verifier bedrock
PYTHONPATH=. python -m main_pipeline.retraceqa_benchmark --baseline -n 50 --verifier bedrock
PYTHONPATH=. python -m main_pipeline.retraceqa_benchmark --subsets strategyqa --flawed-only -n 50
```

`--split held-out` (default) drops the 310 traces from the GEPA report; `--split optimize-test`
re-scores that run's 150-item test set. `--program` defaults to
`formal_dspy/runs/retraceqa_20261202_213333/program.json`; `--baseline` uses the hand-written
prompts instead. Sampling is balanced across subsets. On the cluster:
`sbatch --export=ALL,NUM_PROBLEMS=200 run_retraceqa_eval.slurm`.

To generate **new** CoTs on the same underlying questions (CommonsenseQA / OpenBookQA / QASC /
StrategyQA) and score the verifier against gold-answer correctness:

```bash
PYTHONPATH=. python -m main_pipeline.retraceqa_verify_benchmark -n 40 \
    --client openai --verifier bedrock
PYTHONPATH=. python -m main_pipeline.retraceqa_verify_benchmark -n 40 \
    --program formal_dspy/runs/retraceqa_20261202_213333/program.json
```

Sampling is balanced across subsets by default. Output goes to
`benchmark_outputs/retraceqa_verify_run_<timestamp>/`.

`formal_dspy/optimize_retraceqa.py` GEPA-optimizes three prompts against the annotations: FOL
extraction, the fact/rule judge and TPTP conversion (`formal_dspy/retraceqa_program.py`). A correct trace
scores 1 if it is not flagged. A flawed trace scores 1 if it is flagged at the annotated paragraph, 0.5 if
it is flagged at another paragraph, and 0 if it is not flagged. GEPA's feedback includes the annotated
paragraph, its text and the error class. The traces are split into three disjoint sets, each balanced
across subsets and between correct and flawed traces:

- **train** (`--train-size`, default 100): GEPA runs the prompts here and rewrites them from the feedback.
- **val** (`--val-size`, default 60): GEPA scores each candidate here and keeps the best one.
- **test** (`--test-size`, default 150): held out. The starting and optimized prompts are both scored here.
  The test set is taken first, so changing the other sizes does not change it.

```bash
python -m formal_dspy.optimize_retraceqa --auto light --num-threads 8
python -m formal_dspy.optimize_retraceqa --eval-only                       # starting prompts on test only
PYTHONPATH=. python -m main_pipeline.retraceqa_benchmark \
    --program formal_dspy/runs/retraceqa_<timestamp>/program.json         # use the optimized prompts
```

Runs go to `formal_dspy/runs/retraceqa_<timestamp>/`: `report.json` (splits, validation scores, and
starting vs. optimized test scores), `program.json` and the optimized instructions as text. On the
cluster, use `sbatch --export=ALL,TASK=retraceqa run_formal_optimize.slurm`.

### Optimizing the formal-verification prompts (DSPy)

`formal_dspy/` uses [DSPy](https://dspy.ai) GEPA to rewrite the two prompts that feed the
provers: FOL extraction (`STRUCTURED_FOL_TEMPLATE`) and FOL-to-TPTP conversion
(`TPTP_TEMPLATE`). The fact/rule judge and the graph pipeline are not touched. Training data
is every saved CoT in `benchmark_outputs/*_run_*/` with its correct/incorrect label, split by
question into train, dev and test. Requires `pip install dspy`.

```bash
python -m formal_dspy.optimize --verifier bedrock --reflection bedrock \
    --reflection-model anthropic.claude-opus-5-5 --auto light
python -m formal_dspy.optimize --eval-only                    # score the current prompts
PYTHONPATH=. python main_pipeline/verify_benchmark.py ... \
    --formal-program formal_dspy/runs/<run>/program.json      # use the optimized prompts
```

Each formalization is checked by the existing provers and scored:

| CoT answer | proved | refuted (an OP is wrong or an inference is not proved) | broken (syntax error, timeout, no inferences) |
| ---------- | ------ | ------------------------------------------------------ | --------------------------------------------- |
| correct    | 1      | 0                                                      | 0                                             |
| incorrect  | 0.5    | 1                                                      | 0                                             |

A number in a FACT or OP formula that is not in the question or the CoT scores 0, so the
optimizer cannot learn to correct or invent arithmetic. GEPA also receives the prover
reports as written feedback. Runs go to `formal_dspy/runs/formal_<timestamp>/`: `report.json`
(baseline and optimized test scores, splits, cost), `program.json`, and the optimized
instructions as text. On the cluster use `slurm_scripts/run_formal_optimize.slurm` (CPU only).

### ProofWriter pipeline

```bash
PYTHONPATH=. python rule_pipeline/rule_pipeline.py -f data/proofwriter.json -n 20 --client openai
```

Answers are True, False or Unknown. Facts must be grounded in the problem and rules in
the given ruleset, rather than in commonsense. Output goes to
`rule_pipeline/proofwriter_outputs/run_<timestamp>/`.

### Graph pipeline (experimental)

```bash
# Build a graph from an existing benchmark item (uses question.txt and cot.txt)
python -m graph_pipeline.run --item benchmark_outputs/verify_run_20261001_150731/item_0023

# From your own files
python -m graph_pipeline.run --question-file q.txt --cot-file cot.txt -o graph_outputs/mine

# Re-check and re-render a saved graph without any LLM calls
python -m graph_pipeline.run --graph graph_pipeline/examples/item_0023.json
```

The default client is `bedrock` (Claude Opus); change it with `--client`. LLM agents
edit a single graph in order:

1. **Structurer** turns the CoT into claims (facts, rules, closures) and inference steps.
2. **Classifier** records where each non-derived claim comes from (the problem, math,
   definitions, commonsense, a stipulation, and so on).
3. **Implicit** adds unstated assumptions the reasoning relies on.
4. An **encoder** fills in structured content so the graph can be compiled.

Every edit goes through `ops.apply_ops` and is logged. Each step is then checked
deterministically (`match.py`): its rule is unified with its premises, arithmetic is
evaluated with exact fractions, and a truth table decides entailment. Step statuses are
`matched`, `gap`, `arithmetic_mismatch` (the CoT's own arithmetic is wrong) or `unchecked`.

Finally (`prove.py`), each step is compiled to its own TFF problem (premises and warrant
as axioms, conclusion as the conjecture) and given to Vampire in portfolio mode. Each step
gets a prover status: `proved`, `not_proved`, `contradictory_premises`, `timeout`,
`unknown`, `error` or `skipped` (Vampire not found). The graph is `VERIFIED` only if every
step is proved. E is not used here because it does not support `$rat` arithmetic. Use
`--no-prover` to skip this check, or `--prover-timeout N` to change the per-step limit
(default 20 s). With arithmetic, Vampire rarely finds countermodels, so an invalid step
usually shows up as `timeout` rather than `not_proved`.

Outputs, written to `graph_outputs/<item>/` by default:

- `graph.json`: the graph
- `oplog.jsonl`: every edit
- `graph.tptp`: a TFF translation
- `prover_report.txt`: the verdict and each step's prover status
- `argument.txt`: the argument rendered back into English
- `graph.html`: an interactive view (loads Cytoscape from a CDN)

#### Graph benchmark

```bash
python -m graph_pipeline.benchmark --dataset data/dataset.json -n 20 \
    --client vllm --verifier bedrock [--start 0] [--prover-timeout 20]
```

For each item the reasoning client (`--client`) writes a CoT, the graph agents
(`--verifier`) build the graph, and Vampire proves each step. An answer is **verified**
only if every step is proved, no assumption is `unjustified` or unclassified, and a final
conclusion of the graph states the CoT's answer. Verified is compared with correct, as in
the verify-only benchmark. Output goes to `benchmark_outputs/graph_run_<timestamp>/`:
`summary.json`, `results.json` (rewritten after every item), `index.html` (one row per
item linking to its `graph.html`), and one folder per item with the usual graph outputs.

#### Graph pipeline on ReTraceQA

```bash
# Annotated SLM traces → graph verify; detection = flawed vs. not verified
PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark -n 20 --verifier bedrock
PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark --mode traces --flawed-only -n 50

# New CoTs on ReTraceQA questions → verified vs. answer-correct confusion matrix
PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark --mode questions -n 40 \
    --client openai --verifier bedrock --subsets strategyqa
```

Same verified definition as the math graph benchmark (steps proved, no unjustified
assumptions, final conclusion states the answer), with choice-letter / yes-no matching
for reaches-answer. Trace mode also reports ReTraceQA detection precision/recall by
error class. Output: `benchmark_outputs/graph_retraceqa_<mode>_<timestamp>/`.

The longer-term design (assumption tiers and costs, an agent
orchestrator) is described in `inference_graph_plan.txt`.

## Running on a Slurm cluster

`slurm_scripts/` has job scripts for the FASRC cluster. Submit them from inside
`slurm_scripts/` and override settings with environment variables:

```bash
cd slurm_scripts
sbatch --export=ALL,CLIENT=bedrock,VERIFIER=bedrock,NUM_PROBLEMS=50 run_verify_benchmark.slurm
sbatch --export=ALL,VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct run_verify_benchmark_vllm.slurm

# Graph benchmark: Qwen on vLLM writes the CoTs, Claude Opus on Bedrock builds the graphs
sbatch --export=ALL,NUM_PROBLEMS=50,VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct run_graph_benchmark_vllm.slurm

# FOLIO: Qwen on vLLM answers, Claude on Bedrock extracts FOL, Vampire scores it against gold FOL
sbatch --export=ALL,NUM_PROBLEMS=50 run_folio_benchmark_vllm.slurm
```

`run_folio_benchmark_vllm.slurm` also takes `START`, `LABELS` (e.g. `"True False"`),
`SKIP_TPTP`, `OUTPUT_DIR`, `VERIFIER_CLIENT`, `BEDROCK_MODEL` and `PROVER_TIMEOUT`, and
downloads Vampire the same way as the graph script.

`run_graph_benchmark_vllm.slurm` also takes `DATASET`, `START`, `OUTPUT_DIR`,
`VERIFIER_CLIENT` (default `bedrock`), `BEDROCK_MODEL`, `ANTHROPIC_MODEL` and
`PROVER_TIMEOUT`. On first run it downloads the Linux Vampire build into `tools/linux/`
(set `VAMPIRE_PATH` to use your own); if compute nodes have no internet, unzip
`vampire-Linux-X64.zip` from the Vampire releases there yourself.

The `*_vllm.slurm` scripts start a vLLM server on the allocated GPU, wait for it to
come up, use it as the reasoning client, and shut it down when the job exits. They
expect a conda environment named `vllm-inference`. The partition and account names
are cluster-specific, so edit them for your site. Logs go to `slurm_logs/`.

`run_curebench_charmchat.slurm` runs the CureBench pipeline on a CPU node. It clones and
installs CharmChat into `~/charmchat` on first use (needs `node`/`npm` and `uv`), starts
its backend with only the MCP servers in `CHARMCHAT_SERVERS` (default `tooluniverse`),
waits for them to connect, runs `curebench_benchmark.py`, and prints success rates with
`main_pipeline/curebench_report.py` (also written to `success_rates.json` in the run folder).

```bash
sbatch --account=amin_lab --export=ALL,NUM_PROBLEMS=20 run_curebench_charmchat.slurm
sbatch --account=amin_lab --export=ALL,MODE=repair,MAX_RETRIES=3 run_curebench_charmchat.slurm
sbatch --account=amin_lab --export=ALL,NUM_PROBLEMS=20,\
PROGRAM=../formal_dspy/runs/retraceqa_20261202_213333/program.json run_curebench_charmchat.slurm
```

It also takes `CLIENT`, `START`, `QUESTION_TYPES`, `SKIP_TPTP`, `PROGRAM`, `FORMAL_CLIENT`, `CHARMCHAT_PROVIDER`
(default `anthropic`), `CHARMCHAT_MODEL` (default `claude-sonnet-4-6`) and `NODE_MODULE`.

## Repository layout

```
main_pipeline/      CoT -> FOL -> verify -> TPTP pipeline, benchmarks, LLM clients
rule_pipeline/      ProofWriter variant of the main pipeline
graph_pipeline/     inference-graph builder, step matcher, TFF/English/HTML renderers
data/               datasets and the loader script
slurm_scripts/      cluster job scripts
visualize_trees.py  HTML derivation-tree report for verify-only runs
bin/                E prover binary (Linux)
benchmark_outputs/, graph_outputs/, proofwriter_outputs/   run outputs
```
