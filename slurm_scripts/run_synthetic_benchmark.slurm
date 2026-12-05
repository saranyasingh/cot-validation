#!/bin/bash
#SBATCH --job-name=cot-synthetic
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=sapphire

# Verify synthetic reachability traces with either the FOL pipeline or the graph pipeline.
# Uses pre-written traces from data/synthetic_reachability.jsonl (no CoT generation).
#
# Submit from inside slurm_scripts/:
#   sbatch --export=ALL,PIPELINE=fol,NUM_PROBLEMS=20,VERIFIER=bedrock run_synthetic_benchmark.slurm
#   sbatch --export=ALL,PIPELINE=graph,NUM_PROBLEMS=20,VERIFIER=bedrock run_synthetic_benchmark.slurm
#   sbatch --export=ALL,PIPELINE=fol,SKIP_TPTP=1,NUM_PROBLEMS=50 run_synthetic_benchmark.slurm
#
# For graph runs that need Vampire download + more CPUs, override at submit time:
#   sbatch --cpus-per-task=8 --mem=32G --export=ALL,PIPELINE=graph,NUM_PROBLEMS=20 \
#       run_synthetic_benchmark.slurm

# ── Config ─────────────────────────────────────────────────────────────────────
PIPELINE="${PIPELINE:-fol}"              # fol | graph
DATASET="${DATASET:-$SLURM_SUBMIT_DIR/../data/synthetic_reachability.jsonl}"
NUM_PROBLEMS="${NUM_PROBLEMS:-}"         # empty = all
START="${START:-0}"
VERIFIER="${VERIFIER:-bedrock}"          # bedrock | claude | openai | kimi | deepseek | vllm
SKIP_TPTP="${SKIP_TPTP:-}"               # set to 1 for FOL-only fact/rule check
PROVER_TIMEOUT="${PROVER_TIMEOUT:-20}"   # graph only
OUTPUT_DIR="${OUTPUT_DIR:-}"
VAMPIRE_VERSION="${VAMPIRE_VERSION:-v5.1.0}"
PYTHON="${PYTHON:-}"

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

# ── API keys ───────────────────────────────────────────────────────────────────
export OPENAI_API_KEY="${OPENAI_API_KEY:-$(cat ~/.openai_key 2>/dev/null || echo '')}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-$(cat ~/.anthropic_key 2>/dev/null || echo '')}"
export ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-claude-opus-5-5}"
if [ -z "${AWS_BEARER_TOKEN_BEDROCK:-}" ] && [ -f ~/.bedrock_key ]; then
    export AWS_BEARER_TOKEN_BEDROCK="$(tr -d ' \n\r\t' < ~/.bedrock_key)"
fi
export AWS_REGION="${AWS_REGION:-us-east-1}"
export BEDROCK_MODEL="${BEDROCK_MODEL:-anthropic.claude-sonnet-5-5}"
export ANTHROPIC_MAX_TOKENS="${ANTHROPIC_MAX_TOKENS:-32000}"
if [ -f "$REPO_ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env"
    set +a
fi

# ── Environment ────────────────────────────────────────────────────────────────
mkdir -p slurm_logs
cd "$SLURM_SUBMIT_DIR"

if [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.venv/bin/activate"
fi
if [ -z "$PYTHON" ]; then
    PYTHON="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
fi
if [ -z "$PYTHON" ]; then
    echo "ERROR: No Python found. Load a module, create .venv, or set PYTHON=/path/to/python" >&2
    exit 1
fi

# Resolve paths before cd to REPO_ROOT
DATASET="$(realpath "$DATASET" 2>/dev/null || echo "$DATASET")"
[ -n "$OUTPUT_DIR" ] && OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR" 2>/dev/null || echo "$OUTPUT_DIR")"

# ── Vampire (needed for graph; useful for FOL arithmetic/TPTP too) ─────────────
export PATH="$REPO_ROOT/bin:${PATH:-}"
if [ -z "${VAMPIRE_PATH:-}" ]; then
    if [ -x "$REPO_ROOT/tools/linux/vampire" ]; then
        export VAMPIRE_PATH="$REPO_ROOT/tools/linux/vampire"
    elif [ -x "$REPO_ROOT/tools/vampire" ]; then
        export VAMPIRE_PATH="$REPO_ROOT/tools/vampire"
    elif [ "$PIPELINE" = "graph" ]; then
        VAMPIRE_DIR="$REPO_ROOT/tools/linux"
        echo "Downloading Vampire $VAMPIRE_VERSION (Linux x64) to $VAMPIRE_DIR..."
        mkdir -p "$VAMPIRE_DIR"
        curl -fsSL -o "$VAMPIRE_DIR/vampire.zip" \
            "https://github.com/vprover/vampire/releases/download/${VAMPIRE_VERSION}/vampire-Linux-X64.zip" \
            || { echo "ERROR: Vampire download failed. Place vampire-Linux-X64 in $VAMPIRE_DIR."; exit 1; }
        "$PYTHON" -m zipfile -e "$VAMPIRE_DIR/vampire.zip" "$VAMPIRE_DIR" && rm -f "$VAMPIRE_DIR/vampire.zip"
        chmod +x "$VAMPIRE_DIR/vampire"
        export VAMPIRE_PATH="$VAMPIRE_DIR/vampire"
    fi
fi

if [ "$PIPELINE" != "fol" ] && [ "$PIPELINE" != "graph" ]; then
    echo "ERROR: PIPELINE must be 'fol' or 'graph' (got: $PIPELINE)" >&2
    exit 1
fi

echo "Job ID       : $SLURM_JOB_ID"
echo "Node         : $SLURMD_NODENAME"
echo "Python       : $PYTHON ($("$PYTHON" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo unknown))"
echo "Pipeline     : $PIPELINE"
echo "Dataset      : $DATASET (start $START, count ${NUM_PROBLEMS:-all})"
echo "Verifier     : $VERIFIER"
if [ "$PIPELINE" = "fol" ]; then
    echo "Skip TPTP    : ${SKIP_TPTP:-no}"
else
    echo "Vampire      : ${VAMPIRE_PATH:-MISSING}"
    echo "Prover time  : ${PROVER_TIMEOUT}s / step"
fi
echo "Start time   : $(date)"
echo "──────────────────────────────────────────"

# ── Build args ─────────────────────────────────────────────────────────────────
ARGS=(--pipeline "$PIPELINE" --dataset "$DATASET" --verifier "$VERIFIER" --start "$START")
[ -n "$NUM_PROBLEMS" ] && ARGS+=(--num-problems "$NUM_PROBLEMS")
[ -n "$OUTPUT_DIR" ] && ARGS+=(--output-dir "$OUTPUT_DIR")
if [ "$PIPELINE" = "fol" ] && [ -n "$SKIP_TPTP" ]; then
    ARGS+=(--skip-tptp)
fi
if [ "$PIPELINE" = "graph" ]; then
    ARGS+=(--prover-timeout "$PROVER_TIMEOUT")
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
"$PYTHON" -m synthetic_pipeline.benchmark "${ARGS[@]}"

echo "──────────────────────────────────────────"
echo "End time : $(date)"
