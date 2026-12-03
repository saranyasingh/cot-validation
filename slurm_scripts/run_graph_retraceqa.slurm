#!/bin/bash
#SBATCH --job-name=graph-retraceqa
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=sapphire

# Graph pipeline on ReTraceQA (annotated traces or new CoTs on the underlying questions).
#
#   sbatch --export=ALL,NUM_PROBLEMS=40,VERIFIER=bedrock run_graph_retraceqa.slurm
#   sbatch --export=ALL,MODE=questions,NUM_PROBLEMS=40,CLIENT=openai,VERIFIER=bedrock \
#       run_graph_retraceqa.slurm
#   sbatch --export=ALL,MODE=traces,FLAWED_ONLY=1,NUM_PROBLEMS=50,SUBSETS="strategyqa" \
#       run_graph_retraceqa.slurm

MODE="${MODE:-traces}"
CLIENT="${CLIENT:-openai}"
VERIFIER="${VERIFIER:-bedrock}"
NUM_PROBLEMS="${NUM_PROBLEMS:-40}"
SUBSETS="${SUBSETS:-}"
FLAWED_ONLY="${FLAWED_ONLY:-}"
SEED="${SEED:-0}"
PROVER_TIMEOUT="${PROVER_TIMEOUT:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

export OPENAI_API_KEY="${OPENAI_API_KEY:-$(cat ~/.openai_key 2>/dev/null || echo '')}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-$(cat ~/.anthropic_key 2>/dev/null || echo '')}"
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

mkdir -p slurm_logs
cd "$SLURM_SUBMIT_DIR"
if [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.venv/bin/activate"
fi
PYTHON="${PYTHON:-$(command -v python3 2>/dev/null || command -v python 2>/dev/null)}"

export PATH="$SLURM_SUBMIT_DIR/bin:${PATH:-}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ -z "${VAMPIRE_PATH:-}" ] && [ -x "$REPO_ROOT/tools/linux/vampire" ]; then
    export VAMPIRE_PATH="$REPO_ROOT/tools/linux/vampire"
fi

ARGS=( -m graph_pipeline.retraceqa_benchmark --mode "$MODE"
       --client "$CLIENT" --verifier "$VERIFIER"
       --prover-timeout "$PROVER_TIMEOUT" --seed "$SEED" )
if [ -n "$NUM_PROBLEMS" ]; then
    ARGS+=( -n "$NUM_PROBLEMS" )
fi
if [ -n "$SUBSETS" ]; then
    # shellcheck disable=SC2206
    ARGS+=( --subsets $SUBSETS )
fi
if [ -n "$FLAWED_ONLY" ] && [ "$FLAWED_ONLY" != "0" ]; then
    ARGS+=( --flawed-only )
fi
if [ -n "$OUTPUT_DIR" ]; then
    ARGS+=( -o "$OUTPUT_DIR" )
fi

echo "Running: $PYTHON ${ARGS[*]}"
cd "$REPO_ROOT"
"$PYTHON" "${ARGS[@]}"
