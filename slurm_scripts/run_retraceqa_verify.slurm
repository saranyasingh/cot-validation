#!/bin/bash
#SBATCH --job-name=retraceqa-verify
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=sapphire

# Generate CoTs on ReTraceQA's underlying questions and run the verifier.
#
#   sbatch --export=ALL,NUM_PROBLEMS=40,CLIENT=openai,VERIFIER=bedrock run_retraceqa_verify.slurm
#   sbatch --export=ALL,NUM_PROBLEMS=40,PROGRAM=../formal_dspy/runs/retraceqa_20261202_213333/program.json \
#       run_retraceqa_verify.slurm

CLIENT="${CLIENT:-openai}"
VERIFIER="${VERIFIER:-bedrock}"
NUM_PROBLEMS="${NUM_PROBLEMS:-40}"
SUBSETS="${SUBSETS:-}"
PROGRAM="${PROGRAM:-}"
SKIP_TPTP="${SKIP_TPTP:-}"
SEED="${SEED:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

export OPENAI_API_KEY="${OPENAI_API_KEY:-$(cat ~/.openai_key 2>/dev/null || echo '')}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-$(cat ~/.anthropic_key 2>/dev/null || echo '')}"
if [ -z "${AWS_BEARER_TOKEN_BEDROCK:-}" ] && [ -f ~/.bedrock_key ]; then
    export AWS_BEARER_TOKEN_BEDROCK="$(tr -d ' \n\r\t' < ~/.bedrock_key)"
fi
export AWS_REGION="${AWS_REGION:-us-east-1}"
export BEDROCK_MODEL="${BEDROCK_MODEL:-anthropic.claude-sonnet-5-5}"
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
if [ -z "${VAMPIRE_PATH:-}" ] && [ -x "$REPO_ROOT/tools/linux/vampire" ]; then
    export VAMPIRE_PATH="$REPO_ROOT/tools/linux/vampire"
fi

# Resolve to absolute paths now, while still in $SLURM_SUBMIT_DIR: the script cd's to
# $REPO_ROOT below, which would otherwise break the relative paths shown in the usage comment.
[ -n "$PROGRAM" ] && PROGRAM="$(realpath "$PROGRAM" 2>/dev/null || echo "$PROGRAM")"
[ -n "$OUTPUT_DIR" ] && OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR" 2>/dev/null || echo "$OUTPUT_DIR")"

ARGS=(--client "$CLIENT" --verifier "$VERIFIER" --seed "$SEED" --num-problems "$NUM_PROBLEMS")
# shellcheck disable=SC2206
[ -n "$SUBSETS" ] && ARGS+=(--subsets $SUBSETS)
[ -n "$PROGRAM" ] && ARGS+=(--program "$PROGRAM")
[ -n "$SKIP_TPTP" ] && ARGS+=(--skip-tptp)
[ -n "$OUTPUT_DIR" ] && ARGS+=(--output-dir "$OUTPUT_DIR")

echo "Job ID   : $SLURM_JOB_ID"
echo "Client   : $CLIENT"
echo "Verifier : $VERIFIER"
echo "N        : $NUM_PROBLEMS"
echo "Program  : ${PROGRAM:-default prompts}"
echo "Start    : $(date)"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
"$PYTHON" -m main_pipeline.retraceqa_verify_benchmark "${ARGS[@]}"

echo "End: $(date)"
