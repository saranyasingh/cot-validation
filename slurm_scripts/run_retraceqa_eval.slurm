#!/bin/bash
#SBATCH --job-name=retraceqa-eval
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=sapphire

# Evaluate the ReTraceQA verifier on held-out annotated traces (never used in DSPy train/val/test).
#
#   sbatch --export=ALL,NUM_PROBLEMS=200 run_retraceqa_eval.slurm
#   sbatch --export=ALL,SPLIT=optimize-test run_retraceqa_eval.slurm   # re-score GEPA's test set
#   sbatch --export=ALL,BASELINE=1,NUM_PROBLEMS=200 run_retraceqa_eval.slurm  # hand-written prompts

VERIFIER="${VERIFIER:-bedrock}"
NUM_PROBLEMS="${NUM_PROBLEMS:-200}"
SPLIT="${SPLIT:-held-out}"              # held-out | optimize-test | optimize-train | all
PROGRAM="${PROGRAM:-../formal_dspy/runs/retraceqa_20261202_213333/program.json}"
OPTIMIZE_REPORT="${OPTIMIZE_REPORT:-../formal_dspy/runs/retraceqa_20261202_213333/report.json}"
BASELINE="${BASELINE:-}"                # set to 1 to ignore PROGRAM
SKIP_TPTP="${SKIP_TPTP:-}"
SEED="${SEED:-0}"
SUBSETS="${SUBSETS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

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

# Resolve relative PROGRAM / OPTIMIZE_REPORT against the submit dir
[[ "$PROGRAM" != /* ]] && PROGRAM="$SLURM_SUBMIT_DIR/$PROGRAM"
[[ "$OPTIMIZE_REPORT" != /* ]] && OPTIMIZE_REPORT="$SLURM_SUBMIT_DIR/$OPTIMIZE_REPORT"

ARGS=(--verifier "$VERIFIER" --seed "$SEED" --split "$SPLIT" --optimize-report "$OPTIMIZE_REPORT")
[ -n "$NUM_PROBLEMS" ] && ARGS+=(--num-problems "$NUM_PROBLEMS")
# shellcheck disable=SC2206
[ -n "$SUBSETS" ] && ARGS+=(--subsets $SUBSETS)
[ -n "$SKIP_TPTP" ] && ARGS+=(--skip-tptp)
[ -n "$OUTPUT_DIR" ] && ARGS+=(--output-dir "$OUTPUT_DIR")
if [ -n "$BASELINE" ]; then
    ARGS+=(--baseline)
elif [ -n "$PROGRAM" ]; then
    ARGS+=(--program "$PROGRAM")
fi

echo "Job ID   : $SLURM_JOB_ID"
echo "Split    : $SPLIT"
echo "N        : ${NUM_PROBLEMS:-all}"
echo "Verifier : $VERIFIER"
echo "Program  : ${BASELINE:+baseline}${BASELINE:-$PROGRAM}"
echo "Start    : $(date)"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
"$PYTHON" -m main_pipeline.retraceqa_benchmark "${ARGS[@]}"

echo "End: $(date)"
