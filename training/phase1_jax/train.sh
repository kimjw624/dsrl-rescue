#!/usr/bin/env bash
# Train a hover policy, export it to numpy and check the export against JAX.
#
#   training/phase1_jax/train.sh NAME [WIDTH] [extra arguments of scripts/train_phase1_strike.py]
#   training/phase1_jax/train.sh my_drone 128
#   training/phase1_jax/train.sh quick 64 --smoke_test           one minute on a CPU, only tests the installation
#
# Result: training/phase1_jax/runs/export/NAME. Fly it with the setting policy:=<that folder>.
# PYTHON=/path/to/python chooses the interpreter with JAX. 4 million steps: about 40 minutes for width 256 on 2 CPU
# cores, less on a GPU. task.json holds the vehicle: command box, drone radius, LQR weights, hover-set level c_B.
# TASK=tarot650.json: the Tarot 650 with realistic limits (the shipped policy hover_tarot650).
set -eu
[ $# -ge 1 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
cd "$(dirname "$0")"; NAME=$1; WIDTH=${2:-128}; shift; [ $# -gt 0 ] && shift
export PS2RL_ALLOW_CPU=1 XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
PY=${PYTHON:-python3}
"$PY" scripts/train_phase1_strike.py --task "${TASK:-task.json}" --output_dir runs/train --run_name "$NAME" --hidden_size "$WIDTH" "$@"
JAX_PLATFORMS=cpu "$PY" scripts/export_cyl_backup.py --run "runs/train/$NAME" --out "runs/export/$NAME"
echo "exported to $PWD/runs/export/$NAME"
