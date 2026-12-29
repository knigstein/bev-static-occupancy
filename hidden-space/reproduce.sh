#!/usr/bin/env bash
# All computation is local. Network access occurs only in the "download" step.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
cd "$root/experiments"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HIDDEN_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-public}" == public ]]; then
    python verify_public.py
    python "$root/figures.py"
    exit
fi
: "${HIDDEN_WORK:?Set HIDDEN_WORK to a new absolute private scratch path}"
[[ "$HIDDEN_WORK" = /* ]] || exit 2
mkdir -p "$HIDDEN_WORK"
export NUSC_WORK="${NUSC_WORK:-$HIDDEN_WORK/measurements}" MPLCONFIGDIR="$HIDDEN_WORK/mpl"
[[ "$NUSC_WORK" = /* ]] || exit 2
stage() {
    case "$1" in
        download)
            python av2_fetch.py val
            python av2_fetch.py train
            ;;
        extract)
            : "${NUSCENES:?Set NUSCENES to the full local nuScenes trainval directory}"
            [[ "$NUSCENES" = /* ]] || exit 2
            mkdir -p "$NUSC_WORK"
            (
                cd "$NUSC_WORK"
                python "$root/experiments/readers/measurements.py"
                for job in timecheck nested_raw repeat; do
                    python "$root/experiments/readers/$job.py"
                done
            )
            ;;
        inputs)
            python tracks.py
            python road.py
            python scans.py
            python common.py
            python features.py
            python labels.py
            python future.py
            ;;
        held)
            python fit.py dev held
            python -c 'from fit import run; [run(k,tag="first_",outcome="future") for k in ("dev","held")]'
            python score.py dev held
            python anticipate.py dev held
            python contrasts.py dev held
            python budget.py dev held
            python alerts.py
            python neighbours.py extract dev held
            python traffic.py
            python traffic_score.py
            python traffic_sparse.py
            python traffic_guard.py
            ;;
        models)
            python sweep.py fold full city refit
            python sweep_more.py
            python union.py
            python neural.py
            python other_folds.py
            ;;
        analysis)
            python summary.py fold full city 18 725 held_103 held_307 held_601 cnn_held oof_103 oof_307 oof_601 cnn_oof
            python matched.py
            python mechanism.py held fold full city cnn_held 18 725 cnn_oof
            python joint.py fold cnn_held cnn_oof
            python rays.py extract fold cnn_oof
            python exposure.py
            python uncover.py compute train evaluate
            ;;
        external)
            python av2.py val train
            python external.py nu fit val predict_val val_bollard predict_val_bollard train predict_train
            python external_internal.py
            python external_eval.py nu val val_bollard train
            python av2_audit.py val train
            python visibility.py val nu train
            python factor.py
            python behind.py nu val train
            python anchors.py nu val train
            ;;
        acquisition)
            python ground.py compute score
            python acquisition.py fold city
            python sector.py extract fold city
            python rings.py extract fold city
            python stationary.py extract train score
            python obstruction.py
            ;;
        priority)
            python sensor.py extract train score new
            python priority.py extract score
            python -c 'from sensor import train; train(["fixed","first","low1"],cross=True)'
            python repeat.py extract controls score
            python -c 'from sensor import train; train(["fixed","first"],full=True)'
            python witness.py
            ;;
        sector)
            # Minimal full-data path for the single-sector result on nuScenes.
            stage inputs
            python uncover.py compute
            python ground.py compute
            python rings.py extract
            python stationary.py extract
            stage priority
            ;;
        all)
            for item in inputs held models analysis external acquisition priority; do stage "$item"; done
            python verify_public.py --results "$HIDDEN_WORK/results"
            ;;
        *) echo 'See README.md for the available stages.' >&2; exit 2 ;;
    esac
}
stage "$1"
