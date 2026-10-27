#!/bin/bash
# push: copy code, data and experiment configs to IDUN (no artifacts, no venvs, no caches)
# pull <EXP_ID>: copy that experiment folder (incl. artifacts) and the remote registry row back
set -euo pipefail
cd "$(dirname "$0")/../.."
R=/cluster/work/alpery/uc-ml/repo
case "$1" in
  push)
    # results produced on IDUN are never overwritten by the push (they come back with `pull`)
    git rev-parse --short HEAD > GIT_COMMIT
    tar czf - --exclude='experiments/*/artifacts' --exclude='__pycache__' --exclude='*.pyc' \
        --exclude='experiments/*/metrics*.json' --exclude='experiments/*/verify*.json' \
        --exclude='experiments/*/env.txt' --exclude='experiments/HOLDOUT_LOG.md' --exclude='experiments/registry.csv' \
        src tools experiments data requirements.txt AGENT_GOAL.md GIT_COMMIT \
      | ssh -o BatchMode=yes idun "mkdir -p $R /cluster/work/alpery/uc-ml/logs && tar xzf - -C $R"
    echo pushed ;;
  pull)
    d=$(ssh -o BatchMode=yes idun "cd $R/experiments && ls -d $2_*")
    ssh -o BatchMode=yes idun "cd $R/experiments && tar czf - $d" | tar xzf - -C experiments
    ssh -o BatchMode=yes idun "grep '^$2,' $R/experiments/registry.csv" > /tmp/regrow_$2.csv || true
    echo "pulled experiments/$d" ;;
esac
# after `pull`: python tools/run_exp.py <EXP_ID> --register-only   (registry row + holdout log)
