#!/bin/bash
set -o errexit

# Coverage is OPT-IN: it's the dominant CPU cost of the suite (the C tracer
# hooks every line on a string-heavy ~1M-row workload). Local dev runs without
# it for speed; CI sets COVERAGE=1 on Python 3.14 (PEP 669 sys.monitoring).
# Local runs stay strictly serial (-n 0) to protect developer laptops from
# parallel reference-frame OOM; dedicated CI runners use 2 xdist workers.
./lint.sh
XDIST_ARGS=(-n 0)
if [[ -n "${CI:-}" || -n "${GITHUB_ACTIONS:-}" ]]; then
    export PIRLYGENES_ALLOW_PARALLEL_TESTS=1
    XDIST_ARGS=(-n 2 --max-worker-restart=0)
fi
if [ -n "${COVERAGE:-}" ]; then
    python -m pytest "${XDIST_ARGS[@]}" --cov=pirlygenes/ --cov-report=term-missing tests
else
    python -m pytest "${XDIST_ARGS[@]}" tests
fi
