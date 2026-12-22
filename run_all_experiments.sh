#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

run() {
    local name="$1"
    echo "=== Running ${name} ==="
    (cd scripts && python3 -u "${name}.py") 2>&1 | tee "${LOG_DIR}/${name}.log"
}

# pseudo-true value of the misspecified logistic regression model
run experiments_sign_flip

# maximum likelihood estimation with the shared design
run simulation_estimation

# posterior distribution with the shared design
run experiments_posterior

# application to NHANES data
run download_data
run application_nhanes

# tables and values in the paper
run make_tables
