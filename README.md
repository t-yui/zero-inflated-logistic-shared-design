# zero-inflated-logistic-shared-design

This repository is dedicated to the code availability for the paper: **Revisiting the Zero-Inflated Logistic Regression Model: Sign Flip under Misspecification, Existence of the Maximum Likelihood Estimate, and Identifiability with Shared Covariates**.

## Requirements

- Python ≥ 3.11 (tested with Python 3.11)
- Required libraries: [requirements.txt](requirements.txt)

## License

This repository is licensed under the [MIT License](LICENSE).

## Perform experiments in the paper

For preparation, execute the following commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

To perform all experiments, execute the following command.

```sh
bash run_all_experiments.sh
```

To perform each experiment separately, set the configures of each script and execute the following commands in `scripts/`.

1. Pseudo-true value of the logistic regression model under the zero-inflated model

```sh
python3 experiments_sign_flip.py
```

2. Simulation study of maximum likelihood estimation with the shared design[^1]

```sh
python3 simulation_estimation.py
```

3. Posterior distribution with the shared design

```sh
python3 experiments_posterior.py
```

4. Downloading NHANES 2017--2018 data before the application

```sh
python3 download_data.py
```

5. Application to NHANES data

```sh
python3 application_nhanes.py
```

6. Creating tables and abstracting values in the paper

```sh
python3 make_tables.py
```

[^1]: Set `N_JOBS` in the config according to the number of available cores.

## Contents of `scripts/`

- `zilr.py`: log-likelihood functions, score functions, and maximum likelihood computation of the logistic regression model and the zero-inflated logistic regression model, and data generation
- `utils.py`: effective sample size and figure output
