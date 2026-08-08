# zero-inflated-logistic-shared-design

This repository is dedicated to the data availability for the paper [**Zero-Inflated Logistic Regression Models with Shared Design: Identifiability, Existence of Estimates, and a Relabeling Rule**](https://doi.org/10.48550/arXiv.2604.20322).

# How to reproduce the numerical results

## Package Installation

### Python

```bash
pip install -r requirements.txt
```

### R

```bash
Rscript install_packages.R
```

## Simulation study

```bash
python simulation.py
```

## Gibbs sampling for posterior distribution

```bash
python bayesian_zilr.py
```

## Application to NHANES data

```bash
Rscript application.R
```
