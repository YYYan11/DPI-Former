# DPI-Former

Reference implementation for **DPI-Former: Daily Process-Informed Transformer for Cotton Yield Prediction and Canal-Feasible Irrigation Optimization**.

DPI-Former learns daily crop and soil water dynamics from simulated trajectories. It transfers these representations to season-end seed-cotton yield prediction using weather, soil and management inputs. An irrigation planner uses the frozen yield model to search for a schedule subject to canal delivery windows and field water limits.

## Install

Use Python 3.10 or later. From the repository root, run the following commands in a fresh environment.

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

The tests generate their own inputs and check the archive and group-split contracts, regression metrics, and agreement between the irrigation projection and its constraint audit.

## Run the synthetic example

```sh
bash scripts/run_smoke.sh
```

The script creates a temporary directory, prints its path, and runs the following steps on CPU. The random seed is fixed for the synthetic generator. The small network, two-epoch training runs and illustrative delivery windows are configured for this demonstration.

| Command | Input and output |
| --- | --- |
| `dpit-make-example` | Generates synthetic process trajectories, seasonal yield samples and group-isolated splits on your machine. |
| `dpit-pretrain` | Fits the daily process model and saves its checkpoint. |
| `dpit-transfer` | Adapts the model to season-end yield using annual yield samples and periodic process replay. |
| `dpit-evaluate` | Loads the transferred model, predicts yield on the validation split, and writes predictions and metrics. |
| `dpit-optimize` | Searches for irrigation schedules with the frozen yield model and writes a schedule, summary and field-constraint audit for each evaluated setting. |

The `outputs/smoke_validation/` and `outputs/smoke_decision/` folders are inside the printed directory. Each invocation creates a fresh run.

## Use your own inputs

The three JSON files in `schemas/` describe the process arrays, annual yield arrays and split indices. Process archives include daily states, auxiliary fluxes and observation masks. Annual yield archives contain field-available covariates and a yield target. Group identifiers keep related scenarios in the same partition.

To run a stage on your own data, copy its template from `configs/`, set the archive, split, checkpoint and output paths, and run the corresponding command with `--config`. Paths inside the configurations are relative to the working directory unless absolute. For irrigation search, supply your delivery days in `canal_available_days` and select the field constraint modes. The script shows the separate arguments used by `dpit-evaluate`.

**Data availability.** The field observations, irrigation records, DSSAT trajectories and study splits used in the paper are private. This repository distributes method code and a synthetic data generator. The example demonstrates the workflow. Reproducing the paper’s numerical results requires the original study inputs.
