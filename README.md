# Imagine your future AI - Quantitative Data Analysis

This repository contains Python and R code for analyzing questionnaire data from
a cross-cultural study on perceived human–AI cooperation. The analyses comprise
an exploratory analysis of the raw data, investigate measurement invariance and
internal consistency for the psychological scales used, and fit linear models to
predict perceived AI social role as well as Teaming Perception (TP). Both models
use Self-Determination Theory (SDT), Affinity for Technology Interaction (ATI),
and Nationality as predictors, as well covariates describing the experimental
condition.

For details see the accompanying publication by Wiebel-Herboth et al. (2026).

[![pipeline status](https://hri-gitlab.honda-ri.de/psyci/imagine_your_future_ai/-/commits/main)](https://hri-gitlab.honda-ri.de/psyci/imagine_your_future_ai/badges/main/pipeline.svg)

## How to cite

C.B. Wiebel-Herboth, P. Wollstadt, C. Attig, M. Hasenjäger, A. Sarkisian, J.Y.
Chew (2026). Imagine Your Future AI: Cross-cultural Expectations of
Psychological Need Satisfaction for Human–AI Cooperation. Submitted.

## Getting Started

## Environment Setup

Activate the virtual environment:
```bash
source .venv/bin/activate
```

### Setup (once)

Prepare the Python environment:
```bash
$ uv sync
```

The environment requires an installation of [`R`](https://www.r-project.org/),
ideally version 4.5.3 or newer. If on Windows and the environment has trouble
finding the global `R` installation or if you would like to point the
environment to a specific path, use the `r_setup.py` module. Here you can
specify the path to your R home and call the setup prior to running any analysis
via

```python
from imagine_your_future_ai.r_setup import set_r_home

set_r_home()
```

See `notebooks/02_cfa_sdt_questionnaire.ipynb` for an example.

## Usage

Run the notebooks in `notebooks/` in the order indicated by the prefix
(`##_*.ipynb`).

## Data

Preprocessed data is provided in `data/intercultural_study_uk_quant.csv`. See
`config/columns_explanation.csv` for a description of individual items.

Preprocessing including item inversion for all SDT and respective ATI items
(3, 6, and 8), as well as the identification of careless responders (see
Wiebel-Herboth (2026)).

## Contact

Patricia Wollstadt - patricia.wollstadt@honda-ri.de - HRI-EU
