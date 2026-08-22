# Refrigerant Screening Research Notes

## Overview

This document summarizes a small internal research effort on computational
screening of low-global-warming-potential refrigerants for residential heat
pump applications.

## Methodology

The screening pipeline evaluates candidate refrigerant molecules using a
combination of group-contribution property estimation and a machine-learned
surrogate model trained on experimental thermodynamic data. Candidates are
first filtered by estimated global warming potential (GWP), then ranked by
predicted coefficient of performance (COP) in a standard heat pump cycle.

## Key Finding

The screening pipeline identified R-454B as the most promising near-term
drop-in replacement candidate, showing a predicted COP within 4 percent of
the R-410A baseline while reducing GWP by approximately 78 percent.

## Dataset

The training dataset for the surrogate model contained 1,342 labeled
refrigerant blends, sourced from publicly available thermodynamic property
tables. The dataset was split 80/20 for training and validation.

## Limitations

The surrogate model has not been validated against real compressor hardware.
Predicted COP values should be treated as a screening signal for prioritizing
lab testing, not as a substitute for physical measurement.

## Contact

Questions about this research should be directed to the project lead, Maya,
as noted in project_notes.md.
