# Duflo DID/IV + DML-PLIV Results Report

## Project summary

This project estimates a DML-PLIV version of the Duflo (2001) INPRES design. The classical layer runs Duflo-style DID/IV estimates. The DML layer cross-fits machine-learning predictions of log wages, schooling, and instruments from controls, then computes the residualized IV moment.

## Main estimates

| instrument_set | layer | learner | theta_iv | first_stage_F | first_stage_pi | reduced_form_rho | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simple | classical | linear_controls | 0.0752 | 21.5235 | 0.1959 | 0.0147 | 31061.0000 |
| simple | dml | ridge | 0.0875 | 25.3877 | 0.2134 | 0.0187 | 31061.0000 |


![IV estimates](main_iv_estimates.png)

## DML learner comparison

This table compares `theta_DML_IV` when the nuisance functions are estimated by different ML methods.

| instrument_set | learner | theta_iv | first_stage_F | first_stage_pi | reduced_form_rho | n |
| --- | --- | --- | --- | --- | --- | --- |
| simple | ridge | 0.0875 | 25.3877 | 0.2134 | 0.0187 | 31061.0000 |

## Repeated-split stability

_No data available._


## Numba bootstrap summary

_No data available._


## Interpretation checklist

1. Check that the first-stage F-statistic is not close to zero.

2. Compare classical IV and DML-IV estimates under the same instrument.

3. Treat the simple instrument as the clearest DID/Wald design.

4. Treat age-specific instruments as a richer Duflo-style robustness check.

5. Use Ridge as the main DML learner; use Lasso/GBT/RF as programming robustness.
