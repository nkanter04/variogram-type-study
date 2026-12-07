# Variogram-type study

Oden Institute Computational Engineering Certificate project, Noah Kanter.

Which experimental variogram type (GSLIB `gamv` 1, 4, 5, 6, 7, 8, plus cumulative and normal-score
semivariograms) gives the best continuity model, map and development decision from sparse wells?
And how does that compare with drilling more appraisal wells?

Synthetic truth models make every estimate and decision exactly scoreable: 4 reservoir scenarios x 30 truth models x
25 / 50 / 100 wells x random / preferential drilling = 720 datasets, each with 8 variogram types, kriging and sequential
Gaussian simulation, and two development decisions (where to place 3 wells; which area of interest to develop).

**Start here:** [`Variogram_Type_Study.ipynb`](Variogram_Type_Study.ipynb) presents the whole project in one notebook,
with outputs saved. Plain-language documents: [summary of the findings](docs/Variogram_Study_Summary.pdf) and
[the workflow](docs/Variogram_Study_Workflow.pdf).

## Findings

**Bottom line: the choice of variogram type barely matters for the decision. What matters is how much unbiased well
data you have, and getting the variogram's direction and range right, which sparse wells cannot do whatever the type.**

1. **No variogram type beats the semivariogram.** At 25, 50 and 100 wells none of the 7 alternatives makes significantly
   better or worse well-placement decisions; every difference is within about ±$0.27MM per 3-well program.
   [Notebook 3](03_kriging_decisions.ipynb), *The development decision*.
2. **The variogram itself does matter.** Kriging with the true variogram is worth about $0.47MM per program at 50 wells,
   but sparse wells cannot recover it: the inferred azimuth is off by 20-38 degrees on average and many minor ranges hit
   the minimum. [Notebook 2](02_variograms.ipynb).
3. **Data is the lever.** Going from 25 to 50 wells is worth about $1.3MM and from 50 to 100 about $0.8MM; any map from the
   wells beats random drilling by about $8.2MM; an inverse-distance map with no variogram does as well as kriging at
   25-50 wells. [Notebook 3](03_kriging_decisions.ipynb), *Value of information*.
4. **Simulation (SGS) shows the uncertainty, not a better decision.** On realizations the types almost never pick the same
   wells (7% of datasets vs 24% on kriged maps), yet none is better, and deciding on realizations does not beat the kriged
   map because drained OOIP is a linear sum. Every fitted variogram makes the P10-P90 too narrow; with sweet-spot
   (preferential) wells the OOIP range misses the truth 95-99% of the time.
   [Notebook 3](03_kriging_decisions.ipynb), *Estimation by sequential Gaussian simulation*.
5. **Areas of interest: the variogram matters locally, but rarely changes the choice.** With AOIs fixed before modelling,
   the types disagree on OOIP by about 3% over the whole field, 9% over a 400 m block and 15% over a 200 m block. Still,
   they pick the same 200 m block to develop as the semivariogram about 9 times in 10, and only the true variogram is
   significantly better (+$0.05-0.07MM). [Notebook 3](03_kriging_decisions.ipynb), *Volumetrics in the areas of interest*.
   In a hand-picked sensitive area, a 90-degree azimuth error cuts the AOI OOIP by 24% and flips the decision
   ([notebook 4](04_aoi_simulation.ipynb), worked example).

| Lever | Value per 3-well program |
|---|---|
| Any map from well data vs random drilling | about $8.2MM |
| 25 → 50 appraisal wells | about $1.3MM |
| 50 → 100 appraisal wells | about $0.8MM |
| Knowing the true variogram (50 wells) | about $0.5MM |
| Best variogram type, or cross-validation pick | about $0.1MM, not significant |

**Recommendation.** Use the semivariogram (or pick the type by cross-validation) and do not spend effort comparing
types. Spend on more appraisal wells drilled without targeting sweet spots, and treat uncertainty ranges built from
preferentially sampled wells with caution.

## Run

```bash
pip install -r requirements.txt
python tests/check_core.py
python tests/check_sgs.py
python run_study.py pilot
python run_study.py main
python run_study.py aoi
```

The results of all runs are already saved in `results/`, so the notebooks open without re-running anything:

1. `01_truths_and_wells.ipynb`: scenarios, truth models, exhaustive variograms, areas of interest (fixed before
   modelling), well designs, declustering
2. `02_variograms.ipynb`: experimental variograms, azimuth inference, fitting, pilot trimming rule, accuracy
3. `03_kriging_decisions.ipynb`: estimation by kriging and by sequential Gaussian simulation (50 realizations per
   variogram model), OOIP, uncertainty, well placement, AOI volumetrics and AOI decision, value of information
4. `04_aoi_simulation.ipynb`: worked example of when the variogram matters for AOI volumetrics (correct vs rotated
   azimuth, 3 SGS realizations shown, 100 per model)

`tests/check_core.py` also compares the experimental variograms with the original study's saved results
when the environment variable `VARIOGRAM_ORIGINAL_DATA` points at that study's `data` folder.

Run times on a 16-core laptop: checks ~1-2 min each, pilot ~1 min, main ~40 min (mostly the simulations), aoi ~1 min.
Needs numpy, scipy, pandas, matplotlib and numba (all in Anaconda); no GeostatsPy or GSLIB executables.

## Code (`vstudy/`)

| module | role |
|---|---|
| `config.py` | every setting: grid, OOIP, scenarios, well counts, types, fitting grid, AOIs, economics |
| `simulate.py` | FFT Gaussian fields, truth models (seeded per stage/scenario/realization) |
| `wells.py` | sampling designs, cell declustering, normal-score transform |
| `variography.py` | 8 measures on 12 azimuths, adaptive lags, exhaustive FFT truth variogram |
| `fitting.py` | azimuth inference + pair-weighted grid-search fit |
| `crossval.py` | closed-form leave-one-out kriging errors |
| `kriging.py` | ordinary/simple kriging, inverse distance, FFT conditional simulation, E-type |
| `sgs.py` | sequential Gaussian simulation (GSLIB sgsim algorithm, numba-compiled, ~0.05 s per realization) |
| `areas.py` | areas of interest as NumPy slices; the fixed study AOIs |
| `aoi.py` | single-case AOI example for notebook 4: AOI selection, SGS runner, figures |
| `decisions.py` | drainage value, greedy + swap well placement, risk-averse (P10) placement, random benchmark |
| `pipeline.py` | per-truth workflow, parallel runner, cache; `build_dataset()` recreates any dataset |
| `stats.py`, `analysis.py`, `plots.py` | clustered tests, summary tables, figures |

## Supplementary analyses (not part of the submitted project)

Two follow-up studies are kept in this repository for reference. Each was planned in advance (hypotheses and decision
rules saved before the new data were generated) and run on new truth models.

- `confirmatory/`: re-tests the main study's leads and the conditions robust variograms are designed for (gross errors in
  the well data, a proportional effect, a facies indicator variogram). Only the cross-validation pick at 25 wells showed
  a confirmed gain, and it was small (−$0.11MM per program).
- `netpay/` and `05_netpay_and_likelihood.ipynb`: a decision with a net-pay porosity cutoff, and maximum-likelihood and
  constrained variogram fitting. With a cutoff, deciding on expected values from simulation beat the kriged map by about
  $0.5MM per program; the variogram types remained essentially equivalent.

## References

- Anthropic. (2026). *Claude* (Opus 5.5 and Fable 5.2 models) [Large language model]. https://claude.ai. Used to help
  develop, test and document the code, analysis and figures; the study design, results and conclusions were reviewed by the author.
- Ahmed, T. (2019). *Reservoir Engineering Handbook* (5th ed.). Gulf Professional Publishing.
- Deutsch, C. V., and Journel, A. G. (1998). *GSLIB: Geostatistical Software Library and User's Guide* (2nd ed.). Oxford University Press.
- Dietrich, C. R., and Newsam, G. N. (1997). Fast and exact simulation of stationary Gaussian processes through circulant
  embedding of the covariance matrix. *SIAM Journal on Scientific Computing*, 18(4), 1088-1107.
- Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood. *Mathematical Geology*, 15(6), 687-699.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- Isaaks, E. H., and Srivastava, R. M. (1989). *An Introduction to Applied Geostatistics*. Oxford University Press.
- Marcotte, D. (1996). Fast variogram computation with FFT. *Computers and Geosciences*, 22(10), 1175-1186.
- Pyrcz, M. J. (2024). *Applied Geostatistics in Python: a Hands-on Guide with GeostatsPy* (e-book).
  https://geostatsguy.github.io/GeostatsPyDemos_Book/
- Pyrcz, M. J. (n.d.). Optimum decision making in Python (interactive notebook). https://github.com/GeostatsGuy/DataScienceInteractivePython
- Pyrcz, M. J., and Deutsch, C. V. (2014). *Geostatistical Reservoir Modeling* (2nd ed.). Oxford University Press.
- Şen, Z. (1989). Cumulative semivariogram models of regionalized variables. *Mathematical Geology*, 21(8), 891-903.
- Software: NumPy (Harris et al., 2020), SciPy (Virtanen et al., 2020), pandas (McKinney, 2010), Matplotlib (Hunter, 2007), Numba (Lam et al., 2015).
