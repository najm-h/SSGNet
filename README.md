# SSGNet

SSGNet is a graph neural network for classifying Alzheimer's disease (AD), behavioral-variant frontotemporal dementia (bvFTD), frontotemporal dementia (FTD) and Parkinson's disease (PD) from resting-state EEG. Each 10-s EEG epoch is represented as a graph of channels, with ten spectral features per channel. The model is evaluated on two public datasets, BrainLat (128 channels) and ADFTD (19 channels), with ten-times-repeated five-fold participant-level cross-validation.

![SSGNet architecture](SSGNet_architecture.png)

## Repository contents

| Path | Content |
|---|---|
| `src/` | All code: settings, data loading, features, graphs, the SSGNet model and the pipeline scripts (`step1` to `step5`) |
| `cohort/` | BrainLat recordings with the inclusion decision and the reason for each exclusion (`cohort_v4.csv`), and the ADFTD participants |
| `results/predictions/` | Participant-level predictions of every model, repeat and fold, and the confusion matrices (`confusion_prob.csv`) |
| `results/statistics/` | Values of Tables 4–6 and Figure 4 |
| `results/additional_analyses/` | PD junction check, age/education adjustment, participant-averaged SSGNet |

## Setup

Python 3.10 or newer. Install PyTorch for your CPU or GPU, then:

```bash
pip install -r requirements.txt
export BRAINLAT_ROOT=/path/to/BrainLat_dataset
export ADFTD_ROOT=/path/to/ds004504
```

Data: [BrainLat on Synapse](https://doi.org/10.7303/syn51549340) and [ADFTD on OpenNeuro ds004504](https://openneuro.org/datasets/ds004504).

## Run

Run from the repository folder, in this order:

```bash
python src/step1_audit_brainlat.py --data-root $BRAINLAT_ROOT   # check BrainLat files
python src/step2_build_features.py                              # filtering, 10-s epochs, spectral features
python src/step2b_pd_check.py                                   # check PD recordings
python src/step2c_build_cohort.py                               # select the cohort
python src/step3_cv.py --build-connectivity                     # connectivity for the Pearson and wPLI graphs
python src/step3_cv.py                                          # BrainLat cross-validation (4 graphs + 4 baselines)
python src/step3_cv.py --graphs identity geometry pearson wpli_alpha --baselines --lr 5e-5   # learning-rate check
python src/adftd_step3.py --build                               # ADFTD features and connectivity
python src/adftd_step3.py                                       # ADFTD cross-validation
python src/step4_extra.py --part demographics                   # demographic models
python src/step4_extra.py --part aggregation                    # aggregation rules
python src/step3_summarize.py                                   # summary metrics
python src/step5_statistics.py --pred-dir outputs/step3_cv_v4   # tables and statistical tests
python src/step2d_pd_junction_check.py --rerun                  # PD junction check
python src/step4b_confounds.py --part confound --ssgnet         # age/education adjustment
python src/step4b_confounds.py --part averaged                  # participant-averaged SSGNet
```

`src/count_parameters.py` gives the number of parameters and MACs per epoch.

## Citation

If you use this code, please cite the BrainLat dataset (Prado et al., *Scientific Data* 2023, [doi:10.1038/s41597-023-02806-8](https://doi.org/10.1038/s41597-023-02806-8)) and the ADFTD dataset (Miltiadous et al., *Data* 2023; OpenNeuro ds004504).
