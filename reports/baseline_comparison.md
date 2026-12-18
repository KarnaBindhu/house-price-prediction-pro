# Baseline vs Extra Trees Comparison

## Evaluation Setup

- Dataset: Hyderabad House Price Dataset
- Split: GroupShuffleSplit
- Test size parameter: 0.2
- Random state: 42
- Training records: 2,979
- Testing records: 681

## Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Median Baseline | 87.510 | 223.660 | -0.079 |
| Extra Trees | 32.405 | 106.217 | 0.757 |

## Interpretation

The median baseline predicts a constant value for every property.

Extra Trees uses property area, BHK, property type and location to generate predictions.

Extra Trees substantially outperformed the baseline on this holdout dataset.

## Conclusion

Extra Trees is a more useful predictive model than the median baseline for this dataset.

These results are specific to the current evaluation split and should not be interpreted as guaranteed performance on unseen market listings.
