# Model Behaviour Analysis

## Model
Log-transformed Extra Trees Regressor

## Purpose
To investigate how predictions change when individual input features are modified.

## 1. Area Sensitivity

For a 3 BHK apartment in Kokapet:

| Area | Predicted Price |
|---:|---:|
| 800 | 73.42 |
| 1000 | 79.31 |
| 1200 | 79.31 |
| 1500 | 126.44 |
| 1800 | 141.35 |
| 2000 | 167.44 |
| 2500 | 233.63 |
| 3000 | 303.79 |

Observation: Predictions generally increase with area, but are not perfectly smooth.

## 2. Location Sensitivity

For an apartment with area 1800 and 3 BHK:

| Location | Predicted Price |
|---|---:|
| Kokapet | 141.35 |
| Narsingi | 128.34 |
| Manikonda | 127.01 |
| Kondapur | 123.32 |
| Nizampet | 105.61 |
| Shadnagar | 104.97 |
| Mirkhanpet | 104.97 |
| Bachupally | 104.74 |
| Ameenpur | 100.58 |
| Gachibowli | 92.46 |

Observation: Location changes the prediction.

## 3. BHK Sensitivity

For an apartment with area 1800 in Kokapet:

| BHK | Predicted Price |
|---:|---:|
| 1 | 117.27 |
| 2 | 127.79 |
| 3 | 141.35 |
| 4 | 134.66 |
| 5 | 161.12 |
| 6 | 161.12 |

Observation: Predictions generally increase with BHK, but exceptions exist.

## 4. Important Limitations

- Predictions are based on the available dataset.
- Price and area units are not verified.
- Tree-based predictions can be non-smooth.
- Different inputs can produce identical predictions.
- Sensitivity experiments do not prove real-world market accuracy.

## Conclusion

The model responds to area, location, and BHK changes.

Further validation is required before using predictions for real property valuation.
