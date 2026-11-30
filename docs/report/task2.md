## 2. Task 2 - Forecasting Multiple Consecutive Future Time Points

### 2.1. Problem Description

Task 2 forecasts five consecutive hourly values of the MT_235 electricity load. The data come from the ElectricityLoadDiagrams20112014 dataset [22]. The raw data contain 15-minute readings for 370 customers. We aggregate four readings into one hourly value by taking their mean.

The forecast origin is hour t. The targets are t+1, t+2, t+3, t+4, and t+5. The input is a chronological window of 168 hourly values, which covers one week before the forecast origin. It also includes calendar and seasonal target features for the forecast hours. The output is a five-step sequence of standardized residual forecasts.

Task 2 contains 24,204 training windows, 5,256 validation windows, and 5,256 test windows. The row intervals are [0, 24544], [24544, 29804], and [29804, 35064]. Eight windows are removed because their target hours cross a split boundary. The training period ends at 2013-10-19 16:00:00. The validation period continues to 2014-05-26 20:00:00. The test period ends at 2015-01-01 00:00:00.

For sequence-to-sequence forecasts, R², NSE, MAE, and RMSE are pooled over all test origins and all five forecast steps. We also evaluate performance by forecast step. R² and NSE use the same formula in this report.

EQ R² = NSE = 1 - SSE / SST

Therefore, R² and NSE are numerically identical. The squared Pearson correlation r² is reported separately as an association measure.

### 2.2. Model Architecture and Design

The required neural model is an LSTM encoder-decoder with attention [3, 4]. It predicts the residual above a daily seasonal base rather than the load level directly.

EQ r(t+k) = y(t+k) - y(t+k-24)

The target values and residual targets are standardized using the training mean and standard deviation. After inverse scaling, the predicted residual is added to the daily base.

The encoder is a two-layer LSTM that processes the 168-hour input sequence. The final hidden and cell states from the top encoder layer initialize the autoregressive decoder. The decoder uses an LSTMCell for each of the five output steps.

At each step, the decoder receives the previous standardized residual, the target feature vector, a learned forecast-horizon embedding, and an attention context. The target feature vector contains ten features. The attention mechanism follows additive attention [4]. The decoder state before the update acts as the query. The encoder outputs act as keys and values.

EQ scoreₗ = vᵀ tanh(Wq q + Wk kₗ)

The attention weights form a weighted context vector over the 168 input hours. The output layer maps the updated decoder state and attention context to one standardized residual.

During training, teacher forcing uses the true previous residual with probability 1.0 [28]. During evaluation, the decoder uses its own previous prediction. The residual design gives the recurrent model a seasonal reference and focuses learning on deviations from the daily pattern. The architecture follows the encoder-decoder approach for sequence prediction [2, 3]. AdamW is used for optimization [15].

TABLE Table 7. Task 2 models and parameter counts

| Model | Design | Trainable parameters | Seeds |
| --- | --- | ---: | --- |
| persistence | Uses the value at the forecast origin | 0 | n/a |
| seasonal daily | Uses the daily seasonal reference | 0 | n/a |
| seasonal weekly | Uses the weekly seasonal reference | 0 | n/a |
| Seasonal ridge regression [31] | Linear ridge baseline | 70 | n/a |
| Window ridge regression [31] | Ridge model using the full input window | 880 | n/a |
| LSTM encoder-decoder [3] | Two-layer LSTM residual encoder-decoder without attention | 76,945 | 3 |
| LSTM encoder-decoder with attention [4] | Two-layer LSTM residual encoder-decoder with additive attention | 110,033 | 3 |

The baseline set contains persistence, seasonal daily, seasonal weekly, Seasonal ridge regression [31], and Window ridge regression [31] models. Window ridge regression [31] is the strongest practical baseline. The required neural comparison is the LSTM encoder-decoder with attention [4].

FIG fig_task2_arch | Figure 5. Architecture of the attentive LSTM encoder-decoder with residual outputs, horizon embeddings, calendar features, and decoder attention.

### 2.3. Experimental Results

The neural models use seeds 0, 1, and 2. Their results are mean ± sd over these seeds. Deterministic baselines have zero standard deviation.

TABLE Table 8. Task 2 pooled test results over five forecast steps

| Model | Parameters | Seeds | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| persistence | 0 | n/a | -0.1326 ± 0.0000 | -0.1326 ± 0.0000 | 169.51 ± 0.00 | 248.64 ± 0.00 | 0.1879 ± 0.0000 |
| seasonal daily | 0 | n/a | 0.8379 ± 0.0000 | 0.8379 ± 0.0000 | 49.82 ± 0.00 | 94.06 ± 0.00 | 0.8439 ± 0.0000 |
| seasonal weekly | 0 | n/a | 0.7943 ± 0.0000 | 0.7943 ± 0.0000 | 65.18 ± 0.00 | 105.95 ± 0.00 | 0.8009 ± 0.0000 |
| Seasonal ridge regression [31] | 70 | n/a | 0.8854 ± 0.0000 | 0.8854 ± 0.0000 | 46.08 ± 0.00 | 79.08 ± 0.00 | 0.8855 ± 0.0000 |
| Window ridge regression [31] | 880 | n/a | 0.9083 ± 0.0000 | 0.9083 ± 0.0000 | 40.97 ± 0.00 | 70.76 ± 0.00 | 0.9085 ± 0.0000 |
| LSTM encoder-decoder [3] | 76,945 | 3 | 0.9011 ± 0.0037 | 0.9011 ± 0.0037 | 43.73 ± 0.81 | 73.45 ± 1.38 | 0.9028 ± 0.0038 |
| LSTM encoder-decoder with attention [4] | 110,033 | 3 | 0.9006 ± 0.0023 | 0.9006 ± 0.0023 | 45.00 ± 0.79 | 73.66 ± 0.85 | 0.9047 ± 0.0021 |

Window ridge regression [31] gives the best test performance. It reaches an RMSE of 70.76 kW and an MAE of 40.97 kW. The LSTM encoder-decoder with attention [4] reaches an RMSE of 73.66 ± 0.85 kW. The LSTM encoder-decoder [3] performs slightly better than the attentive model on pooled test RMSE, with 73.45 ± 1.38 kW.

The neural models improve substantially over persistence and the seasonal weekly baseline. They do not improve on Window ridge regression [31] during the test period. The LSTM encoder-decoder with attention [4] is therefore the required neural model, but it is not the overall winner.

TABLE Table 9. Task 2 pooled validation results over five forecast steps

| Model | Parameters | Seeds | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| persistence | 0 | n/a | -0.1385 ± 0.0000 | -0.1385 ± 0.0000 | 200.56 ± 0.00 | 304.66 ± 0.00 | 0.1856 ± 0.0000 |
| seasonal daily | 0 | n/a | 0.8296 ± 0.0000 | 0.8296 ± 0.0000 | 56.91 ± 0.00 | 117.86 ± 0.00 | 0.8369 ± 0.0000 |
| seasonal weekly | 0 | n/a | 0.7248 ± 0.0000 | 0.7248 ± 0.0000 | 81.83 ± 0.00 | 149.79 ± 0.00 | 0.7433 ± 0.0000 |
| Seasonal ridge regression [31] | 70 | n/a | 0.8782 ± 0.0000 | 0.8782 ± 0.0000 | 55.46 ± 0.00 | 99.67 ± 0.00 | 0.8782 ± 0.0000 |
| Window ridge regression [31] | 880 | n/a | 0.9043 ± 0.0000 | 0.9043 ± 0.0000 | 49.44 ± 0.00 | 88.32 ± 0.00 | 0.9045 ± 0.0000 |
| LSTM encoder-decoder [3] | 76,945 | 3 | 0.9130 ± 0.0037 | 0.9130 ± 0.0037 | 49.18 ± 0.79 | 84.20 ± 1.78 | 0.9133 ± 0.0038 |
| LSTM encoder-decoder with attention [4] | 110,033 | 3 | 0.9124 ± 0.0013 | 0.9124 ± 0.0013 | 50.27 ± 0.80 | 84.52 ± 0.63 | 0.9135 ± 0.0003 |

The validation ordering differs from the test ordering. Both neural models outperform Window ridge regression [31] on validation RMSE. The LSTM encoder-decoder [3] reaches 84.20 kW, the attentive model reaches 84.52 kW, and Window ridge regression [31] reaches 88.32 kW.

The validation period has a mean load of 738.2 kW and a standard deviation of 285.4 kW. The test period has a mean load of 746.1 kW and a standard deviation of 233.7 kW. The lower test variability may reduce the value of the nonlinear correction learned by the neural models.

Figure 6 shows the test RMSE and MAE for each forecast horizon. Window ridge regression [31] is strongest at every horizon. The attentive model has an RMSE of 60.9 at h1 compared with 57.1 for Window ridge regression [31]. At h5, the values are 80.4 and 76.3. The gap therefore increases at later horizons.

FIG fig_task2_horizon | Figure 6. Test RMSE and MAE for the five forecast horizons across the Task 2 models.

FIG fig_task2_forecast | Figure 7. Example test forecasts showing the observed load and the five-step predictions from the main models.

FIG fig_task2_attn | Figure 8. Decoder attention weights over the 168 input hours for each of the five forecast horizons.

Additional experiments tested a three-seed attentive forecast average, a blend with Window ridge regression [31], direct output heads, and scheduled sampling. The blend reached 70.74 kW, which is only 0.02 kW below Window ridge regression [31]. Direct heads reached 73.75 ± 0.77 kW. Scheduled sampling reached 73.39 ± 0.27 kW. These alternatives did not beat Window ridge regression [31] in a practically meaningful way.

The conditional analysis compares squared errors from the attentive forecast average and Window ridge regression [31]. Negative differences favor the attentive model. The intervals use block bootstrap sampling [19]. They measure uncertainty from time-window sampling and do not measure training-seed uncertainty.

On validation, the attentive model performs better in the morning, under high volatility, and in winter. On test, Window ridge regression [31] performs better in the evening, during summer and autumn, and in several high-load and high-deviation groups. The results suggest that model performance depends on the operating regime and calendar period. They do not establish a reliable holiday advantage.

TABLE Table 10. Selected conditional comparisons between the attentive forecast average and Window ridge regression

| Split and condition | Attentive parameters | Ridge parameters | Seeds | Winner | Attentive RMSE kW | Ridge RMSE kW | MSE difference with 95 percent interval |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| Validation morning | 110,033 | 880 | 3 | Attentive model | 107.8 | 120.4 | -2,865 with interval -6,127 to -413 |
| Validation high volatility | 110,033 | 880 | 3 | Attentive model | 98.0 | 109.4 | -2,355 with interval -5,408 to -47 |
| Validation winter | 110,033 | 880 | 3 | Attentive model | 96.9 | 109.6 | -2,626 with interval -5,899 to -80 |
| Test first horizon | 110,033 | 880 | 3 | Ridge | 60.4 | 57.1 | 389 with interval 117 to 804 |
| Test evening | 110,033 | 880 | 3 | Ridge | 70.4 | 65.7 | 637 with interval 95 to 1,443 |
| Test summer | 110,033 | 880 | 3 | Ridge | 51.6 | 50.0 | 158 with interval 51 to 266 |
| Test autumn | 110,033 | 880 | 3 | Ridge | 64.2 | 59.1 | 625 with interval 141 to 1,192 |

FIG fig_task2_cond | Figure 9. Conditional MSE differences between the attentive model and Window ridge regression [31] with 95 percent bootstrap intervals.

FIG fig_task2_days | Figure 10. Per-day RMSE for Window ridge regression [31] and the attentive model on test days with the largest gap.

The test days with the largest model gap account for a concentrated part of the overall difference. The gap is therefore not uniform across all days. It depends on the operating regime and calendar period.

Overall, Window ridge regression [31] is the best practical model on the test period. The LSTM encoder-decoder with attention [4] is the required neural model. It performs better than Window ridge regression [31] on validation and in selected validation regimes. It does not provide a confirmed test improvement.