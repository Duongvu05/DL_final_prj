## 2. Task 2 - Forecasting Multiple Consecutive Future Time Points

### 2.1. Problem Description

Task 2 forecasts five consecutive hourly values of the MT_235 electricity load. The data come from the ElectricityLoadDiagrams20112014 dataset [19]. The raw data contain 15-minute readings for 370 customers. We aggregate four readings into one hourly value by taking their mean.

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

During training, teacher forcing uses the true previous residual with probability 1.0 [25]. During evaluation, the decoder uses its own previous prediction. The residual design gives the recurrent model a seasonal reference and focuses learning on deviations from the daily pattern. The architecture follows the encoder-decoder approach for sequence prediction [2, 3]. AdamW is used for optimization [15].

TABLE Table 7. Task 2 models. Each row is one model with its design and trainable parameters.

| Model | Design | Trainable parameters |
| --- | --- | ---: |
| Persistence | Uses the value at the forecast origin | 0 |
| Seasonal daily | Uses the daily seasonal reference | 0 |
| Seasonal weekly | Uses the weekly seasonal reference | 0 |
| Seasonal ridge regression [28] | Linear ridge baseline | 70 |
| Window ridge regression [28] | Ridge model using the full input window | 880 |
| LSTM encoder-decoder [3] | Two-layer LSTM residual encoder-decoder without attention | 76,945 |
| LSTM encoder-decoder with attention [4] | Two-layer LSTM residual encoder-decoder with additive attention | 110,033 |

The baseline set contains persistence, seasonal daily, seasonal weekly, Seasonal ridge regression [28], and Window ridge regression [28] models. Window ridge regression [28] is the strongest practical baseline. The required neural comparison is the LSTM encoder-decoder with attention [4].

FIG fig_task2_arch | Figure 5. Task 2 LSTM encoder-decoder with attention. The encoder reads the 168-hour window. The decoder runs five steps for t+1 to t+5. Each step attends over the encoder states and outputs a residual that is added to the daily seasonal base.

### 2.3. Experimental Results

For neural models, the tables report the best of the training runs, while deterministic baselines have a single result.

TABLE Table 8. Task 2 test results pooled over the five steps t+1 to t+5. Higher R², NSE and Pearson r² are better. Lower MAE and RMSE in kW are better.

| Model | Parameters | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- |
| Persistence | 0 | -0.1326 | -0.1326 | 169.51 | 248.64 | 0.1879 |
| Seasonal daily | 0 | 0.8379 | 0.8379 | 49.82 | 94.06 | 0.8439 |
| Seasonal weekly | 0 | 0.7943 | 0.7943 | 65.18 | 105.95 | 0.8009 |
| Seasonal ridge regression [28] | 70 | 0.8854 | 0.8854 | 46.08 | 79.08 | 0.8855 |
| Window ridge regression [28] | 880 | 0.9083 | 0.9083 | 40.97 | 70.76 | 0.9085 |
| LSTM encoder-decoder [3] | 76,945 | 0.9041 | 0.9041 | 42.82 | 72.34 | 0.9042 |
| LSTM encoder-decoder with attention [4] | 110,033 | 0.9032 | 0.9032 | 44.22 | 72.69 | 0.9058 |

Window ridge regression [28] gives the best test performance. It reaches an RMSE of 70.76 kW and an MAE of 40.97 kW. The LSTM encoder-decoder with attention [4] reaches an RMSE of 72.69 kW. The LSTM encoder-decoder [3] performs slightly better than the attentive model on pooled test RMSE, with 72.34 kW.

The neural models improve substantially over persistence and the seasonal weekly baseline. They do not improve on Window ridge regression [28] during the test period. The LSTM encoder-decoder with attention [4] is therefore the required neural model, but it is not the overall winner.

TABLE Table 9. Task 2 validation results pooled over the five steps t+1 to t+5. The columns read as in Table 8.

| Model | Parameters | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- |
| Persistence | 0 | -0.1385 | -0.1385 | 200.56 | 304.66 | 0.1856 |
| Seasonal daily | 0 | 0.8296 | 0.8296 | 56.91 | 117.86 | 0.8369 |
| Seasonal weekly | 0 | 0.7248 | 0.7248 | 81.83 | 149.79 | 0.7433 |
| Seasonal ridge regression [28] | 70 | 0.8782 | 0.8782 | 55.46 | 99.67 | 0.8782 |
| Window ridge regression [28] | 880 | 0.9043 | 0.9043 | 49.44 | 88.32 | 0.9045 |
| LSTM encoder-decoder [3] | 76,945 | 0.9096 | 0.9096 | 48.87 | 85.84 | 0.9097 |
| LSTM encoder-decoder with attention [4] | 110,033 | 0.9128 | 0.9128 | 49.84 | 84.31 | 0.9132 |

The validation ordering differs from the test ordering. Both neural models outperform Window ridge regression [28] on validation RMSE. The LSTM encoder-decoder [3] reaches 85.84 kW, the attentive model reaches 84.31 kW, and Window ridge regression [28] reaches 88.32 kW.

Figure 6 shows the test RMSE and MAE for each forecast horizon. Window ridge regression [28] is strongest across the forecast horizons.

FIG fig_task2_horizon | Figure 6. Task 2 test error by forecast step. The horizontal axis is the step from t+1 to t+5. Lower is better for (a) RMSE and (b) MAE. Higher is better for (c) R², which equals NSE. Each line is one model.

FIG fig_task2_forecast | Figure 7. Task 2 example forecasts for t+2. (a) covers one test week and (b) one test day. The black line is the observed load and the colored lines are the model forecasts.

FIG fig_task2_attn | Figure 8. Task 2 decoder attention. Rows are the forecast steps t+1 to t+5 and the horizontal axis is the number of hours before the forecast origin. Darker cells receive more attention.

The conditional analysis compares squared errors from the attentive forecast average and Window ridge regression [28]. Negative differences favor the attentive model.

On validation, the attentive model performs better in the morning, under high volatility, and in winter. On test, Window ridge regression [28] performs better at the first horizon, in the evening, and during summer and autumn. The results suggest that model performance depends on the operating regime and calendar period.

TABLE Table 10. Task 2 results by condition. Each row is one split and one condition. The winner has the lower RMSE. A negative MSE difference favors the attentive model.

| Split and condition | Attentive parameters | Ridge parameters | Winner | Attentive RMSE kW | Ridge RMSE kW | MSE difference (kW²) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Validation morning | 110,033 | 880 | Attentive model | 107.8 | 120.4 | -2,865 |
| Validation high volatility | 110,033 | 880 | Attentive model | 98.0 | 109.4 | -2,355 |
| Validation winter | 110,033 | 880 | Attentive model | 96.9 | 109.6 | -2,626 |
| Test first horizon | 110,033 | 880 | Ridge | 60.4 | 57.1 | 389 |
| Test evening | 110,033 | 880 | Ridge | 70.4 | 65.7 | 637 |
| Test summer | 110,033 | 880 | Ridge | 51.6 | 50.0 | 158 |
| Test autumn | 110,033 | 880 | Ridge | 64.2 | 59.1 | 625 |

FIG fig_task2_days | Figure 10. Task 2 test days with the largest error gap. Each pair of bars gives the daily RMSE of Window ridge regression [28] and the attentive model. The label under a pair gives the date and the day type.

The test days with the largest model gap show that the difference is not uniform across all days. It depends on the operating regime and calendar period.

Overall, Window ridge regression [28] is the best practical model on the test period. The LSTM encoder-decoder with attention [4] is the required neural model. It performs better than Window ridge regression [28] on validation and in selected validation regimes. It does not provide a confirmed test improvement.