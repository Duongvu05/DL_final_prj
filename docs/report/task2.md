## 2. Task 2 - Forecasting Multiple Consecutive Future Time Points

### 2.1. Problem Description

Task 2 forecasts five consecutive hourly values of the MT_235 electricity load. The dataset is the same ElectricityLoadDiagrams20112014 dataset described in Section 1.1 [22]. The raw data contain 15-minute electricity readings for 370 customers. We aggregate four readings into one hourly value by taking their mean. The target customer is MT_235.

The forecast origin is hour t. The five targets are the load values at t+1, t+2, t+3, t+4, and t+5. Thus, the model predicts the next five hours after the last hour in the input window.

The input is a chronological window of 168 hourly values. This covers one week before the forecast origin. The input also includes target features for the forecast hours. These features include calendar information and seasonal target information. The output is a five-step sequence of standardized residual forecasts.

The chronological split follows the procedure in Section 1.1. Task 2 contains 24,204 training windows, 5,256 validation windows, and 5,256 test windows. The row intervals are [0, 24544], [24544, 29804], and [29804, 35064] for train, validation, and test. Eight windows are removed because their target hours cross a split boundary. The training period ends at 2013-10-19 16:00:00. The validation period continues to 2014-05-26 20:00:00. The test period ends at 2015-01-01 00:00:00.

The main steps are as follows.

- Aggregate the raw readings into hourly values.
- Construct a 168-hour input window for each forecast origin.
- Compute the daily seasonal base for each target hour.
- Form standardized residual targets.
- Train the baselines and the attentive LSTM encoder-decoder.
- Evaluate all models over the five forecast steps.
- Compare errors by horizon and by operating condition.
- Test the registered Phase B variants.

For sequence-to-sequence forecasts, R², NSE, MAE, and RMSE are pooled over all test origins and all five forecast steps. We also report each metric by forecast step. R² and NSE use the same formula in this report.

EQ R² = NSE = 1 - SSE / SST

Therefore, the reported R² and NSE values are numerically identical. The squared Pearson correlation r² is a separate association measure. It does not measure the same quantity as R² or NSE.

### 2.2. Model Architecture and Design

The required neural model is a seasonal-residual attentive LSTM encoder-decoder. The model does not predict the load level directly. It predicts the residual above a daily seasonal base.

EQ r(t+k) = y(t+k) - y(t+k-24)

The input target values and residual targets are standardized using the training mean and standard deviation. The daily base is then added to the predicted residual after inverse scaling.

The encoder is a two-layer LSTM. It processes the 168-hour input sequence. The final hidden and cell states from the top encoder layer initialize the autoregressive decoder. The decoder uses an LSTMCell for each of the five output steps.

At step k, the decoder receives four types of information. The first is the previous standardized residual. The second is the target feature vector for hour t+k. This vector contains ten target features. The third is a learned embedding for the forecast horizon. The fourth is an attention context when attention is enabled.

The attention mechanism follows additive attention [4]. The decoder state before the update acts as the query. The encoder outputs act as keys and values. The attention scores are computed with a learned tanh layer. The resulting weights form a weighted context vector over the 168 input hours.

EQ scorel = vᵀ tanh(Wq q + Wk kl)

The decoder output layer maps the updated hidden state and the attention context to one standardized residual. The decoder is autoregressive during evaluation. During Phase 1 training, teacher forcing uses the true previous residual with probability 1.0 [28]. This setting means that the decoder receives the true residual during training, while evaluation uses its own previous prediction.

The residual design gives the neural model a strong seasonal reference. The recurrent component can focus on deviations from the daily pattern. The design also follows the general encoder-decoder approach used for sequence prediction [2, 3]. AdamW is used for optimization [15].

TABLE Table 7. Task 2 models and training settings

| Model | Design and main settings | Trainable parameters | Seeds |
| --- | --- | ---: | --- |
| persistence | Uses the value at the forecast origin | 0 | n/a |
| seasonal_daily | Uses the daily seasonal reference | 0 | n/a |
| seasonal_weekly | Uses the weekly seasonal reference | 0 | n/a |
| ridge | Linear ridge baseline | 70 | n/a |
| ridge_window | Window ridge baseline using the full input window | 880 | n/a |
| seq2seq | Two-layer LSTM residual encoder-decoder without attention | 76,945 | 3 |
| seq2seq_attention | Two-layer LSTM residual encoder-decoder with additive attention | 110,033 | 3 |
| b3_direct_heads | Direct decoder with five independent output heads | Not reported | 3 |
| b6_sched_sampling | Autoregressive decoder with scheduled sampling | Not reported | 3 |
| seq2seq_attention_3seed_average | Average of the three attentive model forecasts | Not applicable | 3 forecasts |
| blend_0.25_ridge_0.75_attention_average | Weighted average of ridge_window and the attentive forecast average | Not applicable | 3 forecasts |

The baseline set contains persistence, daily seasonal, weekly seasonal, ridge, and ridge_window models. The window ridge is the strongest practical baseline. The required neural comparison is the attentive LSTM encoder-decoder.

FIG fig_task2_arch | Figure 5. Architecture of the attentive LSTM encoder-decoder with residual outputs, horizon embeddings, calendar features, and decoder attention.

### 2.3. Experimental Results

Table 8 reports the pooled test results. The trained models use seeds 0, 1, and 2. Their results are mean ± sd over those seeds. Deterministic baselines are repeated in the three result runs and have zero standard deviation.

TABLE Table 8. Task 2 pooled test results over five forecast steps

| Model | Parameters | Seeds | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| persistence | 0 | n/a | -0.1326 ± 0.0000 | -0.1326 ± 0.0000 | 169.51 ± 0.00 | 248.64 ± 0.00 | 0.1879 ± 0.0000 |
| seasonal_daily | 0 | n/a | 0.8379 ± 0.0000 | 0.8379 ± 0.0000 | 49.82 ± 0.00 | 94.06 ± 0.00 | 0.8439 ± 0.0000 |
| seasonal_weekly | 0 | n/a | 0.7943 ± 0.0000 | 0.7943 ± 0.0000 | 65.18 ± 0.00 | 105.95 ± 0.00 | 0.8009 ± 0.0000 |
| ridge | 70 | n/a | 0.8854 ± 0.0000 | 0.8854 ± 0.0000 | 46.08 ± 0.00 | 79.08 ± 0.00 | 0.8855 ± 0.0000 |
| ridge_window | 880 | n/a | 0.9083 ± 0.0000 | 0.9083 ± 0.0000 | 40.97 ± 0.00 | 70.76 ± 0.00 | 0.9085 ± 0.0000 |
| seq2seq | 76,945 | 3 | 0.9011 ± 0.0037 | 0.9011 ± 0.0037 | 43.73 ± 0.81 | 73.45 ± 1.38 | 0.9028 ± 0.0038 |
| seq2seq_attention | 110,033 | 3 | 0.9006 ± 0.0023 | 0.9006 ± 0.0023 | 45.00 ± 0.79 | 73.66 ± 0.85 | 0.9047 ± 0.0021 |

Among the base models, the window ridge gives the best test performance. It reaches an RMSE of 70.76 kW and an MAE of 40.97 kW. The attentive model reaches an RMSE of 73.66 ± 0.85 kW. The non-attentive encoder-decoder performs slightly better than the attentive model on the pooled test RMSE, with 73.45 ± 1.38 kW.

The neural models still improve substantially over persistence and the weekly seasonal baseline. However, they do not improve on the window ridge in the test period. The attentive LSTM is therefore the required neural model, but it is not the overall winner.

TABLE Table 9. Task 2 pooled validation results over five forecast steps

| Model | Parameters | Seeds | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| persistence | 0 | n/a | -0.1385 ± 0.0000 | -0.1385 ± 0.0000 | 200.56 ± 0.00 | 304.66 ± 0.00 | 0.1856 ± 0.0000 |
| seasonal_daily | 0 | n/a | 0.8296 ± 0.0000 | 0.8296 ± 0.0000 | 56.91 ± 0.00 | 117.86 ± 0.00 | 0.8369 ± 0.0000 |
| seasonal_weekly | 0 | n/a | 0.7248 ± 0.0000 | 0.7248 ± 0.0000 | 81.83 ± 0.00 | 149.79 ± 0.00 | 0.7433 ± 0.0000 |
| ridge | 70 | n/a | 0.8782 ± 0.0000 | 0.8782 ± 0.0000 | 55.46 ± 0.00 | 99.67 ± 0.00 | 0.8782 ± 0.0000 |
| ridge_window | 880 | n/a | 0.9043 ± 0.0000 | 0.9043 ± 0.0000 | 49.44 ± 0.00 | 88.32 ± 0.00 | 0.9045 ± 0.0000 |
| seq2seq | 76,945 | 3 | 0.9130 ± 0.0037 | 0.9130 ± 0.0037 | 49.18 ± 0.79 | 84.20 ± 1.78 | 0.9133 ± 0.0038 |
| seq2seq_attention | 110,033 | 3 | 0.9124 ± 0.0013 | 0.9124 ± 0.0013 | 50.27 ± 0.80 | 84.52 ± 0.63 | 0.9135 ± 0.0003 |

The validation split shows a different ordering. Both neural encoder-decoder variants outperform the window ridge. The non-attentive model has a validation RMSE of 84.20 kW. The attentive model has a validation RMSE of 84.52 kW. The window ridge has a validation RMSE of 88.32 kW.

This difference does not continue into the test period. The validation and test periods have different load distributions and seasonal conditions. The validation period has a mean load of 738.2 kW and a standard deviation of 285.4 kW. The test period has a mean load of 746.1 kW and a standard deviation of 233.7 kW. The test period is less variable by this measure.

TABLE Table 10. Task 2 test RMSE by forecast horizon

| Model | Parameters | Seeds | h1 | h2 | h3 | h4 | h5 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| persistence | 0 | n/a | 125.4 | 199.6 | 253.4 | 291.9 | 322.7 |
| seasonal_daily | 0 | n/a | 94.0 | 94.0 | 94.1 | 94.1 | 94.1 |
| seasonal_weekly | 0 | n/a | 105.9 | 105.9 | 105.9 | 105.9 | 105.9 |
| ridge | 70 | n/a | 71.4 | 79.1 | 81.2 | 81.7 | 81.6 |
| ridge_window | 880 | n/a | 57.1 | 68.8 | 74.1 | 75.8 | 76.3 |
| seq2seq | 76,945 | 3 | 61.4 | 71.1 | 75.9 | 78.0 | 79.3 |
| seq2seq_attention | 110,033 | 3 | 60.9 | 70.6 | 75.9 | 78.9 | 80.4 |

TABLE Table 11. Task 2 test MAE by forecast horizon

| Model | Parameters | Seeds | h1 | h2 | h3 | h4 | h5 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| persistence | 0 | n/a | 74.2 | 128.0 | 175.3 | 217.4 | 252.6 |
| seasonal_daily | 0 | n/a | 49.7 | 49.8 | 49.8 | 49.9 | 49.9 |
| seasonal_weekly | 0 | n/a | 65.2 | 65.2 | 65.2 | 65.2 | 65.2 |
| ridge | 70 | n/a | 43.7 | 46.5 | 46.9 | 46.8 | 46.5 |
| ridge_window | 880 | n/a | 33.5 | 39.7 | 42.8 | 44.3 | 44.6 |
| seq2seq | 76,945 | 3 | 36.0 | 42.0 | 45.3 | 47.0 | 48.3 |
| seq2seq_attention | 110,033 | 3 | 36.3 | 42.5 | 46.5 | 49.1 | 50.5 |

The horizon results show error growth for most models. Persistence deteriorates rapidly after the first step. The window ridge remains the strongest model at every horizon. The attentive model is close to the window ridge at h1, but the gap increases at later horizons.

TABLE Table 12. Task 2 test R² and NSE by forecast horizon

| Model | Parameters | Seeds | h1 | h2 | h3 | h4 | h5 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| persistence | 0 | n/a | 0.7118 | 0.2700 | -0.1764 | -0.5602 | -0.9068 |
| seasonal_daily | 0 | n/a | 0.8381 | 0.8379 | 0.8378 | 0.8378 | 0.8378 |
| seasonal_weekly | 0 | n/a | 0.7942 | 0.7943 | 0.7944 | 0.7945 | 0.7945 |
| ridge | 70 | n/a | 0.9066 | 0.8854 | 0.8793 | 0.8779 | 0.8780 |
| ridge_window | 880 | n/a | 0.9403 | 0.9133 | 0.8995 | 0.8948 | 0.8935 |
| seq2seq | 76,945 | 3 | 0.9309 | 0.9074 | 0.8943 | 0.8884 | 0.8847 |
| seq2seq_attention | 110,033 | 3 | 0.9320 | 0.9087 | 0.8945 | 0.8861 | 0.8817 |

Each horizon in Table 12 uses its own target mean when computing R² and NSE. The values show that the window ridge explains more variance at every horizon. The attentive model remains close at the first two horizons, then falls below the window ridge at h3, h4, and h5.

FIG fig_task2_horizon | Figure 6. Test RMSE and MAE for the five forecast horizons across the Task 2 models.

FIG fig_task2_forecast | Figure 7. Example test forecasts showing the observed load and the five-step predictions from the main models.

FIG fig_task2_attn | Figure 8. Decoder attention weights over the 168 input hours for each of the five forecast horizons.

Phase B experiments tested three registered modifications. The trained Phase B Task 2 variants used three seeds. The forecast average and the blend combined three seed forecasts. The keep rules were defined before these results were evaluated.

The first modification averaged the three attentive model forecasts and blended them with the window ridge. The ridge weight was 0.25 and the attentive forecast weight was 0.75. The blend achieved a test RMSE of 70.74 kW. This is only 0.02 kW below the window ridge. The registered rule required a gain of at least 1 kW. The blend was not kept.

The second modification replaced the autoregressive decoder with five direct output heads. Its pooled test RMSE was 73.75 ± 0.77 kW. The pooled gain rule was not met.

The third modification used scheduled sampling. Its test RMSE was 73.39 ± 0.27 kW. This exploratory result was 0.27 kW lower than the attentive model. The registered rule required at least 1 kW. This variant was not kept.

TABLE Table 13. Phase B Task 2 attempts and registered outcomes

| Variant | Parameters | Seeds | Validation RMSE kW | Test RMSE kW | Registered outcome |
| --- | --- | --- | ---: | ---: | --- |
| seq2seq_attention_3seed_average | Not applicable | 3 forecasts | 82.94 | 72.59 | Reference forecast average |
| blend_0.25_ridge_0.75_attention_average | Not applicable | 3 forecasts | 82.54 | 70.74 | Not kept |
| b3_direct_heads | Not reported | 3 | 84.96 ± 0.99 | 73.75 ± 0.77 | Not kept |
| b6_sched_sampling | Not reported | 3 | 84.47 ± 0.76 | 73.39 ± 0.27 | Not kept |

The average rows in Table 13 each represent one computed result from three seed forecasts. The per-seed mean pooled test RMSE of the attentive model is 73.66 ± 0.85 kW. This is the mean and standard deviation of the three separately trained models. The RMSE of 72.59 kW is different. It is the result of averaging the three seed forecasts first and then computing one pooled RMSE. Forecast averaging can reduce errors that differ across seeds, so these two values should not be treated as the same statistic.

The conditional analysis compares the attentive forecast average with the window ridge. The mean difference is computed as deep model squared error minus ridge squared error. Negative values favor the deep model. Confidence intervals use block bootstrap sampling [19]. They measure uncertainty from image or time-window sampling. They do not measure training-seed uncertainty.

On validation, the deep model wins in the morning period and under high volatility. It also wins in the winter season. The morning result has a mean MSE difference of -2,865 kW² with a 95 percent interval from -6,127 to -413 kW². The high-volatility result has a mean difference of -2,355 kW² with an interval from -5,408 to -47 kW². The winter result has a mean difference of -2,626 kW² with an interval from -5,899 to -80 kW².

On the test period, the window ridge wins across many daytime conditions. It wins in the evening, during summer and autumn, and in several high-load and high-deviation groups. The test difference for the full first horizon also favors the window ridge. The test period contains lower overall variability than the validation period, which may reduce the value of the nonlinear correction learned by the deep model.

The reported conditional comparisons do not establish a holiday advantage. The bootstrap intervals for the reported conditions are interpreted as exploratory evidence rather than confirmation.

TABLE Table 14. Selected conditional comparisons between the attentive forecast average and the window ridge

| Split and condition | Deep parameters | Ridge parameters | Seeds | Winner | Deep RMSE kW | Ridge RMSE kW | MSE difference with 95 percent interval |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| Validation morning | 110,033 | 880 | 3 | Deep | 107.8 | 120.4 | -2,865 with interval -6,127 to -413 |
| Validation high volatility | 110,033 | 880 | 3 | Deep | 98.0 | 109.4 | -2,355 with interval -5,408 to -47 |
| Validation winter | 110,033 | 880 | 3 | Deep | 96.9 | 109.6 | -2,626 with interval -5,899 to -80 |
| Test first horizon | 110,033 | 880 | 3 | Ridge | 60.4 | 57.1 | 389 with interval 117 to 804 |
| Test evening | 110,033 | 880 | 3 | Ridge | 70.4 | 65.7 | 637 with interval 95 to 1,443 |
| Test summer | 110,033 | 880 | 3 | Ridge | 51.6 | 50.0 | 158 with interval 51 to 266 |
| Test autumn | 110,033 | 880 | 3 | Ridge | 64.2 | 59.1 | 625 with interval 141 to 1,192 |

FIG fig_task2_cond | Figure 9. Conditional MSE differences between the attentive model and the window ridge with 95 percent bootstrap intervals.

FIG fig_task2_days | Figure 10. Per-day RMSE for the window ridge and attentive model on test days with the largest gap.

The test days with the largest model gap account for a concentrated part of the overall difference between the window ridge and the attentive model. This result suggests that the average test gap is not uniform across all days. It depends on the operating regime and calendar period.

Overall, the window ridge is the best kept base model on the test period. The attentive LSTM encoder-decoder is the required neural model and provides a useful conditional comparison. It performs better than the window ridge on the validation split and in selected validation regimes. It does not provide a confirmed test improvement. The Phase B changes also fail their registered keep rules. Future work could examine holiday awareness because the conditional analysis shows a directional holiday pattern, but the present results do not establish a reliable holiday advantage.