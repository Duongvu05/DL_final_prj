## 2. Task 2 - Forecasting Multiple Consecutive Future Time Points

This report covers Task 2 and Task 3.

### 2.1. Dataset Description

This task uses the ElectricityLoadDiagrams20112014 dataset from the UCI Machine Learning Repository [13]. The raw file is `LD2011_2014.txt`. It contains electricity load measurements from 370 customers. Each customer attribute is named from MT_001 to MT_370. The reported unit is kW per 15-minute interval.

The raw file contains 140256 observations from 2011-01-01 00:15:00 to 2015-01-01 00:00:00. It uses semicolon separators and decimal commas. The first column contains quoted timestamps.

The data were aggregated to hourly resolution. Each hourly value is the mean of four 15-minute readings in the interval (h-1, h]. The resulting dataset contains 35064 rows from 2011-01-01 01:00:00 to 2015-01-01 00:00:00.

The audit found no missing values, negative values, or duplicate timestamps. A total of 212 clients had structural leading zeros. A separate train-only audit identified 155 stable clients. This diagnostic group was not used by the models.

Daylight-saving-time rows were kept and marked by the `dst_flag` calendar feature. These rows contain UCI readings with variable numbers of contributing readings.

The target is `MT_235`, the `pred_column` specified by the course task. It is live during the full period and is not zero-heavy. Across all hourly rows, its mean is 791.87 kW, its standard deviation is 276.62 kW, its minimum is 4.56 kW, and its maximum is 1495.29 kW. It has no zero hours. Training statistics were used for scaling.

TABLE Table 2. Electricity dataset attributes. Each row gives one property of the raw file or one count from the data audit.

| Attribute | Value |
| --- | --- |
| Dataset | ElectricityLoadDiagrams20112014 |
| Raw file | LD2011_2014.txt |
| Raw observations | 140256 |
| Raw frequency | 15 minutes |
| Hourly observations | 35064 |
| Hourly frequency | Mean of four readings |
| Number of attributes | 370 |
| Attribute names | MT_001 to MT_370 |
| Measurement unit | kW per 15 minutes in the UCI source |
| Missing values | 0 |
| Negative values | 0 |
| Duplicate timestamps | 0 |
| Structural leading-zero clients | 212 |
| Stable clients in diagnostic audit | 155 |
| Target variable | MT_235 |
| Target mean | 791.87 kW |
| Target standard deviation | 276.62 kW |
| Target minimum | 4.56 kW |
| Target maximum | 1495.29 kW |
| Target zero hours | 0 |

The forecasting design uses a chronological split. Each input contains 168 hourly values, which represent one week. The five targets are the hours t+1 to t+5 after origin t. Only windows whose target hours cross a split boundary were removed. Inputs may reach into an earlier split. Eight windows were removed because their target hours crossed a split boundary. The first 335 rows cannot be forecast origins because the oldest input hour also needs its value 168 hours earlier, giving 167 + 168 = 335.

FIG fig_timeline | Figure 2. Task 2 chronological split. The horizontal axis is the hourly row index, and the colored blocks show the train, validation, and test periods with each period's count of input windows.

TABLE Table 3. Task 2 chronological splits. Each row gives one split with its half-open row interval, time period, and number of input windows.

| Subset | Row interval | Time period | Windows |
| --- | --- | --- | ---: |
| Train | [0, 24544) | 2011-01-01 01:00:00 to 2013-10-19 16:00:00 | 24204 |
| Validation | [24544, 29804) | 2013-10-19 17:00:00 to 2014-05-26 20:00:00 | 5256 |
| Test | [29804, 35064) | 2014-05-26 21:00:00 to 2015-01-01 00:00:00 | 5256 |

FIG fig_dataset_overview | Figure 3. MT_235 load patterns. The panels show two weeks of hourly load, mean load by hour for weekdays and weekends, and autocorrelation with peaks at 24 and 168 hours.

### 2.2. Problem Description

Task 2 forecasts five consecutive hourly values of the MT_235 electricity load. The forecast origin is hour t. The targets are t+1, t+2, t+3, t+4, and t+5. The input is a chronological window of 168 hourly values with calendar and seasonal target features for the forecast hours. The output is a five-step sequence of standardized residual forecasts.

For sequence-to-sequence forecasts, MAE and RMSE pool errors over all N forecast origins and all five steps. R² and NSE also pool over all origins and steps. Here, yᵢₖ is the target and ŷᵢₖ is the forecast for origin i and step k. The mean ȳ is calculated over all targets in the evaluated split.

EQ MAE = (1 / 5N) Σᵢ Σₖ |yᵢₖ - ŷᵢₖ|

EQ RMSE = √((1 / 5N) Σᵢ Σₖ (yᵢₖ - ŷᵢₖ)²)

EQ R² = NSE = 1 - Σᵢ Σₖ (yᵢₖ - ŷᵢₖ)² / Σᵢ Σₖ (yᵢₖ - ȳ)²

The sums cover the N origins and five forecast steps. On the test split, N is 5,256, so MAE and RMSE average over 26,280 values. An NSE of 1 is a perfect forecast, while 0 equals predicting the observed mean [10]. Figure 6 reports per-step scores using each step's own targets. Pooled R² is not the mean of per-step R². The squared Pearson correlation r² is reported separately as an association measure.

### 2.3. Model Architecture and Design

SR-LSTM is our proposed Seasonal-Residual LSTM encoder-decoder. It follows the sequence-to-sequence LSTM architecture [3]. It predicts the residual above a daily seasonal base rather than the load level directly.

EQ r(t+k) = y(t+k) - y(t+k-24)

The residual is standardized with its train mean and standard deviation. After inverse scaling, the predicted residual is added to the daily base. The target load and input load channels are standardized using training statistics.

The input has 168 hours by 11 channels. It contains the standardized load y(s), its values 24, 48, and 168 hours earlier, and seven calendar features of s.

The design has three main elements. It uses a residual target over the daily seasonal base. It provides target-hour calendar and seasonal features and a learned forecast-horizon embedding at each decoder step. It uses an autoregressive decoder for the five forecast steps.

The encoder is a two-layer LSTM that processes the 168-hour input sequence. The final hidden and cell states from the top encoder layer initialize the autoregressive decoder. The decoder uses an LSTMCell for each of the five output steps.

At each decoder step, the input contains the previous standardized residual, the target-hour feature vector, and a learned forecast-horizon embedding. The target feature vector contains seven calendar features of the target hour and the standardized loads 24, 48, and 168 hours before it. The output layer maps the decoder state to one standardized residual.

During training, teacher forcing uses the true previous residual with probability 1.0 [18]. During evaluation, the decoder uses its own previous prediction. The residual design gives the recurrent model a seasonal reference and focuses learning on deviations from the daily pattern. The architecture follows the encoder-decoder approach for sequence prediction [2, 3].

The neural models use mean squared error on the standardized residual and AdamW [9]. The learning rate is 5e-4, weight decay is 1e-4, and batch size is 128. Training runs for at most 60 epochs with early stopping at patience 10 on validation RMSE in kW. A plateau scheduler uses factor 0.5 and patience 3. Gradient clipping is set to 1.0, and teacher forcing is set to 1.0 [18]. Each model has three training runs. SR-LSTM uses hidden size 64, two encoder layers, dropout 0.2, and horizon embedding size 16.

Both ridge models are direct models with one linear map per forecast horizon and kW targets. They standardize features with training statistics, use an unpenalized intercept, and select one alpha from 1e-3 to 1e4 by pooled validation RMSE. They are solved in closed form [21]. Seasonal ridge regression uses y(t), y(t-1), y(t-2), y(τ-24), y(τ-48), y(τ-168), and the seven calendar features of target hour τ. It has 14 weights per horizon including the intercept, for 70 in total. Window ridge regression uses the 168 raw lookback values and the seven calendar features of τ. It has 176 weights per horizon, for 880 in total.

TABLE Table 7. Task 2 models. Each row gives one model with its design and trainable parameters.

| Model | Design | Trainable parameters |
| --- | --- | ---: |
| Persistence | Uses the value at the forecast origin | 0 |
| Seasonal daily | Uses the daily seasonal reference | 0 |
| Seasonal weekly | Uses the weekly seasonal reference | 0 |
| Seasonal ridge regression [21] | Linear ridge baseline | 70 |
| Window ridge regression [21] | Ridge model using the full input window | 880 |
| SR-LSTM (ours) | Two-layer LSTM residual encoder-decoder without attention | 76,945 |

The baseline set contains persistence, seasonal daily, seasonal weekly, Seasonal ridge regression, and Window ridge regression [21]. Window ridge regression is the strongest linear baseline. SR-LSTM is the proposed neural model.

FIG fig_task2_arch | Figure 5. Task 2 SR-LSTM. The diagram shows the 168-hour MT_235 history, hourly mean and standardization, a two-layer LSTM encoder, its final state, and a five-step decoder that fuses the previous residual, target-hour features described in the text, and a step embedding. The residual head feeds inverse scaling and the daily base to produce each forecast.

### 2.4. Experimental Results

For the neural model, the table reports the best of three training runs selected by pooled validation RMSE. Validation also drives SR-LSTM early stopping and run choice, while the test set is used only for final evaluation. Deterministic baselines have a single result.

TABLE Table 8. Task 2 test results pooled over the five steps t+1 to t+5. Higher R², NSE and Pearson r² are better, and lower MAE and RMSE in kW are better.

| Model | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | --- | --- | --- | --- | --- |
| Persistence | -0.1326 | -0.1326 | 169.51 | 248.64 | 0.1879 |
| Seasonal daily | 0.8379 | 0.8379 | 49.82 | 94.06 | 0.8439 |
| Seasonal weekly | 0.7943 | 0.7943 | 65.18 | 105.95 | 0.8009 |
| Seasonal ridge regression [21] | 0.8854 | 0.8854 | 46.08 | 79.08 | 0.8855 |
| Window ridge regression [21] | 0.9083 | 0.9083 | 40.97 | 70.76 | 0.9085 |
| SR-LSTM (ours) | 0.9024 | 0.9024 | 44.33 | 73.00 | 0.9057 |

Window ridge regression gives the best model on the test period, with RMSE of 70.76 kW and MAE of 40.97 kW. SR-LSTM (ours) reaches 73.00 kW test RMSE.

A possible reason is that the load series contains strong seasonal structure and the full input window provides useful lagged information. Studies [23, 24] report strong performance from linear forecasting models, although they do not directly test an LSTM at five hours. Window ridge regression is a closed-form linear model over the full input window.

An additive attention variant uses the decoder state before each update as the query for additive attention [4]. It has 110,033 parameters and validation RMSE of 84.02 kW, higher than SR-LSTM's 82.30 kW, so it is not kept. Direct horizon heads reached 83.82 kW validation RMSE, and scheduled sampling reached 83.61 kW. Neither improved on SR-LSTM, so neither is kept.

The neural model improves substantially over persistence and the seasonal weekly baseline. It does not improve on Window ridge regression during the test period.

TABLE Table 9. Task 2 validation results pooled over the five steps t+1 to t+5. The columns read as in Table 8.

| Model | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | --- | --- | --- | --- | --- |
| Persistence | -0.1385 | -0.1385 | 200.56 | 304.66 | 0.1856 |
| Seasonal daily | 0.8296 | 0.8296 | 56.91 | 117.86 | 0.8369 |
| Seasonal weekly | 0.7248 | 0.7248 | 81.83 | 149.79 | 0.7433 |
| Seasonal ridge regression [21] | 0.8782 | 0.8782 | 55.46 | 99.67 | 0.8782 |
| Window ridge regression [21] | 0.9043 | 0.9043 | 49.44 | 88.32 | 0.9045 |
| SR-LSTM (ours) | 0.9169 | 0.9169 | 48.59 | 82.30 | 0.9173 |

SR-LSTM (ours) has the lowest validation RMSE at 82.30 kW, while Window ridge regression reaches 88.32 kW. This validation comparison is not fully independent because validation drives SR-LSTM early stopping and run choice, while ridge uses validation only to choose one alpha. The reversal between validation and test results may reflect a shift between the validation period from October to May and the test period from May to December. It does not show that SR-LSTM is better.

FIG fig_task2_horizon | Figure 6. Task 2 test error by forecast step. The horizontal axis shows the step from t+1 to t+5, with lower values better for RMSE and MAE and higher values better for R², which equals NSE.

FIG fig_task2_forecast | Figure 7. Task 2 example forecasts for t+2. The panels show one test week and one test day, with the observed load in black and model forecasts in color.

FIG fig_task2_days | Figure 10. Ten test days with the largest absolute gap in daily RMSE between Window ridge regression and SR-LSTM, selected post hoc for illustration. The bars show each model's daily RMSE, and labels give the date and day type. The figure uses the validation-selected run.

These test days show that the difference in daily RMSE varies across operating regimes and calendar periods.

Overall, Window ridge regression is the best model on the test period. SR-LSTM is the proposed neural model and has lower validation RMSE, but the reversal may reflect a shift between periods.
