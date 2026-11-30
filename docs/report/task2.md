## 2. Task 2 - Forecasting Multiple Consecutive Future Time Points

### 2.1. Dataset Description

This task uses the ElectricityLoadDiagrams20112014 dataset from the UCI Machine Learning Repository [13]. The raw file is `LD2011_2014.txt`. It contains electricity load measurements from 370 customers. Each customer attribute is named from MT_001 to MT_370. The reported unit is kW per 15-minute interval.

The raw file contains 140256 observations from 2011-01-01 00:15:00 to 2015-01-01 00:00:00. It uses semicolon separators and decimal commas. The first column contains quoted timestamps.

The data were aggregated to hourly resolution. Each hourly value is the mean of four 15-minute readings in the interval (h-1, h]. The resulting dataset contains 35064 rows from 2011-01-01 01:00:00 to 2015-01-01 00:00:00.

The audit found no missing values, negative values, or duplicate timestamps. A total of 212 clients had structural leading zeros. A separate train-only audit identified 155 stable clients. This diagnostic group was not used by the models.

The audit also inspected daylight-saving-time rows. These rows contain UCI readings with variable numbers of contributing readings.

The target variable is MT_235. It is live during the full period and is not zero-heavy. Across all hourly rows, its mean is 791.87 kW, its standard deviation is 276.62 kW, its minimum is 4.56 kW, and its maximum is 1495.29 kW. It has no zero hours. Training statistics were used for scaling.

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

The forecasting design uses a chronological split. Each input contains 168 hourly values, which represent one week. The targets are the values from t+1 to t+5. Windows crossing a split boundary were removed. Eight windows were removed because their target hours crossed a split boundary.

FIG fig_timeline | Figure 2. Task 2 chronological split. The horizontal axis is the hourly row index. The blue, orange and green blocks are the train, validation and test periods. The number in each block is its count of input windows.

TABLE Table 3. Task 2 chronological splits. Each row is one split with its row interval in the hourly series, its time period and its number of input windows.

| Subset | Row interval | Time period | Windows |
| --- | --- | --- | ---: |
| Train | [0, 24544] | 2011-01-01 01:00:00 to 2013-10-19 16:00:00 | 24204 |
| Validation | [24544, 29804] | 2013-10-19 17:00:00 to 2014-05-26 20:00:00 | 5256 |
| Test | [29804, 35064] | 2014-05-26 21:00:00 to 2015-01-01 00:00:00 | 5256 |

FIG fig_dataset_overview | Figure 3. MT_235 load patterns. (a) shows two weeks of hourly load. (b) shows the mean load by hour of day for weekdays and weekends. (c) shows the autocorrelation by lag, with peaks at 24 and 168 hours.

### 2.2. Problem Description

Task 2 forecasts five consecutive hourly values of the MT_235 electricity load. The forecast origin is hour t. The targets are t+1, t+2, t+3, t+4, and t+5. The input is a chronological window of 168 hourly values. It also includes calendar and seasonal target features for the forecast hours. The output is a five-step sequence of standardized residual forecasts.

For sequence-to-sequence forecasts, R², NSE, MAE, and RMSE are pooled over all test origins and all five forecast steps. We also evaluate performance by forecast step. R² and NSE use the same formula in this report.

EQ R² = NSE = 1 - SSE / SST

Therefore, R² and NSE are numerically identical. The squared Pearson correlation r² is reported separately as an association measure.

### 2.3. Model Architecture and Design

The final neural model is an LSTM encoder-decoder without attention [3]. It predicts the residual above a daily seasonal base rather than the load level directly.

EQ r(t+k) = y(t+k) - y(t+k-24)

The target values and residual targets are standardized using the training mean and standard deviation. After inverse scaling, the predicted residual is added to the daily base.

The encoder is a two-layer LSTM that processes the 168-hour input sequence. The final hidden and cell states from the top encoder layer initialize the autoregressive decoder. The decoder uses an LSTMCell for each of the five output steps.

At each step, the decoder input contains the previous standardized residual, the target feature vector, and a learned forecast-horizon embedding. The target feature vector contains ten features. The output layer maps the decoder state to one standardized residual.

During training, teacher forcing uses the true previous residual with probability 1.0 [18]. During evaluation, the decoder uses its own previous prediction. The residual design gives the recurrent model a seasonal reference and focuses learning on deviations from the daily pattern. The architecture follows the encoder-decoder approach for sequence prediction [2, 3]. AdamW is used for optimization [9].

TABLE Table 7. Task 2 models. Each row is one model with its design and trainable parameters.

| Model | Design | Trainable parameters |
| --- | --- | ---: |
| Persistence | Uses the value at the forecast origin | 0 |
| Seasonal daily | Uses the daily seasonal reference | 0 |
| Seasonal weekly | Uses the weekly seasonal reference | 0 |
| Seasonal ridge regression [21] | Linear ridge baseline | 70 |
| Window ridge regression [21] | Ridge model using the full input window | 880 |
| LSTM encoder-decoder [3] | Two-layer LSTM residual encoder-decoder without attention | 76,945 |

The baseline set contains persistence, seasonal daily, seasonal weekly, Seasonal ridge regression [21], and Window ridge regression [21]. Window ridge regression [21] is the strongest practical baseline. The LSTM encoder-decoder [3] is the neural model.

FIG fig_task2_arch | Figure 5. Task 2 LSTM encoder-decoder. The encoder reads the 168-hour window. The final states initialize the decoder. The decoder runs five steps for t+1 to t+5 and adds each residual to the daily seasonal base.

### 2.4. Experimental Results

For neural models, the tables report the best training run, while deterministic baselines have a single result.

TABLE Table 8. Task 2 test results pooled over the five steps t+1 to t+5. Higher R², NSE and Pearson r² are better. Lower MAE and RMSE in kW are better.

| Model | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | --- | --- | --- | --- | --- |
| Persistence | -0.1326 | -0.1326 | 169.51 | 248.64 | 0.1879 |
| Seasonal daily | 0.8379 | 0.8379 | 49.82 | 94.06 | 0.8439 |
| Seasonal weekly | 0.7943 | 0.7943 | 65.18 | 105.95 | 0.8009 |
| Seasonal ridge regression [21] | 0.8854 | 0.8854 | 46.08 | 79.08 | 0.8855 |
| Window ridge regression [21] | 0.9083 | 0.9083 | 40.97 | 70.76 | 0.9085 |
| LSTM encoder-decoder [3] | 0.9041 | 0.9041 | 42.82 | 72.34 | 0.9042 |

Window ridge regression [21] gives the best test performance. It reaches an RMSE of 70.76 kW and an MAE of 40.97 kW. The LSTM encoder-decoder [3] reaches an RMSE of 72.34 kW.

An additive attention variant [4] was also tested. It reached 72.69 kW test RMSE against 72.34 kW without attention, and 84.31 kW validation RMSE against 85.84 kW without attention. Attention did not improve the test result, so the final Task 2 model does not use it.

The neural model improves substantially over persistence and the seasonal weekly baseline. It does not improve on Window ridge regression [21] during the test period. Window ridge regression [21] is therefore the best practical model on the test period. The LSTM encoder-decoder [3] is the neural model and is not the overall winner.

TABLE Table 9. Task 2 validation results pooled over the five steps t+1 to t+5. The columns read as in Table 8.

| Model | R² | NSE | MAE kW | RMSE kW | Pearson r² |
| --- | --- | --- | --- | --- | --- |
| Persistence | -0.1385 | -0.1385 | 200.56 | 304.66 | 0.1856 |
| Seasonal daily | 0.8296 | 0.8296 | 56.91 | 117.86 | 0.8369 |
| Seasonal weekly | 0.7248 | 0.7248 | 81.83 | 149.79 | 0.7433 |
| Seasonal ridge regression [21] | 0.8782 | 0.8782 | 55.46 | 99.67 | 0.8782 |
| Window ridge regression [21] | 0.9043 | 0.9043 | 49.44 | 88.32 | 0.9045 |
| LSTM encoder-decoder [3] | 0.9096 | 0.9096 | 48.87 | 85.84 | 0.9097 |

The validation ordering differs from the test ordering. The LSTM encoder-decoder [3] outperforms Window ridge regression [21] on validation RMSE. The LSTM encoder-decoder [3] reaches 85.84 kW, while Window ridge regression [21] reaches 88.32 kW.

FIG fig_task2_horizon | Figure 6. Task 2 test error by forecast step. The horizontal axis is the step from t+1 to t+5. Lower is better for (a) RMSE and (b) MAE. Higher is better for (c) R², which equals NSE. Each line is one model.

FIG fig_task2_forecast | Figure 7. Task 2 example forecasts for t+2. (a) covers one test week and (b) one test day. The black line is the observed load and each colored line is one model forecast.

FIG fig_task2_days | Figure 10. Task 2 test days with the largest error gap. Each pair of bars compares the daily RMSE of Window ridge regression [21] and the LSTM encoder-decoder. The label under a pair gives the date and the day type.

The test days with the largest model gap show that the difference is not uniform across all days. It depends on the operating regime and calendar period.

Overall, Window ridge regression [21] is the best practical model on the test period. The LSTM encoder-decoder [3] is the final neural model. It performs better than Window ridge regression [21] on validation, but it does not provide a test improvement.
