## 1. Task 1 - Forecasting a Single Future Time Point

### 1.1. Dataset Description

This task uses the ElectricityLoadDiagrams20112014 dataset from the UCI Machine Learning Repository [22]. The raw file is `LD2011_2014.txt`. It contains electricity load measurements from 370 customers. Each customer attribute is named from MT_001 to MT_370. The reported unit is kW per 15-minute interval.

The raw file contains 140256 observations from 2011-01-01 00:15:00 to 2015-01-01 00:00:00. It uses semicolon separators and decimal commas. The first column contains quoted timestamps.

The data were aggregated to hourly resolution. Each hourly value is the mean of four 15-minute readings in the interval (h-1, h]. The resulting dataset contains 35064 rows from 2011-01-01 01:00:00 to 2015-01-01 00:00:00.

The audit found no missing values, negative values, or duplicate timestamps. A total of 212 clients had structural leading zeros because they were not live during the first 24 hours. A separate train-only audit identified 155 stable clients. These clients had a nonzero value within the first 24 hours and fewer than 1 percent zero hours in the training rows. This diagnostic group was not used by the models.

Sixteen hourly rows were flagged for daylight-saving-time inspection. The rule identified rows labelled 01:00 and 02:00 on the last Sunday of March and October. These rows contain UCI readings stamped from 01:00 to 01:45, with either one or three contributing readings.

The target variable is MT_235. It is live during the full period and is not zero-heavy. Across all hourly rows, its mean is 791.87 kW, its standard deviation is 276.62 kW, its minimum is 4.56 kW, and its maximum is 1495.29 kW. It has no zero hours. The training mean is 813.2 kW and the training standard deviation is 280.4 kW. These training statistics were used for scaling.

TABLE Table 2. Electricity dataset attributes and audit counts

| Attribute | Value |
|---|---|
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

The forecasting design uses a chronological split. Each input contains 168 hourly values, which represent one week. The target is the value two hours after the forecast origin. Windows crossing a split boundary were removed. No Task 1 windows were removed for this reason.

FIG fig_timeline | Figure 2. Chronological train, validation, and test blocks for the hourly electricity series.

TABLE Table 3. Task 1 chronological splits and window counts

| Subset | Row interval | Time period | Windows |
|---|---|---|---:|
| Train | [0, 24544] | 2011-01-01 01:00:00 to 2013-10-19 16:00:00 | 24207 |
| Validation | [24544, 29804] | 2013-10-19 17:00:00 to 2014-05-26 20:00:00 | 5260 |
| Test | [29804, 35064] | 2014-05-26 21:00:00 to 2015-01-01 00:00:00 | 5260 |

FIG fig_dataset_overview | Figure 3. One week of MT_235 load with its hour-of-day and day-of-week profiles.

### 1.2. Problem Description

The task forecasts the MT_235 electricity load two hours ahead. Each example contains a target-only window of 168 hourly observations. The input includes the target series, daily and weekly lag features, and calendar information. The window ends at the forecast origin t.

The neural model predicts a standardized seasonal residual. This residual is the difference between the target at t+2 and the value at the same time of day on the previous day.

EQ r(t+2) = y(t+2) - y(t+2-24)

The predicted residual is converted to the load scale and added to the daily seasonal reference. The final forecast is then compared with the observed MT_235 value.

The raw 15-minute data were parsed and aggregated into hourly values. The MT_235 series was selected after the audit. The hourly series was divided into chronological training, validation, and test periods. A 168-hour sliding window was created for each valid target time. The models used the training statistics for scaling. Neural models were trained with AdamW [15] and early stopping based on validation performance.

### 1.3. Model Architecture and Design

The main model is the BiGRU with attention [4]. GRUs encode the input sequence with fewer gates than an LSTM [2]. The encoder processes the 168-hour window in both temporal directions. The final state concatenates the forward and backward states from the second layer.

The model applies additive Bahdanau attention [4] to all encoder outputs. The concatenated final state acts as the query. Each encoder output acts as a key and value. The attention scores are normalized with a softmax function.

EQ score_l = vᵀ tanh(W_q q + W_k k_l)

The resulting context vector summarizes the parts of the week that receive the highest attention. The prediction head receives the final recurrent state, the attention context, and flattened target features. It applies LayerNorm, a linear layer, GELU activation, dropout, and a final linear layer. The output is a standardized residual.

The model also includes a linear highway. This component maps the standardized target window and flattened target features directly to the forecast. The result is added to the neural output. The recurrent network therefore learns a nonlinear correction on top of a full-window linear forecast. This design is related to the linear component in LSTNet [27].

The main neural comparison is the BiGRU [2] with the same hidden size and prediction head but without temporal attention. Both neural models use 64 hidden units per direction, two recurrent layers, dropout of 0.2, and a head dimension of 128.

The deterministic baselines repeat the latest value, the corresponding value from the previous day, or the corresponding value from the previous week. Seasonal ridge regression [31] uses engineered target and seasonal features. Window ridge regression [31] uses the full 168-hour target window and provides a strong linear comparison.

TABLE Table 4. Task 1 model configurations

| Model | Model type | Lookback | Trainable parameters | Seeds | Main configuration |
|---|---|---:|---:|---|---|
| Persistence | Deterministic baseline | 168 hours | 0 | n/a | Latest observed value |
| Seasonal daily | Deterministic baseline | 168 hours | 0 | n/a | Previous-day seasonal value |
| Seasonal weekly | Deterministic baseline | 168 hours | 0 | n/a | Previous-week seasonal value |
| Seasonal ridge regression [31] | Regularized linear baseline | 168 hours | 14 | 3 | Engineered target and seasonal features |
| Window ridge regression [31] | Regularized linear baseline | 168 hours | 176 | 3 | Full target window |
| BiGRU [2] | Two-layer recurrent model | 168 hours | 122261 | 3 | Hidden size 64 and no attention |
| BiGRU with attention [4] | Two-layer recurrent model | 168 hours | 171925 | 3 | Hidden size 64 and additive attention |

Models with three seeds use seeds 0, 1, and 2. Their results are reported as the mean ± standard deviation across these seeds. The deterministic baselines have 0 trainable parameters and n/a seeds.

FIG fig_task1_arch | Figure 4. BiGRU with attention architecture from the 168-hour input window to the two-hour-ahead load forecast.

### 1.4. Experimental Results

The test results are shown in Table 5. R² and NSE are numerically identical because both use the same ratio of residual sum of squares to total sum of squares.

EQ R² = NSE = 1 - SSE / SST

NSE is a standard forecasting metric [16]. The equality in this experiment follows from the implementation. It does not mean that the metrics provide different numerical results. Pearson r² is reported separately as the squared Pearson correlation.

EQ Pearson r² = corr(y, ŷ)²

Pearson r² measures linear association. It does not replace an error metric because strong association can occur with large errors.

TABLE Table 5. Task 1 test results for the t+2 forecast

| Model | Trainable parameters | Seeds | R² | NSE | Pearson r² | MAE kW | RMSE kW |
|---|---:|---|---:|---:|---:|---:|---:|
| Persistence | 0 | n/a | 0.2710 ± 0.0000 | 0.2710 ± 0.0000 | 0.4036 ± 0.0000 | 127.97 ± 0.00 | 199.51 ± 0.00 |
| Seasonal daily | 0 | n/a | 0.8379 ± 0.0000 | 0.8379 ± 0.0000 | 0.8439 ± 0.0000 | 49.84 ± 0.00 | 94.08 ± 0.00 |
| Seasonal weekly | 0 | n/a | 0.7946 ± 0.0000 | 0.7946 ± 0.0000 | 0.8011 ± 0.0000 | 65.14 ± 0.00 | 105.91 ± 0.00 |
| Seasonal ridge regression [31] | 14 | 3 | 0.8853 ± 0.0000 | 0.8853 ± 0.0000 | 0.8853 ± 0.0000 | 46.53 ± 0.00 | 79.14 ± 0.00 |
| Window ridge regression [31] | 176 | 3 | 0.9134 ± 0.0000 | 0.9134 ± 0.0000 | 0.9135 ± 0.0000 | 39.68 ± 0.00 | 68.78 ± 0.00 |
| BiGRU [2] | 122261 | 3 | 0.9102 ± 0.0009 | 0.9102 ± 0.0009 | 0.9113 ± 0.0012 | 39.97 ± 0.35 | 70.01 ± 0.35 |
| BiGRU with attention [4] | 171925 | 3 | 0.9085 ± 0.0020 | 0.9085 ± 0.0020 | 0.9102 ± 0.0016 | 40.15 ± 0.32 | 70.68 ± 0.76 |

Window ridge regression [31] is the strongest practical model on the test period. It has the highest test R² at 0.9134 and the lowest test RMSE at 68.78 kW. BiGRU [2] has an RMSE of 70.01 kW. BiGRU with attention [4] has an RMSE of 70.68 kW.

The neural models outperform the simple seasonal baselines. Seasonal daily has an RMSE of 94.08 kW. Seasonal weekly has an RMSE of 105.91 kW. Persistence has an RMSE of 199.51 kW. This result shows that the recent 168-hour history contains useful information beyond a single daily or weekly reference.

The attention mechanism does not improve the test result in this setting. BiGRU [2] has slightly higher test R² and lower test RMSE than BiGRU with attention [4]. The difference is small relative to the seed variation, but the observed test results do not support an advantage for attention.

Validation performance differs from test performance. BiGRU with attention [4] has a validation RMSE of 76.16 kW and a validation R² of 0.9288. BiGRU [2] has a validation RMSE of 76.44 kW. Window ridge regression [31] has a validation RMSE of 84.37 kW. Thus, the neural models perform better on the validation period, while Window ridge regression [31] performs better on the test period.

Window ridge regression [31] is therefore the best practical model for the Task 1 test period. BiGRU with attention [4] remains the required neural comparison, but it is not the overall winner.