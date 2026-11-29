## 1. Task 1 - Forecasting a Single Future Time Point

### 1.1. Dataset Description

This task uses the ElectricityLoadDiagrams20112014 dataset from the UCI Machine Learning Repository. The download page is [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014). The raw file is `LD2011_2014.txt`. The dataset contains electricity load measurements from 370 customers. Each attribute represents one customer and uses the names MT_001 to MT_370. The reported unit is kW per 15-minute interval [22].

The raw file contains 140256 observations. The collection frequency is 15 minutes. The first timestamp is 2011-01-01 00:15:00. The last timestamp is 2015-01-01 00:00:00. The file uses semicolon separators and decimal commas. The first column contains quoted timestamps.

The data were converted to hourly resolution. Each hourly value is the mean of four 15-minute readings in the interval (h-1, h]. The resulting hourly observation is labelled h. The hourly dataset contains 35064 rows. Its first timestamp is 2011-01-01 01:00:00. Its last timestamp is 2015-01-01 00:00:00.

The data audit found no missing values, no negative values, and no duplicate timestamps. A total of 212 clients had structural leading zeros because they were not live during the first 24 hours. A separate train-only audit identified 155 stable clients. This diagnostic group had a nonzero value within the first 24 hours and fewer than 1 percent zero hours in the training rows. The stable-client audit was not used by the main models.

Sixteen hourly rows were flagged for daylight-saving-time inspection. The rule flagged rows labelled 01:00 and 02:00 on the last Sunday of March and October. These rows contain the anomalous UCI readings stamped from 01:00 to 01:45, with either one or three of the four readings contributing to the hourly value.

The target variable is MT_235. An audit selected this column because it is live during the full period and is not zero-heavy. Across all hourly rows, MT_235 has a mean of 791.87 kW, a standard deviation of 276.62 kW, a minimum of 4.56 kW, and a maximum of 1495.29 kW. It has no zero hours. The training mean is 813.2 kW and the training standard deviation is 280.4 kW. These training statistics were used for scaling.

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

The forecasting design uses a chronological split. The model observes a window of 168 hourly values. This window represents one week. The target is the value two hours after the forecast origin. Windows whose target period would cross a split boundary were removed. No Task 1 windows were removed for this reason.

FIG fig_timeline | Figure 2. Chronological train, validation, and test blocks for the hourly electricity series.

TABLE Table 3. Task 1 chronological splits and window counts

| Subset | Row interval | Time period | Windows |
|---|---|---|---:|
| Train | [0, 24544] | 2011-01-01 01:00:00 to 2013-10-19 16:00:00 | 24207 |
| Validation | [24544, 29804] | 2013-10-19 17:00:00 to 2014-05-26 20:00:00 | 5260 |
| Test | [29804, 35064] | 2014-05-26 21:00:00 to 2015-01-01 00:00:00 | 5260 |

FIG fig_dataset_overview | Figure 3. One week of MT_235 load with its hour-of-day and day-of-week profiles.

### 1.2. Problem Description

**Title.** Two-hour-ahead forecasting of MT_235 electricity load.

**Research objectives.** The first objective is to forecast one future electricity load value from the preceding week of observations. The second objective is to compare an attentive bidirectional recurrent model with simpler persistence, seasonal, and regularized linear baselines. The third objective is to assess whether temporal attention improves the result over the same bidirectional GRU without attention.

**Input of the problem.** Each example contains a target-only window of 168 hourly observations. The input includes the target series and seasonal target features based on daily and weekly lags. Calendar information is also provided for each step. The input window ends at the forecast origin t. The split is chronological, so future observations do not enter the training data.

**Output of the problem.** The model predicts the load at t+2. The neural model predicts a standardized seasonal residual. The residual is defined as the difference between the target at t+2 and the value at the same time of day on the previous day.

EQ r(t+2) = y(t+2) - y(t+2-24)

The predicted residual is converted back to the load scale and added to the daily seasonal reference. The evaluation compares the final load forecast with the observed MT_235 value.

**Summary of the main steps.** The raw 15-minute data were parsed and aggregated into hourly values. The MT_235 series was selected after the data audit. The hourly series was divided into chronological training, validation, and test periods. A 168-hour sliding window was created for each valid target time. The training statistics were used for scaling. The models were trained with AdamW [15] and early stopping based on validation performance. The final forecasts were evaluated with R², NSE, Pearson r², MAE, and RMSE.

### 1.3. Model Architecture and Design

The main model is an attentive two-layer bidirectional GRU. GRUs provide a recurrent representation of the input sequence while using fewer gates than an LSTM [2]. The encoder processes the 168-hour window in both temporal directions. The final state concatenates the final forward and backward states from the second layer.

The attentive model applies additive Bahdanau attention [4] to all encoder outputs. The concatenated final state acts as the query. Each encoder output acts as a key and value. The attention scores are normalized with a softmax function.

EQ score_l = vᵀ tanh(W_q q + W_k k_l)

The resulting context vector summarizes the parts of the week that receive the highest attention. The prediction head receives the final recurrent state, the attention context, and flattened target features for the forecast horizon. It applies LayerNorm, a linear layer, GELU activation, dropout, and a final linear layer. The output is a standardized residual.

The model also includes a linear highway. This component maps the standardized target window and the flattened target features directly to the forecast. It is added to the neural output. This design follows the linear skip idea used in the autoregressive component of LSTNet [27]. The recurrent network therefore learns a nonlinear correction on top of a full-window linear forecast.

The main neural comparison is a two-layer BiGRU with the same hidden size and prediction head but without temporal attention. The comparison isolates the effect of attention. Both neural models use 64 hidden units per direction, two recurrent layers, dropout of 0.2, and a head dimension of 128.

The baselines cover several levels of complexity. Persistence repeats the latest observed value. Seasonal daily uses the corresponding value from the previous day. Seasonal weekly uses the corresponding value from the previous week. These baselines have no trainable parameters. The ridge model is a regularized linear forecast based on engineered target and seasonal features. The window ridge model uses the full 168-hour target window. It has 176 trainable coefficients and provides a strong linear comparison for the recurrent models.

The training configuration uses a batch size of 256 and an evaluation batch size of 2048. The neural models were trained for up to 50 epochs with a maximum patience of 8 epochs. The learning rate was 5.0e-4. Weight decay was 1.0e-4. Gradient clipping used a maximum norm of 1.0. A plateau schedule reduced the learning rate when validation performance stopped improving.

TABLE Table 4. Task 1 model configurations

| Model | Model type | Lookback | Trainable parameters | Seeds | Main configuration |
|---|---|---:|---:|---|---|
| Persistence | Deterministic baseline | 168 hours | 0 | n/a | Latest observed value |
| Seasonal daily | Deterministic baseline | 168 hours | 0 | n/a | Previous-day seasonal value |
| Seasonal weekly | Deterministic baseline | 168 hours | 0 | n/a | Previous-week seasonal value |
| Ridge | Regularized linear baseline | 168 hours | 14 | 3 | Engineered target and seasonal features |
| Ridge window | Regularized linear baseline | 168 hours | 176 | 3 | Full target window |
| BiGRU | Two-layer recurrent model | 168 hours | 122261 | 3 | Hidden size 64 and no attention |
| BiGRU attention | Two-layer recurrent model | 168 hours | 171925 | 3 | Hidden size 64 and additive attention |

The neural models were trained with seeds 0, 1, and 2. Their results are reported as the mean and standard deviation across these seeds. The deterministic baselines were repeated in the three result runs and therefore have zero standard deviation.

FIG fig_task1_arch | Figure 4. Attentive BiGRU architecture from the 168-hour input window to the two-hour-ahead load forecast.

### 1.4. Experimental Results

The test results are shown in Table 5. R² and NSE are numerically identical in this experiment because both use the same ratio of residual sum of squares to total sum of squares.

EQ R² = NSE = 1 - SSE / SST

NSE is commonly used for forecasting evaluation [16]. The equality here follows from the implementation and does not imply that the metrics represent different numerical results. Pearson r² is reported separately. It is the squared Pearson correlation between the observed and predicted values.

EQ Pearson r² = corr(y, ŷ)²

Pearson r² measures linear association. It is not a replacement for an error metric because a forecast can have strong association while still having large errors.

TABLE Table 5. Task 1 test results for the t+2 forecast

| Model | Trainable parameters | Seeds | R² | NSE | Pearson r² | MAE kW | RMSE kW |
|---|---:|---|---:|---:|---:|---:|---:|
| Persistence | 0 | n/a | 0.2710 ± 0.0000 | 0.2710 ± 0.0000 | 0.4036 ± 0.0000 | 127.97 ± 0.00 | 199.51 ± 0.00 |
| Seasonal daily | 0 | n/a | 0.8379 ± 0.0000 | 0.8379 ± 0.0000 | 0.8439 ± 0.0000 | 49.84 ± 0.00 | 94.08 ± 0.00 |
| Seasonal weekly | 0 | n/a | 0.7946 ± 0.0000 | 0.7946 ± 0.0000 | 0.8011 ± 0.0000 | 65.14 ± 0.00 | 105.91 ± 0.00 |
| Ridge | 14 | 3 | 0.8853 ± 0.0000 | 0.8853 ± 0.0000 | 0.8853 ± 0.0000 | 46.53 ± 0.00 | 79.14 ± 0.00 |
| Ridge window | 176 | 3 | 0.9134 ± 0.0000 | 0.9134 ± 0.0000 | 0.9135 ± 0.0000 | 39.68 ± 0.00 | 68.78 ± 0.00 |
| BiGRU | 122261 | 3 | 0.9102 ± 0.0009 | 0.9102 ± 0.0009 | 0.9113 ± 0.0012 | 39.97 ± 0.35 | 70.01 ± 0.35 |
| BiGRU attention | 171925 | 3 | 0.9085 ± 0.0020 | 0.9085 ± 0.0020 | 0.9102 ± 0.0016 | 40.15 ± 0.32 | 70.68 ± 0.76 |

The window ridge is the strongest practical model on the test period. It has the highest test R² at 0.9134 and the lowest test RMSE at 68.78 kW. The non-attentive BiGRU has an RMSE of 70.01 kW. The attentive BiGRU has an RMSE of 70.68 kW. Thus, the window ridge has lower test RMSE than either neural model.

The neural models perform better than the simple seasonal baselines. The daily seasonal baseline has an RMSE of 94.08 kW. The weekly seasonal baseline has an RMSE of 105.91 kW. Persistence performs substantially worse, with an RMSE of 199.51 kW. The result shows that the recent 168-hour history contains useful information beyond a single daily or weekly reference.

The attention mechanism does not improve the test result in this setting. The non-attentive BiGRU has slightly higher test R² and lower test RMSE than the attentive BiGRU. This difference is small relative to the reported seed variation, but the observed test ordering does not support an advantage for attention.

TABLE Table 6. Task 1 validation results for the t+2 forecast

| Model | Trainable parameters | Seeds | R² | NSE | Pearson r² | MAE kW | RMSE kW |
|---|---:|---|---:|---:|---:|---:|---:|
| Persistence | 0 | n/a | 0.1953 ± 0.0000 | 0.1953 ± 0.0000 | 0.3572 ± 0.0000 | 156.07 ± 0.00 | 256.04 ± 0.00 |
| Seasonal daily | 0 | n/a | 0.8296 ± 0.0000 | 0.8296 ± 0.0000 | 0.8369 ± 0.0000 | 56.89 ± 0.00 | 117.82 ± 0.00 |
| Seasonal weekly | 0 | n/a | 0.7248 ± 0.0000 | 0.7248 ± 0.0000 | 0.7433 ± 0.0000 | 81.81 ± 0.00 | 149.74 ± 0.00 |
| Ridge | 14 | 3 | 0.8780 ± 0.0000 | 0.8780 ± 0.0000 | 0.8780 ± 0.0000 | 56.37 ± 0.00 | 99.69 ± 0.00 |
| Ridge window | 176 | 3 | 0.9126 ± 0.0000 | 0.9126 ± 0.0000 | 0.9128 ± 0.0000 | 47.45 ± 0.00 | 84.37 ± 0.00 |
| BiGRU | 122261 | 3 | 0.9283 ± 0.0005 | 0.9283 ± 0.0005 | 0.9285 ± 0.0004 | 44.60 ± 0.34 | 76.44 ± 0.25 |
| BiGRU attention | 171925 | 3 | 0.9288 ± 0.0011 | 0.9288 ± 0.0011 | 0.9289 ± 0.0011 | 44.30 ± 0.36 | 76.16 ± 0.60 |

Validation performance differs from test performance. The attentive BiGRU has the best validation RMSE at 76.16 kW. Its validation R² is 0.9288. The non-attentive BiGRU has a validation RMSE of 76.44 kW. The window ridge has a validation RMSE of 84.37 kW. Therefore, the neural models generalize better on the validation period, while the window ridge performs better on the test period.

The validation and test ordering indicates that model selection depends on the evaluation period. The neural models fit the validation period well, but their test performance is slightly below the window ridge. The test result is therefore the main basis for the practical conclusion. The window ridge is the best practical model for this Task 1 test period. The attentive BiGRU remains the required neural model for the course comparison, but it is not the overall winner.

Task 1 was completed earlier and was not improved further. The reported results are the final Task 1 results used in this report.