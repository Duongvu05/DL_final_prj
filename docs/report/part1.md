# Part 1: Theoretical Background

## Recurrent Neural Networks

A recurrent neural network processes a sequence one step at a time. It keeps a hidden state that summarizes earlier inputs. The same parameters operate at every time step. This structure suits time series and ordered visual predictions.

EQ h_t = φ(W_x x_t + W_h h_(t-1) + b_h)

The hidden state depends on the current input and the previous state. Training uses backpropagation through time. Repeated recurrent transitions can produce vanishing or exploding gradients. Gradient clipping limits excessive updates. Gated architectures control information flow more directly.

An LSTM uses a cell state and three gates [1]. The forget gate controls retained information. The input gate controls new information. The output gate controls the visible hidden state.

EQ f_t = σ(W_f x_t + U_f h_(t-1) + b_f)

EQ i_t = σ(W_i x_t + U_i h_(t-1) + b_i)

EQ o_t = σ(W_o x_t + U_o h_(t-1) + b_o)

EQ c_t = f_t ⊙ c_(t-1) + i_t ⊙ tanh(W_c x_t + U_c h_(t-1) + b_c)

EQ h_t = o_t ⊙ tanh(c_t)

The cell state provides a controlled path through time. It helps the model preserve information over long intervals.

A GRU uses update and reset gates without a separate cell state [2]. The update gate controls how much of the previous state remains. The reset gate controls how much previous information contributes to the candidate state.

EQ z_t = σ(W_z x_t + U_z h_(t-1) + b_z)

EQ r_t = σ(W_r x_t + U_r h_(t-1) + b_r)

EQ h̃_t = tanh(W_h x_t + U_h(r_t ⊙ h_(t-1)) + b_h)

EQ h_t = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h̃_t

GRUs often use fewer parameters than LSTMs. Both models handle long dependencies more reliably than a plain RNN.

## Encoder-Decoder Sequence-to-Sequence Models

An encoder-decoder model maps an input sequence to an output sequence. The encoder produces hidden states. The decoder generates outputs one step at a time [2, 3].

A decoder that uses only the final encoder state can face a fixed-size representation bottleneck. Attention reduces this problem by giving the decoder access to all encoder states.

The decoder predicts the next output from its current state, the previous output, and the encoded input.

EQ p(y_k | y_(<k), x) = Decoder(y_(k-1), state_(k-1), encoder_states)

Teacher forcing provides the true previous output during training [28]. This simplifies optimization. During evaluation, the decoder must use its own previous prediction. This difference creates exposure bias. An early error can influence later outputs.

The LSTM encoder-decoder with attention [4] receives the previous residual, target features for the current horizon, and a learned horizon embedding in the forecasting model. The image model receives an embedding of the previous digit and an image context.

FIG fig_generic_encdec | Figure 1. A generic encoder-decoder with attention that maps an input sequence to output steps through context-dependent decoding.

## Additive Attention

Additive attention compares a decoder query with each encoder key [4]. A learned network produces a compatibility score for every encoder position.

EQ score_l = vᵀ tanh(W_q q + W_k k_l)

The scores become normalized attention weights.

EQ α_l = exp(score_l) / Σ_j exp(score_j)

The context vector is a weighted sum of the encoder values.

EQ c = Σ_l α_l k_l

The decoder combines this context with its current state. Different output steps can therefore use different input positions. In forecasting, the decoder can focus on different hours in the 168-hour input window. In image recognition, each digit step can focus on a different image region.

Attention preserves position-specific information that simple pooling would remove. It also supports interactions between states with different dimensions through learned projections.

## Residual Forecasting over a Seasonal Base

Electricity demand contains repeated seasonal patterns. Daily repetition is useful because a future hour often relates to the same hour on the previous day. A residual design supplies this seasonal structure directly.

For forecast horizon h, the seasonal base is the load from the corresponding hour 24 hours earlier.

EQ b(t+h) = y(t+h-24)

The model predicts the residual from this base.

EQ r(t+h) = y(t+h) - b(t+h)

The final prediction adds the predicted residual to the base.

EQ ŷ(t+h) = b(t+h) + r̂(t+h)

This design lets the LSTM encoder-decoder with attention [4] focus on unusual changes around the daily pattern. Window ridge regression [31] provides a linear comparison that can use the full target window and target features directly. This idea relates to the autoregressive component of LSTNet [27].

For the five-hour task, the model predicts residuals for t+1, t+2, t+3, t+4, and t+5. Each horizon has its own future target features and horizon representation.

## CNN Encoders and Image Attention

Image-to-sequence recognition first converts an image into visual features. A convolutional neural network extracts edges, curves, and digit parts. Later layers combine these patterns into higher-level features.

A VGG-style encoder uses repeated convolutional blocks and spatial pooling [7]. Batch normalization can stabilize activations [29]. The feature map contains a vector at each spatial position. Flattening the map produces visual tokens in raster order.

A ResNet encoder uses residual connections [6]. These connections provide a shorter path for gradients and support deeper feature extraction. A stride-1 convolutional stem with controlled downsampling can preserve spatial detail.

The feature map becomes a token map. Each token represents an image region. Learned row and column embeddings add two-dimensional position information.

A spatial transformer can normalize the input before CNN processing [8]. A localization CNN predicts six affine parameters. The transformation can translate, scale, rotate, or shear the image. Bilinear sampling creates the transformed image. Identity initialization starts from the unwarped input. The transformation is learned through the recognition loss.

The recurrent decoder attends to the token map for each digit. Its query comes from the current decoder state. The attention weights create a soft spatial selection. This supports variable-length digit strings when the decoder also predicts an end condition or a length.

Dropout randomly removes activations during training [30]. This reduces reliance on a single feature path in convolutional, recurrent, and fully connected layers.

## Beam Search and CTC

Autoregressive decoding assigns a probability to a complete output by multiplying conditional probabilities.

EQ P(y_1:L | x) = ∏_(k=1)^L P(y_k | y_(<k), x)

Greedy decoding selects the most likely token at each step. This choice may not produce the most likely complete sequence. Beam search keeps several partial sequences and retains the strongest candidates. Length-aware scoring helps control bias toward short or long outputs.

Connectionist temporal classification provides another sequence recognition approach [9]. A CTC model produces frame-level distributions with a blank symbol. Repeated labels are merged and blanks are removed during decoding. CTC sums the probabilities of valid alignments between input frames and output labels.

CTC does not require a target position for every input frame. Its alignment is mainly monotonic. An autoregressive attention decoder can model richer dependencies but may suffer from exposure bias. The two approaches therefore provide complementary design choices.

## Selective State Space Models

Selective state space models such as Mamba use input-dependent state transitions to retain useful information while processing long sequences efficiently [10]. Vision variants apply state space mixing across image tokens with different scan orders, including two-dimensional and zigzag arrangements [11, 12, 13, 14].

## Evaluation Metrics

Forecast metrics compare the observed value y_i with the prediction ŷ_i.

EQ e_i = y_i - ŷ_i

MAE averages absolute errors. It has the target unit. RMSE also has the target unit but gives larger errors more weight.

EQ MAE = mean(abs(y_i - ŷ_i))

EQ RMSE = sqrt(mean((y_i - ŷ_i)²))

R² compares prediction error with variation around the mean target.

EQ R² = 1 - SSE / SST

NSE uses the same expression in this report [16].

EQ NSE = 1 - SSE / SST

R² and NSE are therefore numerically identical under this definition. They are not independent evidence. The squared Pearson correlation r² is reported separately as an association measure.

EQ r² = corr(y, ŷ)²

A high r² can occur with systematic bias or incorrect scale. Error metrics remain necessary because association and accuracy measure different properties.

TABLE Table 1. Metric summary for sequence and image evaluation

| Metric | Formula | Unit or range | Reading |
|---|---|---|---|
| MAE | mean(abs(y - ŷ)) | Target unit and nonnegative | Average absolute error |
| RMSE | sqrt(mean((y - ŷ)²)) | Target unit and nonnegative | Penalizes larger errors more strongly |
| R² | 1 - SSE / SST | At most 1 | Error relative to variation around the mean |
| NSE | 1 - SSE / SST | At most 1 | Same numerical convention as R² here |
| Squared Pearson r² | corr(y, ŷ)² | 0-1 | Strength of linear association |
| Exact match | Correct complete string / all strings | 0-1 | Requires correct length and every digit |
| Valid-position score | Correct true positions / true positions | 0-1 | Scores only ground-truth positions |
| Sentinel score | Correct positions / maximum string length | 0-1 | Penalizes missing and extra digits |

For multi-step forecasting, the five predictions correspond to t+1 through t+5 after forecast origin t. A pooled metric combines all forecast origins and horizons. A per-horizon metric shows how error changes with lead time.

For image recognition, the valid-position convention scores only true digit positions. A missing predicted digit receives zero at its true position. Extra predicted digits are invisible. The sentinel convention scores positions up to the longer string and uses 10 for a missing digit on either side. It therefore penalizes both missing and extra digits.

## Bootstrap Intervals and Multiple Comparisons

A paired bootstrap resamples matched examples with replacement. A matched unit can be a forecast origin or an image with predictions from both systems. Each resample produces a paired metric difference. Repeated resampling gives an empirical interval [19]. This interval reflects uncertainty from forecast origins or image sampling. It does not measure uncertainty from different training seeds.

When several comparisons are tested, the Holm correction controls the family-wise error rate [17]. It orders the p values and applies progressively less strict thresholds. This reduces false significance caused by multiple comparisons.