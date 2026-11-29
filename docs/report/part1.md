# Part 1: Theoretical Background

## Recurrent Neural Networks

A recurrent neural network processes a sequence one step at a time. It keeps a hidden state that summarizes information from earlier steps. The same parameters operate at every time step. This structure makes RNNs suitable for time series and ordered visual predictions.

EQ h_t = φ(W_x x_t + W_h h_(t-1) + b_h)

The hidden state h_t depends on the current input x_t and the previous state h_(t-1). The function φ is often a tanh or a similar nonlinear function. The output layer maps the hidden state to a prediction.

Training uses backpropagation through time. The network unfolds across the sequence, and gradients pass through many recurrent transitions. Repeated multiplication by the recurrent weight matrix can make gradients very small. This is the vanishing gradient problem. Early inputs then have little effect on later predictions. Repeated multiplication can also make gradients very large. This is the exploding gradient problem. Gradient clipping limits excessive updates. Gated recurrent units provide a more direct solution by controlling information flow.

An LSTM uses a cell state and three gates [1]. The forget gate controls which old cell information remains. The input gate controls which new information enters the cell. The output gate controls which cell information becomes visible through the hidden state.

EQ f_t = σ(W_f x_t + U_f h_(t-1) + b_f)

EQ i_t = σ(W_i x_t + U_i h_(t-1) + b_i)

EQ o_t = σ(W_o x_t + U_o h_(t-1) + b_o)

EQ c_t = f_t ⊙ c_(t-1) + i_t ⊙ tanh(W_c x_t + U_c h_(t-1) + b_c)

EQ h_t = o_t ⊙ tanh(c_t)

The cell state provides a path through time with controlled updates. The forget gate can preserve information for many steps. The input and output gates regulate new information and exposed information. This design reduces the difficulty of learning long dependencies.

A GRU uses two gates and does not maintain a separate cell state [2]. The update gate determines how much of the previous hidden state remains. The reset gate controls how strongly the previous state contributes to the candidate state.

EQ z_t = σ(W_z x_t + U_z h_(t-1) + b_z)

EQ r_t = σ(W_r x_t + U_r h_(t-1) + b_r)

EQ h̃_t = tanh(W_h x_t + U_h(r_t ⊙ h_(t-1)) + b_h)

EQ h_t = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h̃_t

When the update gate is small, the GRU preserves more of the previous state. When it is large, the GRU replaces more of the state with the candidate. The reset gate can remove irrelevant old information before the candidate is computed. GRUs often use fewer parameters than LSTMs. Both architectures can model long dependencies more reliably than a plain RNN.

## Encoder-Decoder Sequence-to-Sequence Models

An encoder-decoder model maps an input sequence to an output sequence. The encoder reads the input and produces hidden states. The decoder uses these states to generate the output one step at a time [2, 3].

The encoder may compress the sequence into a final hidden state. This creates a fixed-size representation. A short representation can become a bottleneck when the input is long or contains several important events. Attention reduces this bottleneck by allowing the decoder to access all encoder states.

The decoder is autoregressive. At step k, it predicts the next output using its current state, the previous output, and information from the encoder.

EQ p(y_k | y_(<k), x) = Decoder(y_(k-1), state_(k-1), encoder_states)

During training, teacher forcing can provide the true previous output to the decoder [28]. This gives the decoder a reliable input at every step. It makes optimization easier because the model does not need to recover from its own early mistakes during training.

During evaluation, the true previous output is unavailable. The decoder must use its own previous prediction. This difference creates exposure bias. The decoder trains on clean histories but evaluates on histories that may contain errors. An early incorrect digit or forecast can therefore affect later outputs. Autoregressive decoding reflects the true deployment setting, while teacher forcing provides a useful training signal.

In the forecasting model, the decoder receives the previous residual, target features for the current horizon, and a learned horizon embedding. In the image model, it receives an embedding of the previous digit and an image context. These inputs let the decoder condition each prediction on both the previous output and the encoded input.

FIG fig_generic_encdec | Figure 1. A generic encoder-decoder with attention that maps an input sequence to output steps through context-dependent decoding.

## Additive Attention

Additive attention compares a decoder query with each encoder key. The query represents the decoder state. Each encoder output acts as a key and value. A small neural network produces a compatibility score for every encoder position [4].

EQ score_l = vᵀ tanh(W_q q + W_k k_l)

The scores are converted into normalized weights with a softmax function.

EQ α_l = exp(score_l) / Σ_j exp(score_j)

The context vector is a weighted sum of the encoder values.

EQ c = Σ_l α_l k_l

The decoder uses this context together with its current state. A high attention weight indicates that the corresponding encoder position contributes strongly to the current prediction. Different output steps can therefore use different parts of the input.

In multi-step forecasting, the decoder can attend to different hours in the 168-hour input window for different forecast horizons. In image recognition, each digit step can attend to a different region of the image. This supports spatial or temporal alignment without requiring explicit alignment labels.

Additive attention uses learned projections for the query and keys. It can model interactions between states with different dimensions. It differs from simple pooling, which replaces the full token sequence with one fixed average. Pooling loses position-specific information. Attention preserves access to individual positions.

## Residual Forecasting over a Seasonal Base

Electricity demand contains repeated seasonal patterns. Daily repetition is especially useful because the load at a future hour is often related to the load at the same hour on the previous day. A residual forecasting design supplies this known seasonal structure directly.

For a forecast horizon h, let the seasonal base be the load from the corresponding hour 24 hours earlier.

EQ b(t+h) = y(t+h-24)

The model predicts the difference between the future load and this base.

EQ r(t+h) = y(t+h) - b(t+h)

The residual can be standardized before training. The final prediction adds the predicted residual back to the seasonal base.

EQ ŷ(t+h) = b(t+h) + r̂(t+h)

This design reduces the burden on the neural model. The model does not need to relearn the full daily pattern. It can focus on unusual changes around that pattern. A linear highway can also use the full target window and target features directly. This idea is related to the autoregressive component of LSTNet [27]. The linear and nonlinear components are trained jointly. The neural component then learns a correction to a full-window linear forecast.

Residual forecasting applies to both one-step and multi-step prediction. For the five-hour task, the model predicts residuals for t+1, t+2, t+3, t+4, and t+5. Each horizon has its own future target features and horizon representation.

## CNN Encoders and Image Attention

Image-to-sequence recognition first converts an image into a feature representation. A convolutional neural network extracts local patterns such as edges, curves, and digit parts. Later layers combine these patterns into more semantic features.

A VGG-style encoder uses repeated convolutional blocks and spatial pooling [7]. Batch normalization can stabilize the activations between layers [29]. The resulting feature map contains a vector at each spatial position. Flattening the map produces a sequence of visual tokens in raster order.

A ResNet encoder uses residual connections between layers [6]. A residual block adds a learned transformation to an identity path. This gives gradients a shorter route through the network. It also supports deeper feature extraction. A stride-1 convolutional stem and controlled downsampling can preserve more spatial detail than an aggressive early pooling layer.

The feature map becomes a token map. Each token represents one region of the image. Raster ordering alone does not fully identify the row and column of a token. Learned row and column embeddings add two-dimensional position information. The token representation then contains both visual content and spatial location.

A spatial transformer can normalize the input before CNN processing [8]. A localization CNN predicts six parameters for an affine transformation. The affine warp can translate, scale, rotate, or shear the image. Bilinear sampling creates the transformed image. Identity initialization starts training from the unwarped input. The transformer does not require bounding box labels. It learns a useful transformation through the recognition loss.

The recurrent decoder attends to the token map for each digit. Its query comes from the current decoder state. The attention weights form a soft spatial selection. The model can therefore focus on the first digit at one step and another digit at a later step. This mechanism supports variable-length digit strings when the decoder also predicts an end condition or a length.

Dropout provides another form of regularization [30]. It randomly removes activations during training. The network must therefore avoid relying on a single feature path. The same principle applies to recurrent and fully connected parts of the recognizer.

## Beam Search and CTC

Autoregressive decoding assigns a probability to a complete output by multiplying the conditional probabilities of its steps.

EQ P(y_1:L | x) = ∏_(k=1)^L P(y_k | y_(<k), x)

Greedy decoding selects the most likely token at each step. A locally likely token can prevent the final sequence from having the highest total probability. Beam search keeps several partial sequences at every step. It expands each partial sequence, scores the candidates, and retains the strongest beam entries. A larger beam explores more alternatives but requires more computation. Length handling is important because a longer sequence contains more probability factors. Length-aware scoring can reduce a bias toward short or long outputs.

Connectionist temporal classification provides a different sequence recognition approach [9]. A CTC model produces a sequence of frame-level distributions. It uses a blank symbol and allows repeated labels. During decoding, repeated labels are merged and blank symbols are removed. CTC sums the probabilities of valid alignments between input frames and output labels.

CTC does not require a separate target position for every input frame. It is useful when alignment labels are unavailable. Its alignment is mainly monotonic. An autoregressive attention decoder can model richer dependencies between output tokens, but it may suffer from exposure bias and decoding errors. CTC and attention therefore represent complementary design choices.

## Selective State Space Models

Selective state space models such as Mamba use input-dependent state transitions to retain useful information while processing long sequences efficiently [10]. Vision variants apply state space mixing across image tokens with selected scan orders, including two-dimensional or zigzag arrangements [11, 12, 13, 14].

## Evaluation Metrics

Forecast metrics compare the observed value y_i with the prediction ŷ_i. The error is the difference between these values.

EQ e_i = y_i - ŷ_i

MAE averages the absolute error. It has the same unit as the target and gives each error a linear contribution. RMSE takes the square root of the mean squared error. It also has the target unit, but large errors receive more weight.

EQ MAE = mean(abs(y_i - ŷ_i))

EQ RMSE = sqrt(mean((y_i - ŷ_i)²))

R² compares the model error with the variation around the mean target. SSE is the sum of squared prediction errors. SST is the total sum of squares around the observed mean.

EQ R² = 1 - SSE / SST

NSE uses the same expression in this report [16].

EQ NSE = 1 - SSE / SST

Thus, R² and NSE are numerically identical when both use 1 - SSE / SST. The course asks for both metrics, but they coincide under this definition. They should not be interpreted as independent evidence.

The squared Pearson correlation r² measures linear association between observations and predictions.

EQ r² = corr(y, ŷ)²

It lies between 0 and 1. Squaring removes the sign of the correlation. A high r² can occur even when predictions have systematic bias or incorrect scale. Error metrics remain necessary because association and accuracy are different properties.

TABLE Table 1. Metric summary for sequence and image evaluation

| Metric | Formula | Unit or range | Reading |
|---|---|---|---|
| MAE | mean(abs(y - ŷ)) | Target unit and nonnegative | Average absolute error |
| RMSE | sqrt(mean((y - ŷ)²)) | Target unit and nonnegative | Penalizes larger errors more strongly |
| R² | 1 - SSE / SST | At most 1 | Error relative to variation around the mean |
| NSE | 1 - SSE / SST | At most 1 | Same numerical convention as R² here |
| Squared Pearson r² | corr(y, ŷ)² | 0-1 | Strength of linear association |
| Exact match | Correct complete string / all strings | 0-1 | Requires the length and every digit to be correct |
| Valid-position score | Correct true positions / true positions | 0-1 | Scores only positions in the ground-truth string |
| Sentinel score | Correct positions / maximum string length | 0-1 | Penalizes missing and extra digits |

For multi-step forecasting, the five predictions correspond to t+1 through t+5 after the forecast origin t. A pooled metric combines all forecast origins and all five horizons. It gives one overall measure of performance. A per-horizon metric computes the same measure separately for each horizon. The pooled value can hide a pattern in which short horizons are accurate and longer horizons are less accurate. Per-horizon values reveal how error changes with lead time. The two summaries can therefore differ even when they use the same formula.

For image-to-sequence recognition, the valid-position convention scores only the true digit positions. A missing predicted digit receives a score of zero at its true position. Extra predicted digits are invisible under this convention. For example, suppose the true string is 12 and the prediction is 120. The first two positions are correct, so the valid-position score is 2/2. The sentinel convention compares positions up to the longer string. It assigns a sentinel value to the missing true digit at the third position. The sequences are compared up to the longer length. The score is therefore 2/3. The sentinel convention penalizes both missing and extra digits.

## Bootstrap Intervals and Multiple Comparisons

A paired bootstrap resamples matched examples with replacement. For forecasting, a matched unit can be a forecast origin with predictions from both models. For image recognition, it can be an image with predictions from both systems. Each resample produces a paired metric difference. Repeating this process gives an empirical interval for the difference [19]. The interval reflects image-sampling or forecast-origin uncertainty. It does not measure uncertainty from different training seeds.

When several model comparisons are tested, the Holm correction controls the family-wise error rate [17]. It orders the p values from smallest to largest. It compares each ordered value with a progressively less strict threshold. This reduces the chance of declaring a difference significant only because many comparisons were made.