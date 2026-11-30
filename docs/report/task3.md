## 3. Task 3 - Image-to-Sequence Prediction

### 3.1. Dataset Description

We used the Street View House Numbers dataset with full house-number labels [20]. The images contain one or more ordered digits collected from Google Street View photos. Digit order follows the horizontal position of each bounding box. The MATLAB label 10 was converted to digit 0.

The raw data contain `train.tar.gz`, `extra.tar.gz`, and `test.tar.gz`. Images are RGB PNG files with variable sizes. Each image has digit boxes and an ordered sequence label.

The train and validation splits come from the official train and extra files. The test split is the official test set. One image with more than five digits was removed. We created a 90 percent train split and a 10 percent validation split within each sequence length. Split assignments used SHA1 of a salt and the directory or file name.

We used two image settings. Setting A is an oracle-crop setting. It uses the union of the digit boxes. We formed a square around the union-box center. Its side matched the larger union-box dimension and was expanded by 0.15 times that side on each side. The crop was clamped to the original image and resized to 64 by 64 RGB pixels. This process uses ground-truth localization. Training used a random 54 by 54 crop from the cached image with ColorJitter. Evaluation used the center 54 by 54 crop.

Setting B is the whole-image setting. It does not use digit boxes. The original image was resized to 64 by 64 for the baseline models. The improvement experiments used a 96 by 96 cache. The resize ignored the original aspect ratio. Both settings used the same records and split assignments.

Two and three digit numbers account for most images. The maximum supported output length is five. The one label longer than five digits was removed.

TABLE Table 15. SVHN dataset composition

| Split | Images | One digit | Two digits | Three digits | Four digits | Five digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 212,180 | 13,070 | 80,871 | 103,932 | 14,195 | 112 |
| Validation | 23,574 | 1,452 | 8,985 | 11,548 | 1,577 | 12 |
| Test | 13,068 | 2,483 | 8,356 | 2,081 | 146 | 2 |

The median union-box width is 59 pixels for the train sources and 39 pixels for the test source. The train 5th and 95th percentiles are 29 and 141 pixels. The corresponding test percentiles are 23 and 91 pixels. The official test images therefore often contain smaller digit regions.

The validation split is random within the merged train and extra files. The official test set comes from a different source. The extra images are mostly easy, so validation is easier than test.

The output vocabulary contains padding, start-of-sequence, end-of-sequence, and ten digit tokens.

EQ token = 3 + digit

The cached image canvas is 64 by 64 by 3 for the baseline models. The later whole-image experiments use a 96 by 96 source cache.


### 3.2. Problem Description

The task is full house-number recognition from cropped and whole SVHN images.

The study measures the effect of oracle localization. It compares an attentive VGG-GRU [7, 2, 4] and a VGG-GRU with mean pooling [7, 2] with a Multi-head CNN [21] and CRNN-CTC [26, 9]. It also evaluates targeted improvements for whole-image recognition. These include ResNet and VGG encoders under similar parameter budgets, CTC auxiliary supervision, spatial sequence mixers, and alternative decoding methods.

FIG fig_task3_examples | Figure 11. SVHN test examples with the true and predicted sequence and the attention of each decoding step, for the attentive VGG-GRU with random resized crop trained with seed 2 in the oracle-crop setting and the whole-image setting.

The input is one RGB image containing a house number. Setting A receives an oracle crop derived from the digit boxes. Setting B receives the complete image without box information.

The model predicts an ordered digit sequence with one to five digits. The decoder emits a start token, digit tokens, and an end token. A separate length head predicts the number of digits.

The main processing steps are as follows.

- Resize each image and apply the training or evaluation crop.
- Encode the image as a spatial token map.
- Add learned row and column position embeddings.
- Decode the digit sequence with an autoregressive GRU.
- Predict the sequence length from the mean image token.
- Train with token-level sequence loss and weighted length loss.
- Decode with beam search.
- Compare predictions with the ground-truth strings under two numeric scoring conventions.

Setting B is harder because the model must locate the relevant digit region while recognizing the digits. Setting A supplies the digit region through oracle boxes.

### 3.3. Model Architecture and Design

The main encoder is a VGG-style convolutional network with batch normalization [7, 29]. It maps the image to a spatial feature map. The map is flattened into a token sequence in raster order. Learned row and column embeddings preserve two-dimensional position.

The main decoder is a two-layer GRU decoder [2]. At each step, it embeds the previous token and combines that embedding with a visual context vector. The context vector comes from additive attention [4]. The decoder hidden state is the attention query. Attention scores are computed for every image token, and a softmax produces the attention weights. The attended context and decoder state produce the next token logits.

The length head uses the mean image token. It predicts one of the five possible sequence lengths. The total objective combines sequence loss and length loss. The length loss weight is 0.2.

The training recipe uses a batch size of 64, a learning rate of 3.0e-4, weight decay of 1.0e-4, gradient clipping at 5.0, and bfloat16 mixed precision. Training runs for up to 16 epochs. The learning rate drops at epoch 10 by a factor of 0.1. The training loader uses ColorJitter with strength 0.3. Teacher forcing is used during training [28]. Evaluation uses autoregressive decoding.

The primary decoder uses beam search. For GRU models, validation selects the beam width from 3, 5, and 10. The CTC model uses prefix beam search. The multi-head model uses exact maximum a posteriori selection over its length and digit heads.

FIG fig_task3_arch | Figure 12. The architecture contains a CNN token encoder, position embeddings, an attentive GRU decoder, a length head, and beam search.

The VGG-GRU with mean pooling [7, 2] keeps the same CNN and GRU structure but replaces attention with the mean token. This tests whether spatial selection contributes beyond recurrent decoding.

The Multi-head CNN [21] uses a flattened CNN map, two fully connected layers, one length head, and five digit heads. It predicts the digits independently for the true positions. It does not generate a sequence autoregressively.

The CRNN-CTC [26, 9] model uses convolutional pooling, a two-layer bidirectional LSTM, and a CTC output layer. Its convolutional map has 14 time positions after pooling and height averaging. The output vocabulary contains a blank symbol and ten digits.

TABLE Table 16. Baseline model inventory

| Model | Description | Parameters | Seeds | Device |
| --- | --- | ---: | --- | --- |
| Attentive VGG-GRU [7, 2, 4] | Attentive VGG-BN CNN with two-layer GRU | 6,202,898 | 0, 1, 2 | A100 |
| VGG-GRU with mean pooling [7, 2] | Mean-token VGG-BN CNN with two-layer GRU | 6,005,778 | 0, 1, 2 | A100 |
| Multi-head CNN [21] | Flattened CNN with length and digit heads | 31,484,407 | 0, 1, 2 | A100 |
| CRNN-CTC [26, 9] | CNN with bidirectional LSTM and CTC | 7,846,859 | 0, 1, 2 | A100 |

#### Improvement experiments

The improvement experiments focus on Setting B. The Attentive VGG-GRU with bidirectional rescoring [23] applies forward beam n-best rescoring with a second right-to-left model. The total model has about 12.4M parameters.

The Attentive VGG-GRU with random resized crop [32] uses a random resized crop with area 0.70 to 1.00 and aspect ratio 3/4 to 4/3. It replaces the translation crop.

The Attentive VGG-GRU with label smoothing [32] applies smoothing of 0.05 to the character and length losses.

The Attentive VGG-GRU with spatial transformer [8] uses an identity-initialized affine transformer before the VGG encoder. The transformer output is 64 by 64. It uses no box labels.

The Attentive VGG-GRU with 96-pixel input uses a whole image stretched to 96 by 96. Training uses a random 80 by 80 crop. Testing uses a center 80 by 80 crop. The token grid is 10 by 10.

The Improved VGG-GRU combines random resized crop, label smoothing, a spatial transformer, and 96-pixel input. The transformer outputs 80 by 80.

The ResNet-18 GRU [6, 2] uses a stride-1 stem without max pooling. Later stages reduce the spatial resolution until the token grid matches the VGG grid. The full model has 12,873,176 parameters. The ResNet-18 GRU (narrow) [6, 2] narrows the ResNet channels to match the Improved VGG-GRU parameter budget. It has 6,387,620 parameters. The Improved VGG-GRU (wide) [7, 2, 4] widens the VGG-BN encoder to 12,863,624 parameters. These models separate encoder architecture from parameter count.

The Improved VGG-GRU with CTC loss [9] adds an auxiliary CTC loss to the token-map columns. The auxiliary loss weight is 0.3. The autoregressive decoder remains unchanged.

The VGG with SS2D Mamba mixer [12] applies a two-layer selective state-space mixer to the 10 by 10 token map. It uses four scan orders and follows two-dimensional selective scan designs [10, 11, 12]. The VGG with BiGRU mixer (SS2D control) [2, 7] uses a BiGRU mixer with a similar parameter count.

The VGG with zigzag Mamba mixer [13] applies a two-layer continuous zigzag mixer with two scan orders. The VGG with BiGRU mixer (zigzag control) [2, 7] uses a BiGRU mixer with a similar parameter count.

The VGG with SS2D Mamba mixer, the VGG with BiGRU mixer (SS2D control), the VGG with zigzag Mamba mixer, and the VGG with BiGRU mixer (zigzag control) ran on an A100 GPU. The baseline runs also ran on an A100. All other Task 3 runs used RTX 4090 GPUs. The ResNet-18 GRU (narrow), the Improved VGG-GRU (wide), the Improved VGG-GRU with CTC loss, the VGG with SS2D Mamba mixer, the VGG with BiGRU mixer (SS2D control), the VGG with zigzag Mamba mixer, and the VGG with BiGRU mixer (zigzag control) each use one training seed, seed 0. The Improved VGG-GRU and the ResNet-18 GRU use seeds 0, 1, and 2.

The Improved VGG-GRU with five-crop inference averages predictions from five spatial crops. It changes inference only and adds no trainable parameters.

### 3.4. Experimental Results

The main metrics are exact match, character accuracy, length accuracy, normalized edit distance, R², NSE, MAE, RMSE, and squared Pearson correlation r². Exact match requires the complete predicted string to equal the target string. Character accuracy measures digit-level correctness. Length accuracy measures predicted sequence length. Normalized edit distance is Levenshtein distance divided by the target sequence length.

The valid-position convention scores only true digit positions. A missing predicted digit receives score 0. Extra predicted digits are invisible. The sentinel convention scores every position up to the longer string. A missing digit on either side receives the sentinel value 10.

R² and NSE are numerically identical because both use the same formula on the same scored positions.

EQ R² = 1 - SSE / SST

EQ NSE = 1 - SSE / SST

The squared Pearson correlation r² is reported separately. It measures association between predicted and true digit values. It is not a replacement for R² or NSE.

TABLE Table 17A. Baseline test sequence metrics for the two image settings

| Setting | Model | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 95.72 ± 0.17 | 97.61 ± 0.07 | 98.36 | 0.0227 |
| A | VGG-GRU with mean pooling [7, 2] | 6,005,778 | 0, 1, 2 | 95.54 ± 0.11 | 97.47 ± 0.04 | 98.32 | 0.0237 |
| A | Multi-head CNN [21] | 31,484,407 | 0, 1, 2 | 95.16 ± 0.05 | 97.31 ± 0.01 | 98.04 | 0.0262 |
| A | CRNN-CTC [26, 9] | 7,846,859 | 0, 1, 2 | 96.00 ± 0.14 | 97.54 ± 0.12 | 98.38 | 0.0214 |
| B | Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 71.76 ± 0.11 | 80.58 ± 0.11 | 86.84 | 0.1915 |
| B | VGG-GRU with mean pooling [7, 2] | 6,005,778 | 0, 1, 2 | 72.03 ± 0.03 | 80.47 ± 0.14 | 86.88 | 0.1919 |
| B | Multi-head CNN [21] | 31,484,407 | 0, 1, 2 | 68.85 ± 0.23 | 77.95 ± 0.54 | 84.51 | 0.2169 |
| B | CRNN-CTC [26, 9] | 7,846,859 | 0, 1, 2 | 71.98 ± 0.11 | 79.18 ± 0.28 | 86.19 | 0.1953 |

TABLE Table 17B. Baseline test regression metrics for the two image settings

| Setting | Model | Parameters | Seeds | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 0.9374 ± 0.0029 | 0.087 ± 0.004 | 0.670 ± 0.016 | 0.9384 ± 0.0029 |
| A | VGG-GRU with mean pooling [7, 2] | 6,005,778 | 0, 1, 2 | 0.9346 ± 0.0003 | 0.091 ± 0.001 | 0.684 ± 0.001 | 0.9358 ± 0.0002 |
| A | Multi-head CNN [21] | 31,484,407 | 0, 1, 2 | 0.9287 ± 0.0024 | 0.098 ± 0.002 | 0.715 ± 0.012 | 0.9301 ± 0.0022 |
| A | CRNN-CTC [26, 9] | 7,846,859 | 0, 1, 2 | 0.9353 ± 0.0029 | 0.089 ± 0.004 | 0.681 ± 0.016 | 0.9365 ± 0.0029 |
| B | Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 0.5134 ± 0.0052 | 0.688 ± 0.006 | 1.867 ± 0.010 | 0.5774 ± 0.0037 |
| B | VGG-GRU with mean pooling [7, 2] | 6,005,778 | 0, 1, 2 | 0.5067 ± 0.0105 | 0.696 ± 0.010 | 1.880 ± 0.020 | 0.5738 ± 0.0066 |
| B | Multi-head CNN [21] | 31,484,407 | 0, 1, 2 | 0.4147 ± 0.0241 | 0.799 ± 0.022 | 2.048 ± 0.042 | 0.5194 ± 0.0125 |
| B | CRNN-CTC [26, 9] | 7,846,859 | 0, 1, 2 | 0.4472 ± 0.0164 | 0.755 ± 0.019 | 1.990 ± 0.030 | 0.5383 ± 0.0114 |

Setting A is substantially easier than Setting B. The attentive model reaches 95.72 ± 0.17 percent exact match in Setting A and 71.76 ± 0.11 percent in Setting B. The crop therefore changes difficulty more than the choice among the three main decoder families.

In Setting A, the Attentive VGG-GRU [7, 2, 4] has the highest valid-position R² and NSE. The CRNN-CTC [26, 9] has the highest exact match at 96.00 ± 0.14 percent. The Multi-head CNN [21] performs worst despite having more than five times as many parameters as the Attentive VGG-GRU [7, 2, 4].

In Setting B, the VGG-GRU with mean pooling [7, 2] slightly exceeds the Attentive VGG-GRU [7, 2, 4] in exact match. The Attentive VGG-GRU [7, 2, 4] has higher valid-position R² and r². These results do not establish a general advantage for attention. They show similar performance for attentive and pooled decoding under the whole-image protocol.

The Attentive VGG-GRU [7, 2, 4] sentinel R² and NSE values are 0.8964 ± 0.0056 in Setting A and 0.2932 ± 0.0086 in Setting B. The corresponding sentinel RMSE values are 0.874 ± 0.024 and 2.477 ± 0.027. The lower Setting B values reflect missing and extra output digits.

TABLE Table 18A. Improvement and architecture comparison on the Setting B test sequence metrics

| Variant | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 71.76 ± 0.11 | 80.58 ± 0.11 | 86.84 | 0.1915 |
| Attentive VGG-GRU with bidirectional rescoring [23] | about 12.4M | 0, 1, 2 | 73.20 ± 0.05 | 81.39 ± 0.18 | 87.74 | 0.1832 |
| Attentive VGG-GRU with random resized crop [32] | 6,202,898 | 0, 1, 2 | 73.71 ± 0.20 | 82.25 ± 0.08 | 87.00 | 0.1755 |
| Attentive VGG-GRU with label smoothing [32] | 6,202,898 | 0, 1, 2 | 72.20 ± 0.16 | 80.74 ± 0.22 | 87.38 | 0.1892 |
| Attentive VGG-GRU with spatial transformer [8] | 6,389,592 | 0, 1, 2 | 73.77 ± 0.47 | 81.72 ± 0.43 | 87.77 | 0.1801 |
| Attentive VGG-GRU with 96-pixel input [7, 2, 4] | 6,205,970 | 0, 1, 2 | 75.71 ± 0.09 | 83.86 ± 0.12 | 88.84 | 0.1596 |
| Improved VGG-GRU [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 79.20 ± 0.87 | 86.64 ± 0.74 | 89.63 | 0.1358 |
| ResNet-18 GRU [6, 2] | 12,873,176 | 0, 1, 2 | 81.60 ± 0.58 | 88.48 ± 0.46 | 91.02 | 0.1172 |
| Improved VGG-GRU with CTC loss [9] | 6,397,283 | 0 | 80.42 | 87.50 | 89.89 | 0.1278 |
| ResNet-18 GRU (narrow) [6, 2] | 6,387,620 | 0 | 81.45 | 88.36 | 91.19 | 0.1188 |
| Improved VGG-GRU (wide) [7, 2, 4] | 12,863,624 | 0 | 79.70 | 87.23 | 90.05 | 0.1308 |
| VGG with SS2D Mamba mixer [12] | 6,917,464 | 0 | 79.15 | 86.59 | 89.91 | 0.1373 |
| VGG with BiGRU mixer (SS2D control) [2, 7] | 6,919,768 | 0 | 79.76 | 87.10 | 90.14 | 0.1319 |
| VGG with zigzag Mamba mixer [13] | 6,385,496 | 0 | 79.49 | 86.77 | 89.69 | 0.1344 |
| VGG with BiGRU mixer (zigzag control) [2, 7] | 6,384,252 | 0 | 79.36 | 86.81 | 89.13 | 0.1339 |
| Improved VGG-GRU with five-crop inference [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 80.12 ± 0.84 | 87.42 ± 0.69 | 90.01 | 0.1296 |

TABLE Table 18B. Improvement and architecture comparison on the Setting B test regression metrics

| Variant | Parameters | Seeds | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [7, 2, 4] | 6,202,898 | 0, 1, 2 | 0.5134 ± 0.0052 | 0.688 ± 0.006 | 1.867 ± 0.010 | 0.5774 ± 0.0037 |
| Attentive VGG-GRU with bidirectional rescoring [23] | about 12.4M | 0, 1, 2 | 0.5322 ± 0.0109 | 0.659 ± 0.012 | 1.831 ± 0.021 | 0.5918 ± 0.0075 |
| Attentive VGG-GRU with random resized crop [32] | 6,202,898 | 0, 1, 2 | 0.5639 ± 0.0057 | 0.624 ± 0.005 | 1.768 ± 0.012 | 0.6145 ± 0.0040 |
| Attentive VGG-GRU with label smoothing [32] | 6,202,898 | 0, 1, 2 | 0.5067 ± 0.0091 | 0.692 ± 0.011 | 1.880 ± 0.017 | 0.5740 ± 0.0065 |
| Attentive VGG-GRU with spatial transformer [8] | 6,389,592 | 0, 1, 2 | 0.5351 ± 0.0167 | 0.654 ± 0.021 | 1.825 ± 0.033 | 0.5936 ± 0.0112 |
| Attentive VGG-GRU with 96-pixel input [7, 2, 4] | 6,205,970 | 0, 1, 2 | 0.5954 ± 0.0077 | 0.573 ± 0.008 | 1.703 ± 0.016 | 0.6403 ± 0.0060 |
| Improved VGG-GRU [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 0.6584 ± 0.0183 | 0.481 ± 0.024 | 1.564 ± 0.042 | 0.6908 ± 0.0155 |
| ResNet-18 GRU [6, 2] | 12,873,176 | 0, 1, 2 | 0.7121 ± 0.0107 | 0.409 ± 0.016 | 1.436 ± 0.027 | 0.7354 ± 0.0089 |
| Improved VGG-GRU with CTC loss [9] | 6,397,283 | 0 | 0.6889 | 0.442 | 1.493 | 0.7164 |
| ResNet-18 GRU (narrow) [6, 2] | 6,387,620 | 0 | 0.7140 | 0.410 | 1.432 | 0.7364 |
| Improved VGG-GRU (wide) [7, 2, 4] | 12,863,624 | 0 | 0.6858 | 0.450 | 1.501 | 0.7126 |
| VGG with SS2D Mamba mixer [12] | 6,917,464 | 0 | 0.476 | 0.476 | 1.546 | 0.6974 |
| VGG with BiGRU mixer (SS2D control) [2, 7] | 6,919,768 | 0 | 0.469 | 0.469 | 1.556 | 0.6942 |
| VGG with zigzag Mamba mixer [13] | 6,385,496 | 0 | 0.476 | 0.476 | 1.560 | 0.6938 |
| VGG with BiGRU mixer (zigzag control) [2, 7] | 6,384,252 | 0 | 0.463 | 0.463 | 1.527 | 0.7046 |
| Improved VGG-GRU with five-crop inference [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 0.6745 ± 0.0162 | 0.455 ± 0.022 | 1.527 ± 0.038 | 0.7043 ± 0.0138 |

The individual changes have different effects. The Attentive VGG-GRU with bidirectional rescoring [23] raises exact match to 73.20 ± 0.05 percent. The Attentive VGG-GRU with random resized crop [32] reaches 73.71 ± 0.20 percent. The Attentive VGG-GRU with label smoothing [32] reaches 72.20 ± 0.16 percent. The Attentive VGG-GRU with spatial transformer [8] reaches 73.77 ± 0.47 percent. The Attentive VGG-GRU with 96-pixel input reaches 75.71 ± 0.09 percent. Higher resolution therefore gives a larger gain than the spatial transformer alone in this experiment. The Improved VGG-GRU reaches 79.20 ± 0.87 percent.

FIG fig_task3_length | Figure 13. Exact match varies by number length, with separate digit and sequence error types.

The ResNet-18 GRU [6, 2] reaches 81.60 ± 0.58 percent exact match. Its valid-position RMSE is 1.436 ± 0.027 compared with 1.564 ± 0.042 for the Improved VGG-GRU. The ResNet-18 GRU (narrow) [6, 2] reaches 81.45 percent with nearly the same parameter count as the Improved VGG-GRU. This conditional comparison suggests that the ResNet gain is not only a capacity effect. The ResNet-18 GRU (narrow) uses one seed.

The Improved VGG-GRU (wide) [7, 2, 4] reaches 79.70 percent with 12,863,624 parameters. Widening the VGG encoder does not reproduce the ResNet result. The Improved VGG-GRU with CTC loss [9] reaches 80.42 percent with one seed. Its exact-match difference from the Improved VGG-GRU is 0.0060 with a 95 percent interval from 0.0016 to 0.0103. Its RMSE interval includes zero.

The VGG with SS2D Mamba mixer [12] reaches 79.15 percent, below its matched VGG with BiGRU mixer (SS2D control) [2, 7] at 79.76 percent. The VGG with zigzag Mamba mixer [13] reaches 79.49 percent, while its VGG with BiGRU mixer (zigzag control) [2, 7] reaches 79.36 percent. These one-seed comparisons do not show a consistent advantage for the spatial state-space mixers [14].

The Improved VGG-GRU with five-crop inference reaches 80.12 ± 0.84 percent. Its exact-match difference from the Improved VGG-GRU is 0.0092 with a 95 percent interval from 0.0071 to 0.0113. It improves the observed test result without changing the parameter count, but it increases inference cost.

TABLE Table 19. Selected sentinel metrics on the Setting B test set

| Variant | Parameters | Seeds | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Improved VGG-GRU [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 0.4589 ± 0.0216 | 0.749 ± 0.030 | 2.143 ± 0.049 | 0.5185 ± 0.0172 |
| ResNet-18 GRU [6, 2] | 12,873,176 | 0, 1, 2 | 0.5297 ± 0.0103 | 0.645 ± 0.021 | 1.980 ± 0.026 | 0.5737 ± 0.0087 |
| Improved VGG-GRU with CTC loss [9] | 6,397,283 | 0 | 0.4730 | 0.718 | 2.116 | 0.5303 |
| ResNet-18 GRU (narrow) [6, 2] | 6,387,620 | 0 | 0.5197 | 0.647 | 1.992 | 0.5667 |
| Improved VGG-GRU (wide) [7, 2, 4] | 12,863,624 | 0 | 0.4928 | 0.709 | 2.073 | 0.5431 |
| VGG with SS2D Mamba mixer [12] | 6,917,464 | 0 | 0.4703 | 0.740 | 2.118 | 0.5275 |
| VGG with zigzag Mamba mixer [13] | 6,385,496 | 0 | 0.4521 | 0.749 | 2.157 | 0.5166 |
| Improved VGG-GRU with five-crop inference [7, 2, 4, 8, 32] | 6,391,640 | 0, 1, 2 | 0.4690 ± 0.0256 | 0.726 ± 0.035 | 2.123 ± 0.058 | 0.5266 ± 0.0198 |

The valid-position and sentinel conventions produce the same broad ordering. Sentinel scores are lower because missing and extra digits receive a penalty. The squared Pearson correlation remains separate from R² and NSE.

Validation exact match was already saturated at 93.41 to 93.76 percent for the newer variants. A pre-set requirement of at least 1 point of validation gain selected no newer variant. The test gains are therefore exploratory rather than confirmed improvements. This limitation is especially important for the one-seed results.

FIG fig_task3_forest | Figure 14. Paired image-level differences between variants and controls with 95 percent bootstrap intervals.

FIG fig_task3_valtest | Figure 15. Validation and test exact match for the Setting B variants.

The paired bootstrap uses 10,000 image-level replicates [19]. It measures image-sampling uncertainty. It does not measure training-seed uncertainty. The ResNet-18 GRU comparison uses three seeds for both aggregates. The ResNet-18 GRU (narrow), Improved VGG-GRU (wide), Improved VGG-GRU with CTC loss, VGG with SS2D Mamba mixer, and VGG with zigzag Mamba mixer comparisons use one seed for the newer variant.

#### Decoding analysis

The primary decoder is beam search for the GRU models. Alternative decodings include minimum Bayes-risk selection from the n-best list [24], length rescoring, and forward-backward DRAM rescoring [23]. The CTC model uses prefix beam search. The multi-head CNN uses exact maximum a posteriori decoding from its independent length and digit heads.

MBR selects a candidate with low expected loss under the candidate distribution. Length rescoring changes the preference for candidate lengths. DRAM rescoring adds a right-to-left sequence score to the forward score. These methods do not change encoder parameters.

TABLE Table 20. Sequence decoding procedures

| Model family | Primary decoding | Secondary or diagnostic decoding | Parameters | Seeds |
| --- | --- | --- | ---: | --- |
| Attentive VGG-GRU [7, 2, 4] | Beam search | MBR, length rescoring, DRAM rescoring | 6,202,898 | 0, 1, 2 |
| VGG-GRU with mean pooling [7, 2] | Beam search | Greedy decoding | 6,005,778 | 0, 1, 2 |
| CRNN-CTC [26, 9] | CTC prefix beam search | Greedy best path | 7,846,859 | 0, 1, 2 |
| Multi-head CNN [21] | Exact MAP from length and digit heads | Greedy head selection | 31,484,407 | 0, 1, 2 |

FIG fig_task3_decoding | Figure 16. Primary beam and secondary MBR, length-rescored, and DRAM decodings are shown for both image settings.

The attentive image-to-sequence model performs well when localization is supplied. The whole-image setting exposes the main difficulty. Higher resolution and the combined recipe improve observed test performance, while validation remains saturated.

The strongest result comes from the ResNet encoder. The parameter-matched ResNet-18 GRU (narrow) comparison suggests that the gain is architectural as well as capacity-related. The widened VGG control does not match it.

The Mamba mixers do not show a consistent benefit over matched BiGRU controls. The VGG with SS2D Mamba mixer is below its control, while the VGG with zigzag Mamba mixer is close to its control. These comparisons use one seed and support conditional conclusions only. The results identify promising architectures and failure modes, but they do not establish universal superiority.