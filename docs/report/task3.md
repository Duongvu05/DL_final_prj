## 3. Task 3 - Image-to-Sequence Prediction

### 3.1. Dataset Description

We used the Street View House Numbers dataset with full house-number labels [11]. The images contain one or more ordered digits collected from Google Street View photos. Digit order follows the horizontal position of each bounding box. The MATLAB label 10 was converted to digit 0.

The raw data contain `train.tar.gz`, `extra.tar.gz`, and `test.tar.gz`. Images are RGB PNG files with variable sizes. Each image has digit boxes and an ordered sequence label.

The train and validation splits come from the official train and extra files. The test split is the official test set. One image with more than five digits was removed. We created a 90 percent train split and a 10 percent validation split within each sequence length. Split assignments used SHA1 of a salt and the directory or file name.

We used two image settings. Setting A is an oracle-crop setting. It uses the union of the digit boxes. We formed a square around the union-box center. Its side matched the larger union-box dimension and was expanded by 0.15 times that side on each side. The crop was clamped to the original image and resized to 64 by 64 RGB pixels. This process uses ground-truth localization. Training used a random 54 by 54 crop from the cached image with ColorJitter. Evaluation used the center 54 by 54 crop.

Setting B is the whole-image setting. It does not use digit boxes. The original image was resized to 64 by 64 for the baseline models. RSTA-GRU used a whole image resized to 96 by 96. Both settings used the same records and split assignments.

Two and three digit numbers account for most images. The maximum supported output length is five. The one label longer than five digits was removed.

TABLE Table 15. SVHN splits. Each row gives the number of images and the number of labels with one to five digits.

| Split | Images | One digit | Two digits | Three digits | Four digits | Five digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 212,180 | 13,070 | 80,871 | 103,932 | 14,195 | 112 |
| Validation | 23,574 | 1,452 | 8,985 | 11,548 | 1,577 | 12 |
| Test | 13,068 | 2,483 | 8,356 | 2,081 | 146 | 2 |

The median union-box width is 59 pixels for the train sources and 39 pixels for the test source. The train 5th and 95th percentiles are 29 and 141 pixels. The corresponding test percentiles are 23 and 91 pixels. The official test images therefore often contain smaller digit regions.

The validation split is random within the merged train and extra files. The official test set comes from a different source. The extra images are mostly easy, so validation is easier than test.

The output vocabulary contains padding, start-of-sequence, end-of-sequence, and ten digit tokens.

EQ token = 3 + digit

The cached image canvas is 64 by 64 by 3 for the baseline models. RSTA-GRU uses a 96 by 96 source cache.

### 3.2. Problem Description

The task is full house-number recognition from cropped and whole SVHN images.

The study measures the effect of oracle localization. It compares an Attentive VGG-GRU [6, 2, 4], a VGG-GRU with mean pooling [6, 2], a Multi-head CNN [12], a CRNN-CTC [16, 8], and the RSTA-GRU proposed model.

FIG fig_task3_examples | Figure 11. SVHN test examples from an Attentive VGG-GRU trained with random resized crop. (a) is the oracle-crop setting and (b) the whole-image setting. The first column is the input with the true and predicted strings. The other columns show where the decoder looks at each step. Brighter regions receive more attention.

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

The main encoder is a VGG-style convolutional network with batch normalization [6, 19]. It maps the image to a spatial feature map. The map is flattened into a token sequence in raster order. Learned row and column embeddings preserve two-dimensional position.

The main decoder is a two-layer GRU decoder [2]. At each step, it embeds the previous token and combines that embedding with a visual context vector. The context vector comes from additive attention [4]. The decoder hidden state is the attention query. Attention scores are computed for every image token, and a softmax produces the attention weights. The attended context and decoder state produce the next token logits.

The length head uses the mean image token. It predicts one of the five possible sequence lengths. The total objective combines sequence loss and length loss. The length loss weight is 0.2.

The training recipe uses a batch size of 64, a learning rate of 3.0e-4, weight decay of 1.0e-4, gradient clipping at 5.0, and bfloat16 mixed precision. Training runs for up to 16 epochs. The learning rate drops at epoch 10 by a factor of 0.1. The training loader uses ColorJitter with strength 0.3. Teacher forcing is used during training [18]. Evaluation uses autoregressive decoding.

For neural models, the tables report the best training run, while deterministic baselines have a single result.

The primary decoder uses beam search. For GRU models, validation selects the beam width from 3, 5, and 10. The CTC model uses prefix beam search. The multi-head model uses exact maximum a posteriori selection over its length and digit heads.

The proposed RSTA-GRU uses an identity-initialized affine spatial transformer with an 80 by 80 output and no box labels [7]. A ResNet-18 encoder with a stride-1 stem and no max pooling produces a 10 by 10 token grid [5]. Learned row and column embeddings preserve the spatial positions.

The RSTA-GRU uses the same two-layer attentive GRU decoder [2, 4] and length head as the Attentive VGG-GRU. The whole image is resized to 96 by 96. Training uses a random 80 by 80 crop, while testing uses a center 80 by 80 crop. Training also adds random resized crop with an area ratio from 0.70 to 1.00 and an aspect ratio from 3/4 to 4/3 [22]. Label smoothing of 0.05 is applied to the character and length losses [22]. The optimizer, schedule, batch size, number of epochs, and beam search match the baselines. The model has 12,873,176 trainable parameters and runs on an RTX 4090 GPU.

RSTA-GRU was run only in Setting B. There is no Setting A result for it.

FIG fig_task3_arch | Figure 12. Task 3 RSTA-GRU architecture. The whole image passes through the spatial transformer and the ResNet-18 encoder to a 10 by 10 token grid. Learned row and column embeddings preserve spatial position. The attentive GRU decoder emits digits one by one, and the length head predicts the number of digits.

The VGG-GRU with mean pooling [6, 2] keeps the same CNN and GRU structure but replaces attention with the mean token. This tests whether spatial selection contributes beyond recurrent decoding.

The Multi-head CNN [12] uses a flattened CNN map, two fully connected layers, one length head, and five digit heads. It predicts the digits independently for the true positions. It does not generate a sequence autoregressively.

The CRNN-CTC [16, 8] model uses convolutional pooling, a two-layer bidirectional LSTM, and a CTC output layer. Its convolutional map has 14 time positions after pooling and height averaging. The output vocabulary contains a blank symbol and ten digits.

TABLE Table 16. Task 3 models, baselines and the proposed model. Each row is one model with a short description, trainable parameters and the GPU used.

| Model | Description | Parameters | Device |
| --- | --- | ---: | --- |
| Attentive VGG-GRU [6, 2, 4] | Attentive VGG-BN CNN with two-layer GRU | 6,202,898 | A100 |
| VGG-GRU with mean pooling [6, 2] | Mean-token VGG-BN CNN with two-layer GRU | 6,005,778 | A100 |
| Multi-head CNN [12] | Flattened CNN with length and digit heads | 31,484,407 | A100 |
| CRNN-CTC [16, 8] | CNN with bidirectional LSTM and CTC | 7,846,859 | A100 |
| RSTA-GRU (ours) | Spatial transformer and ResNet-18 encoder with attentive GRU decoder | 12,873,176 | RTX 4090 |

### 3.4. Experimental Results

The main metrics are exact match, character accuracy, length accuracy, normalized edit distance, R², NSE, MAE, RMSE, and squared Pearson correlation r². Exact match requires the complete predicted string to equal the target string. Character accuracy measures digit-level correctness. Length accuracy measures predicted sequence length. Normalized edit distance is Levenshtein distance divided by the target sequence length.

The valid-position convention scores only true digit positions. A missing predicted digit receives score 0. Extra predicted digits are invisible. The sentinel convention scores every position up to the longer string. A missing digit on either side receives the sentinel value 10.

R² and NSE are numerically identical because both use the same formula on the same scored positions.

EQ R² = 1 - SSE / SST

EQ NSE = 1 - SSE / SST

The squared Pearson correlation r² is reported separately. It measures association between predicted and true digit values. It is not a replacement for R² or NSE.

TABLE Table 17A. Task 3 Setting A sequence metrics on the test set. Higher exact match, character accuracy and length accuracy are better. Lower normalized edit distance is better.

| Model | Parameters | Exact % | Char acc % | Length acc % | Norm edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [6, 2, 4] | 6,202,898 | 95.90 | 97.67 | 98.39 | 0.0219 |
| VGG-GRU with mean pooling [6, 2] | 6,005,778 | 95.63 | 97.50 | 98.31 | 0.0235 |
| Multi-head CNN [12] | 31,484,407 | 95.16 | 97.32 | 98.09 | 0.0263 |
| CRNN-CTC [16, 8] | 7,846,859 | 96.15 | 97.63 | 98.49 | 0.0207 |

TABLE Table 17B. Task 3 Setting A digit regression metrics on the test set under the valid-position convention. Higher R², NSE and r² are better. Lower MAE and RMSE are better.

| Model | Parameters | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² |
| --- | --- | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [6, 2, 4] | 6,202,898 | 0.9393 | 0.084 | 0.659 | 0.9403 |
| VGG-GRU with mean pooling [6, 2] | 6,005,778 | 0.9346 | 0.091 | 0.684 | 0.9358 |
| Multi-head CNN [12] | 31,484,407 | 0.9301 | 0.097 | 0.708 | 0.9315 |
| CRNN-CTC [16, 8] | 7,846,859 | 0.9386 | 0.086 | 0.663 | 0.9397 |

Setting A is easier than Setting B for every baseline model. The Attentive VGG-GRU reaches 95.90 percent exact match in Setting A and 71.82 percent in Setting B. The choice of image setting has a larger effect on exact match than the differences among the baseline models within either setting.

In Setting A, the Attentive VGG-GRU [6, 2, 4] has the highest valid-position R² and NSE. The CRNN-CTC [16, 8] has the highest exact match at 96.15 percent. The Multi-head CNN [12] performs worst despite having more than five times as many parameters as the Attentive VGG-GRU [6, 2, 4].

FIG fig_task3_length | Figure 13. Task 3 errors of the four baselines in the oracle-crop setting. (a) gives the exact match for each number length. (b) gives the share of test images that are too short, too long or have a wrong digit. Each color is one model.

TABLE Table 17C. Task 3 Setting B sequence metrics on the test set. Higher exact match, character accuracy and length accuracy are better. Lower normalized edit distance is better.

| Model | Parameters | Exact % | Char acc % | Length acc % | Norm edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [6, 2, 4] | 6,202,898 | 71.82 | 80.67 | 86.63 | 0.1910 |
| VGG-GRU with mean pooling [6, 2] | 6,005,778 | 72.00 | 80.59 | 86.80 | 0.1916 |
| Multi-head CNN [12] | 31,484,407 | 69.12 | 78.35 | 85.70 | 0.2143 |
| CRNN-CTC [16, 8] | 7,846,859 | 72.10 | 79.44 | 85.96 | 0.1938 |
| RSTA-GRU (ours) | 12,873,176 | 82.05 | 88.78 | 91.06 | 0.1136 |

TABLE Table 17D. Task 3 Setting B digit regression metrics on the test set under the valid-position convention. Higher R², NSE and r² are better. Lower MAE and RMSE are better.

| Model | Parameters | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² |
| --- | --- | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [6, 2, 4] | 6,202,898 | 0.5194 | 0.682 | 1.856 | 0.5817 |
| VGG-GRU with mean pooling [6, 2] | 6,005,778 | 0.5066 | 0.692 | 1.881 | 0.5736 |
| Multi-head CNN [12] | 31,484,407 | 0.4386 | 0.777 | 2.006 | 0.5314 |
| CRNN-CTC [16, 8] | 7,846,859 | 0.4660 | 0.735 | 1.956 | 0.5503 |
| RSTA-GRU (ours) | 12,873,176 | 0.7154 | 0.401 | 1.428 | 0.7387 |

In Setting B, RSTA-GRU has the best result on every metric in Table 17C and Table 17D. It reaches 82.05 percent exact match. This is 9.95 percentage points above the best baseline, CRNN-CTC at 72.10 percent. It is 10.23 percentage points above the Attentive VGG-GRU at 71.82 percent.

The Setting B validation split is easy and near saturation. Validation exact match is 93.74 percent for RSTA-GRU, 92.68 percent for the Attentive VGG-GRU, 92.79 percent for CRNN-CTC, 92.44 percent for VGG-GRU with mean pooling, and 91.78 percent for the Multi-head CNN. RSTA-GRU gains 1.06 points over the Attentive VGG-GRU on validation and 10.23 points on test. The validation gain is small because validation is near saturation. The test gain is large.

The valid-position R² and NSE of RSTA-GRU are 0.7154. Its valid-position MAE is 0.401, its valid-position RMSE is 1.428, and its valid-position r² is 0.7387. Its sentinel R² and NSE are 0.5373. Its sentinel MAE is 0.631, its sentinel RMSE is 1.964, and its sentinel r² is 0.5805.

The valid-position and sentinel conventions produce the same broad ordering. Sentinel scores are lower because missing and extra digits receive a penalty. The squared Pearson correlation remains separate from R² and NSE.

TABLE Table 19. Task 3 sentinel metrics for the baselines and the proposed model on the Setting B test set. Higher R², NSE and r² are better. Lower MAE and RMSE are better.

| Model | Parameters | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attentive VGG-GRU [6, 2, 4] | 6,202,898 | 0.2859 | 1.017 | 2.499 | 0.3959 |
| VGG-GRU with mean pooling [6, 2] | 6,005,778 | 0.2820 | 1.014 | 2.496 | 0.3965 |
| Multi-head CNN [12] | 31,484,407 | 0.2378 | 1.038 | 2.498 | 0.3904 |
| CRNN-CTC [16, 8] | 7,846,859 | 0.2598 | 0.973 | 2.427 | 0.4167 |
| RSTA-GRU (ours) | 12,873,176 | 0.5373 | 0.631 | 1.964 | 0.5805 |

RSTA-GRU has the best Setting B result on every metric under both scoring conventions. The result shows a clear difference between the easy validation split and the harder test split.

#### Decoding analysis

The primary decoder is beam search for the GRU models. Alternative decodings include minimum Bayes-risk selection from the n-best list [15], length rescoring, and forward-backward DRAM rescoring [14]. The CTC model uses prefix beam search. The multi-head CNN uses exact maximum a posteriori decoding from its independent length and digit heads.

MBR selects a candidate with low expected loss under the candidate distribution. Length rescoring changes the preference for candidate lengths. DRAM rescoring adds a right-to-left sequence score to the forward score. These methods do not change encoder parameters.

TABLE Table 20. Task 3 decoding procedures. Each row gives the primary decoder of a model family and the secondary decoders used for analysis.

| Model family | Primary decoding | Secondary or diagnostic decoding | Parameters |
| --- | --- | --- | ---: |
| Attentive VGG-GRU [6, 2, 4] | Beam search | MBR, length rescoring, DRAM rescoring | 6,202,898 |
| VGG-GRU with mean pooling [6, 2] | Beam search | Greedy decoding | 6,005,778 |
| CRNN-CTC [16, 8] | CTC prefix beam search | Greedy best path | 7,846,859 |
| Multi-head CNN [12] | Exact MAP from length and digit heads | Greedy head selection | 31,484,407 |
| RSTA-GRU (ours) | Beam search | None reported | 12,873,176 |

FIG fig_task3_decoding | Figure 16. Task 3 decoding procedures. Bars give the test exact match of the Attentive VGG-GRU with each decoder. (a) is the oracle-crop setting and (b) the whole-image setting.

The image-to-sequence models perform well when localization is supplied. The whole-image setting exposes the main difficulty. RSTA-GRU gives the strongest observed test result in this setting. The validation split remains near saturation.

The main limitations are the oracle crop in Setting A, the easy and saturated Setting B validation split, and the difference between the validation and test image sources. The results support conclusions about these evaluation settings. They do not establish universal superiority across other datasets or protocols.
