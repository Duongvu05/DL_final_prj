## 3. Task 3 - Image-to-Sequence Prediction

### 3.1. Dataset Description

We used the Street View House Numbers dataset in Format 1 with full house-number labels. The official download page is [SVHN Format 1](https://ufldl.stanford.edu/housenumbers/). The dataset contains house-number digits collected from Google Street View photos [20]. The task uses images with one or more ordered digits.

The raw files are `train.tar.gz`, `extra.tar.gz`, and `test.tar.gz`. Images are RGB PNG files with variable original sizes. Each image has digit bounding boxes and an ordered sequence label. Digits are ordered by increasing bounding-box position from left to right. The MATLAB label 10 is converted to digit 0.

The train and extra files were merged before splitting. One image with more than five digits was removed. The merged pool then contained 235,754 images. We created a 90 percent train split and a 10 percent validation split within each sequence length. The split used SHA1 of a salt and the directory or file name. The official test file remained untouched.

We used two settings. Setting A is the oracle-crop setting. It uses the union of the digit boxes. We made this union square around its center, expanded it by 1.3 times, clamped it to the original image, and resized it to 64 by 64 RGB pixels. This process uses ground-truth localization. The training loader takes a random 54 by 54 crop from the cached image and applies ColorJitter. Evaluation uses the center 54 by 54 crop.

Setting B is the whole-image setting. It does not use digit boxes at any stage. The original image is resized to 64 by 64 in Phase 1. The improvement study and Phase B use a 96 by 96 cache with a random 80 by 80 training crop and a center 80 by 80 evaluation crop. The resize ignores the original aspect ratio in both settings. The same records and split assignments are used in both settings.

The length distribution is highly unbalanced. Two and three digit numbers account for most images. Five and six digit numbers are rare in the raw sources. The maximum supported output length is five. The single six digit image was removed with the other labels longer than five digits.

TABLE Table 15. SVHN dataset composition

| Source or split | Images | One digit | Two digits | Three digits | Four digits | Five digits |
|---|---:|---:|---:|---:|---:|---:|
| Official train | 33,402 | 5,137 | 18,130 | 8,691 | 1,434 | 9 |
| Official extra | 202,353 | 9,385 | 71,726 | 106,789 | 14,338 | 115 |
| Official test | 13,068 | 2,483 | 8,356 | 2,081 | 146 | 2 |
| Merged pool after filtering | 235,754 | 14,522 | 90,711 | 115,480 | 15,772 | 124 |
| Train split | 212,180 | 13,070 | 80,871 | 103,932 | 14,195 | 112 |
| Validation split | 23,574 | 1,452 | 8,985 | 11,548 | 1,577 | 12 |
| Test split | 13,068 | 2,483 | 8,356 | 2,081 | 146 | 2 |

The median union-box width in the oracle-crop protocol is 59 pixels on the train sources and 39 pixels on the test source. The train 5th and 95th percentiles are 29 and 141 pixels. The corresponding test percentiles are 23 and 91 pixels. These values show that the official test images often contain smaller digit regions than the merged train and extra images.

The validation split is random within the merged train and extra files. The official test set comes from a different source. The extra images are mostly easy, so validation is easier than test. This difference is important when interpreting the later validation results.

The output vocabulary contains padding, start-of-sequence, end-of-sequence, and ten digit tokens.

EQ token = 3 + digit

The cached image canvas is 64 by 64 by 3 for Phase 1. The later whole-image experiments use a 96 by 96 source cache and an 80 by 80 evaluation crop.

FIG fig_task3_examples | Figure 11. SVHN examples with ground truth, predicted sequence, and attention overlay for the oracle-crop and whole-image settings.

### 3.2. Problem Description

Title

Full house-number recognition from cropped and whole SVHN images.

Research objectives

- Measure the effect of oracle localization on image-to-sequence recognition.
- Compare an attentive CNN and GRU model with pooled, multi-head, and CTC baselines.
- Study targeted improvements for whole-image recognition.
- Compare ResNet and widened VGG token encoders at similar parameter budgets.
- Test CTC auxiliary supervision and spatial sequence mixers.
- Separate capacity effects from architectural effects with parameter-matched controls.
- Compare primary beam decoding with alternative sequence decodings.

Input

The input is one RGB image containing a house number. Setting A receives an oracle crop derived from the digit boxes. Setting B receives the complete original image without box information.

Output

The model predicts an ordered digit sequence with one to five digits. The decoder emits a start token, digit tokens, and an end token. A separate length head predicts the number of digits from one to five.

Main steps

- Prepare the SVHN records and construct the two image settings.
- Resize each image and apply the training or evaluation crop.
- Encode the image as a spatial token map.
- Add learned row and column position embeddings.
- Decode the digit sequence with an autoregressive GRU.
- Predict the sequence length from the mean token.
- Train with token-level sequence loss and a weighted length loss.
- Decode with beam search at evaluation time.
- Compare the predictions with the ground-truth strings under two numeric scoring conventions.

The problem is harder in Setting B because the model must identify the relevant digit region while recognizing the digits. Setting A supplies the digit region through oracle boxes. This difference isolates the effect of localization information.

### 3.3. Model Architecture and Design

The main encoder is a VGG-style convolutional network with batch normalization [7, 29]. It maps the image to a spatial feature map. The feature map is flattened into a token sequence in raster order. Learned row and column embeddings are added to preserve two-dimensional position. For a 54 pixel input, the standard encoder produces a 7 by 7 token grid. For a 64 pixel input, it produces an 8 by 8 grid. For an 80 pixel input, it produces a 10 by 10 grid.

The main decoder is a two-layer GRU decoder [2]. At each step, it embeds the previous token and combines that embedding with a visual context vector. The context vector comes from additive Bahdanau attention [4]. The decoder hidden state is the attention query. Each token receives a score from the query and every image token. A softmax converts the scores into attention weights. The attended context and the updated decoder state produce the next token logits.

The length head uses the mean image token. It predicts one of the five possible sequence lengths. The total training objective combines the sequence loss with the length loss. The length loss weight is 0.2 in the Phase 1 and later recipes.

The Phase 1 training recipe uses a batch size of 64, a learning rate of 3.0e-4, weight decay of 1.0e-4, gradient clipping at 5.0, and bfloat16 mixed precision. Training runs for up to 16 epochs. The learning rate drops at epoch 10 by a factor of 0.1. The training loader uses ColorJitter with strength 0.3. The decoder uses teacher forcing during training. Evaluation uses fully autoregressive decoding.

The main decoder uses beam search. For the GRU models, the primary beam width is selected on validation from widths 3, 5, and 10. The CTC model uses prefix beam search. The multi-head model uses exact maximum a posteriori selection over its length and digit heads.

FIG fig_task3_arch | Figure 12. CNN token encoder, position embeddings, attentive GRU decoder, length head, and beam search.

Phase 1 comparators

The pooled GRU keeps the same CNN and GRU structure but replaces attention with the mean token. This model tests whether learned spatial selection contributes beyond recurrent decoding.

The multi-head CNN follows the multi-object recognition design in [21]. It uses a flattened CNN map, two fully connected layers, one length head, and five digit heads. The loss includes length classification and digit classification for the true positions. It does not generate a sequence autoregressively.

The CRNN-CTC model uses convolutional pooling followed by a two-layer bidirectional LSTM and a CTC output layer [9, 26]. Its convolutional map has 14 time positions after pooling and height averaging. The output vocabulary contains the blank symbol and ten digits. CTC removes the need for explicit alignment during training.

TABLE Table 16. Phase 1 model inventory

| Model | Description | Parameters | Seeds | Device |
|---|---|---:|---:|---|
| I0 | Attentive VGG-BN CNN with two-layer GRU | 6,202,898 | 0, 1, 2 | A100 |
| Pooled GRU | Mean-token VGG-BN CNN with two-layer GRU | 6,005,778 | 0, 1, 2 | A100 |
| Multi-head CNN | Flattened CNN with length and digit heads | 31,484,407 | 0, 1, 2 | A100 |
| CRNN-CTC | CNN with bidirectional LSTM and CTC | 7,846,859 | 0, 1, 2 | A100 |

Improvement study

The improvement study focuses on Setting B. I1 adds a right-to-left decoder and applies forward-backward rescoring to the I0 beam n-best list. This follows the idea of bidirectional sequence scoring used in image recognition and attention-based decoding [23].

I2 adds a stronger decoding procedure. I3 adds the spatial transformer component. The affine spatial transformer predicts six affine parameters from a small localization CNN. Its last layer begins with zero weights and an identity bias, so training starts from the unwarped image [8].

I4 combines the spatial transformer with the higher resolution whole-image pipeline. I5 tests higher input resolution without the full combination. I6 combines the registered improvements I2, I3, I4, and I5. The I6 spatial transformer keeps the 80 by 80 crop size.

TABLE Table 17. Improvement study models on Setting B

| Variant | Main change | Parameters | Seeds | Test exact match |
|---|---|---:|---:|---:|
| I0 | Phase 1 attentive baseline | 6,202,898 | 0, 1, 2 | 71.76 ± 0.11% |
| I1 | Forward-backward DRAM rescoring | about 12.4M | 0, 1, 2 | 73.20 ± 0.05% |
| I2 | Decoding improvement | 6,202,898 | 0, 1, 2 | 73.71 ± 0.20% |
| I3 | Spatial transformer | 6,202,898 | 0, 1, 2 | 72.20 ± 0.16% |
| I4 | Spatial transformer and higher resolution | 6,389,592 | 0, 1, 2 | 73.77 ± 0.47% |
| I5 | Higher resolution | 6,205,970 | 0, 1, 2 | 75.71 ± 0.09% |
| I6 | Combined registered recipe | 6,391,640 | 0, 1, 2 | 79.20 ± 0.87% |

Phase B

Phase B tests five focused ideas. B4 replaces the VGG encoder with a stride-1 stem ResNet-18 encoder. The stem does not use max pooling. Later stages reduce the spatial resolution until the token grid matches the VGG grid. The full B4 model has 12,873,176 parameters.

B5 adds an auxiliary CTC loss to the token-map columns. The auxiliary loss weight is 0.3. The main autoregressive decoder remains unchanged.

R18-L narrows the ResNet channels to match the I6 parameter budget. It has 6,387,620 parameters. VGG-H widens the VGG-BN encoder to 12,863,624 parameters. These two models provide parameter-matched comparisons.

SS2D applies a two-layer selective state-space mixer to the 10 by 10 token map. It uses four scan orders and follows the two-dimensional selective scan design in [10, 11, 12]. Zigzag applies a two-layer continuous zigzag mixer with two scan orders. It follows the continuous scan direction studied in [13]. The SS2D and zigzag models have BiGRU mixer controls with nearly identical parameter counts. The comparison tests the mixer architecture under a similar budget.

The CUDA selective scan implementation from `mamba-ssm` was used for the Mamba mixers. An audit recorded 432,600 kernel calls for SS2D and 216,300 calls for zigzag. No fallback implementation was used.

Five-crop inference averages predictions from five spatial crops at test time. It changes inference only. It does not add trainable parameters.

TABLE Table 18. Phase B training and registration details

| Variant | Parameters | Seeds | Device | Mean training time in seconds | Rule status |
|---|---:|---:|---|---:|---|
| I6 reference | 6,391,640 | 0, 1, 2 | RTX 4090 | 1,140 | Reference |
| B4 ResNet18 | 12,873,176 | 0, 1, 2 | RTX 4090 | 1,728 | Not kept |
| B5 CTC auxiliary | 6,397,283 | 0 | RTX 4090 | 1,197 | Not kept |
| R18-L | 6,387,620 | 0 | RTX 4090 | 1,472 | Not kept |
| VGG-H | 12,863,624 | 0 | RTX 4090 | 1,389 | Not kept |
| SS2D | 6,917,464 | 0 | A100 | 3,276 | Not kept |
| SS2D control | 6,919,768 | 0 | A100 | 2,202 | Not kept |
| Zigzag | 6,385,496 | 0 | A100 | 3,027 | Not kept |
| Zigzag control | 6,384,252 | 0 | A100 | 1,991 | Not kept |

All Phase B round 4 models use one training seed, which is seed 0. Their bootstrap intervals describe uncertainty from image sampling. They do not describe uncertainty from multiple training seeds.

### 3.4. Experimental Results

The main metrics are exact match, character accuracy, length accuracy, normalized edit distance, R², NSE, MAE, and RMSE. Exact match requires the complete predicted string to equal the target string. Character accuracy measures digit-level correctness. Length accuracy measures the predicted sequence length.

Two numeric conventions are used. The valid-position convention scores only true digit positions. A missing predicted digit receives score 0. Extra predicted digits are invisible under this convention. The sentinel convention scores every position up to the longer string. A missing digit on either side receives the sentinel value 10.

R² and NSE are numerically identical in these experiments because both use the same formula on the same scored positions.

EQ R² = 1 - SSE / SST

EQ NSE = 1 - SSE / SST

The squared Pearson correlation r² is reported separately. It measures association between predicted and true digit values. It is not a replacement for R² or NSE.

Phase 1 comparison

Setting A is substantially easier than Setting B. The attentive model I0 reaches 95.72 ± 0.17 percent exact match on the test set in Setting A. The pooled GRU reaches 95.54 ± 0.11 percent. The CRNN-CTC model reaches 96.00 ± 0.14 percent. The multi-head CNN reaches 95.16 ± 0.05 percent.

The attentive model has the best valid-position R² and NSE among the Phase 1 models in Setting A except for the small differences between I0, pooled GRU, and CRNN-CTC. The CRNN-CTC model has 96.00 ± 0.14 percent exact match and 0.9353 ± 0.0029 valid-position R². The attention model has 0.9374 ± 0.0029. The multi-head model has the weakest result in this setting despite having more than five times as many parameters as I0.

TABLE Table 19. Phase 1 test results on Setting A

| Model | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 6,202,898 | 3 | 95.72 ± 0.17 | 97.61 ± 0.07 | 98.36 | 0.0227 | 0.9374 ± 0.0029 | 0.087 ± 0.004 | 0.670 ± 0.016 | 0.9384 ± 0.0029 | 0.8964 ± 0.0056 | 0.129 ± 0.007 | 0.874 ± 0.024 | 0.8983 ± 0.0054 |
| Pooled GRU | 6,005,778 | 3 | 95.54 ± 0.11 | 97.47 ± 0.04 | 98.32 | 0.0237 | 0.9346 ± 0.0003 | 0.091 ± 0.001 | 0.684 ± 0.001 | 0.9358 ± 0.0002 | 0.8906 ± 0.0014 | 0.135 ± 0.002 | 0.898 ± 0.006 | 0.8928 ± 0.0014 |
| Multi-head CNN | 31,484,407 | 3 | 95.16 ± 0.05 | 97.31 ± 0.01 | 98.04 | 0.0262 | 0.9287 ± 0.0024 | 0.098 ± 0.002 | 0.715 ± 0.012 | 0.9301 ± 0.0022 | 0.8818 ± 0.0008 | 0.145 ± 0.002 | 0.934 ± 0.004 | 0.8847 ± 0.0010 |
| CRNN-CTC | 7,846,859 | 3 | 96.00 ± 0.14 | 97.54 ± 0.12 | 98.38 | 0.0214 | 0.9353 ± 0.0029 | 0.089 ± 0.004 | 0.681 ± 0.016 | 0.9365 ± 0.0029 | 0.8989 ± 0.0042 | 0.124 ± 0.005 | 0.860 ± 0.019 | 0.9013 ± 0.0041 |

Setting B is much harder because the input contains background and the digit region has variable scale. I0 reaches 71.76 ± 0.11 percent exact match. The pooled GRU reaches 72.03 ± 0.03 percent. The CRNN-CTC model reaches 71.98 ± 0.11 percent. The multi-head model reaches 68.85 ± 0.23 percent.

The pooled GRU slightly exceeds I0 in exact match in Setting B, but I0 has higher valid-position R² and squared Pearson correlation. This result does not establish a general advantage for attention. It shows that both attentive and pooled decoding provide similar performance under the whole-image protocol.

TABLE Table 20. Phase 1 test results on Setting B

| Model | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 6,202,898 | 3 | 71.76 ± 0.11 | 80.58 ± 0.11 | 86.84 | 0.1915 | 0.5134 ± 0.0052 | 0.688 ± 0.006 | 1.867 ± 0.010 | 0.5774 ± 0.0037 | 0.2932 ± 0.0086 | 1.009 ± 0.012 | 2.477 ± 0.027 | 0.4019 ± 0.0071 |
| Pooled GRU | 6,005,778 | 3 | 72.03 ± 0.03 | 80.47 ± 0.14 | 86.88 | 0.1919 | 0.5067 ± 0.0105 | 0.696 ± 0.010 | 1.880 ± 0.020 | 0.5738 ± 0.0066 | 0.2847 ± 0.0101 | 1.012 ± 0.011 | 2.487 ± 0.022 | 0.3992 ± 0.0051 |
| Multi-head CNN | 31,484,407 | 3 | 68.85 ± 0.23 | 77.95 ± 0.54 | 84.51 | 0.2169 | 0.4147 ± 0.0241 | 0.799 ± 0.022 | 2.048 ± 0.042 | 0.5194 ± 0.0125 | 0.2049 ± 0.0389 | 1.057 ± 0.023 | 2.535 ± 0.044 | 0.3862 ± 0.0067 |
| CRNN-CTC | 7,846,859 | 3 | 71.98 ± 0.11 | 79.18 ± 0.28 | 86.19 | 0.1953 | 0.4472 ± 0.0164 | 0.755 ± 0.019 | 1.990 ± 0.030 | 0.5383 ± 0.0114 | 0.2590 ± 0.0160 | 0.975 ± 0.002 | 2.423 ± 0.019 | 0.4200 ± 0.0034 |

The crop setting therefore changes the difficulty more than the choice among the three main decoder families. Oracle localization raises exact match from about 72 percent to about 96 percent for the attentive model. This gap shows that localization is a major part of the whole-image task.

Improvement study

The I1 to I6 study shows that individual changes have different effects. I1 raises Setting B exact match from 71.76 ± 0.11 percent to 73.20 ± 0.05 percent. The paired bootstrap exact-match difference is 0.0144 with a 95 percent interval from 0.0123 to 0.0165. The RMSE difference is -0.0363 with a 95 percent interval from -0.0495 to -0.0223.

I2 reaches 73.71 ± 0.20 percent. I3 reaches 72.20 ± 0.16 percent. I4 reaches 73.77 ± 0.47 percent. I5 reaches 75.71 ± 0.09 percent. The higher resolution change in I5 therefore gives a larger improvement than the spatial transformer alone in this experiment. I6 reaches 79.20 ± 0.87 percent and has the best result in the three-seed improvement study.

TABLE Table 21. Improvement study results on the Setting B test set

| Variant | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 6,202,898 | 3 | 71.76 ± 0.11 | 80.58 ± 0.11 | 86.84 | 0.1915 | 0.5134 ± 0.0052 | 0.688 ± 0.006 | 1.867 ± 0.010 | 0.5774 ± 0.0037 | 0.2932 ± 0.0086 | 1.009 ± 0.012 | 2.477 ± 0.027 | 0.4019 ± 0.0071 |
| I1 | about 12.4M | 3 | 73.20 ± 0.05 | 81.39 ± 0.18 | 87.74 | 0.1832 | 0.5322 ± 0.0109 | 0.659 ± 0.012 | 1.831 ± 0.021 | 0.5918 ± 0.0075 | 0.3238 ± 0.0035 | 0.954 ± 0.007 | 2.407 ± 0.014 | 0.4243 ± 0.0029 |
| I2 | 6,202,898 | 3 | 73.71 ± 0.20 | 82.25 ± 0.08 | 87.00 | 0.1755 | 0.5639 ± 0.0057 | 0.624 ± 0.005 | 1.768 ± 0.012 | 0.6145 ± 0.0040 | 0.3344 ± 0.0219 | 0.957 ± 0.015 | 2.418 ± 0.039 | 0.4261 ± 0.0137 |
| I3 | 6,202,898 | 3 | 72.20 ± 0.16 | 80.74 ± 0.22 | 87.38 | 0.1892 | 0.5067 ± 0.0091 | 0.692 ± 0.011 | 1.880 ± 0.017 | 0.5740 ± 0.0065 | 0.3127 ± 0.0063 | 0.981 ± 0.007 | 2.428 ± 0.015 | 0.4174 ± 0.0030 |
| I4 | 6,389,592 | 3 | 73.77 ± 0.47 | 81.72 ± 0.43 | 87.77 | 0.1801 | 0.5351 ± 0.0167 | 0.654 ± 0.021 | 1.825 ± 0.033 | 0.5936 ± 0.0112 | 0.3384 ± 0.0053 | 0.943 ± 0.009 | 2.383 ± 0.015 | 0.4326 ± 0.0023 |
| I5 | 6,205,970 | 3 | 75.71 ± 0.09 | 83.86 ± 0.12 | 88.84 | 0.1596 | 0.5954 ± 0.0077 | 0.573 ± 0.008 | 1.703 ± 0.016 | 0.6403 ± 0.0060 | 0.4059 ± 0.0129 | 0.835 ± 0.013 | 2.239 ± 0.026 | 0.4808 ± 0.0093 |
| I6 | 6,391,640 | 3 | 79.20 ± 0.87 | 86.64 ± 0.74 | 89.63 | 0.1358 | 0.6584 ± 0.0183 | 0.481 ± 0.024 | 1.564 ± 0.042 | 0.6908 ± 0.0155 | 0.4589 ± 0.0216 | 0.749 ± 0.030 | 2.143 ± 0.049 | 0.5185 ± 0.0172 |

FIG fig_task3_length | Figure 13. Exact match by number length with the main length and digit error types.

Phase B results

The three-seed B4 model reaches 81.60 ± 0.58 percent exact match. It improves on I6 by 2.40 percentage points. Its valid-position RMSE is 1.436 ± 0.027 compared with 1.564 ± 0.042 for I6. The paired bootstrap exact-match difference is 0.0240 with a 95 percent interval from 0.0209 to 0.0270. The corresponding RMSE difference is -0.1282 with a 95 percent interval from -0.1513 to -0.1045.

R18-L has 6,387,620 parameters, which is almost the same as I6. It reaches 81.45 percent exact match with one seed. I6 has 6.39M parameters and reaches 79.20 percent with three seeds. The R18-L result therefore indicates that the ResNet gain is not only a capacity effect. This is a conditional comparison because R18-L uses one seed.

VGG-H has 12.86M parameters and reaches 79.70 percent exact match. Widening the VGG model to the larger parameter budget does not reproduce the ResNet result. B4 reaches 81.60 ± 0.58 percent with the same general budget as VGG-H, while VGG-H reaches 79.70 percent with one seed.

B5 reaches 80.42 percent exact match with one seed. Its exact-match bootstrap difference from I6 is 0.0060 with a 95 percent interval from 0.0016 to 0.0103. Its RMSE difference is -0.0269, with an interval from -0.0603 to 0.0071. The result supports a possible exact-match gain, but the interval for RMSE includes zero.

SS2D reaches 79.15 percent, below its matched BiGRU control at 79.76 percent. The exact-match difference is -0.0061, with a 95 percent interval from -0.0105 to -0.0018. Zigzag reaches 79.49 percent and its control reaches 79.36 percent. Their exact-match difference is 0.0013, with a 95 percent interval from -0.0028 to 0.0054. Zigzag therefore matches its control within the uncertainty of this one-seed comparison.

These results agree with the argument that a Mamba mixer is not automatically better than a recurrent mixer for every vision sequence task [14]. The SS2D and zigzag designs impose useful spatial scan structures, but the one-seed results do not show a consistent advantage over the matched BiGRU controls.

TABLE Table 22. Phase B primary test results on Setting B

| Variant | Parameters | Seeds | Exact % | Char acc % | Length acc % | Norm edit | Valid R² / NSE | Valid MAE | Valid RMSE | Valid r² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I6 | 6,391,640 | 3 | 79.20 ± 0.87 | 86.64 ± 0.74 | 89.63 | 0.1358 | 0.6584 ± 0.0183 | 0.481 ± 0.024 | 1.564 ± 0.042 | 0.6908 ± 0.0155 |
| B4 ResNet18 | 12,873,176 | 3 | 81.60 ± 0.58 | 88.48 ± 0.46 | 91.02 | 0.1172 | 0.7121 ± 0.0107 | 0.409 ± 0.016 | 1.436 ± 0.027 | 0.7354 ± 0.0089 |
| B5 CTC auxiliary | 6,397,283 | 1 | 80.42 | 87.50 | 89.89 | 0.1278 | 0.6889 | 0.442 | 1.493 | 0.7164 |
| R18-L | 6,387,620 | 1 | 81.45 | 88.36 | 91.19 | 0.1188 | 0.7140 | 0.410 | 1.432 | 0.7364 |
| VGG-H | 12,863,624 | 1 | 79.70 | 87.23 | 90.05 | 0.1308 | 0.6858 | 0.450 | 1.501 | 0.7126 |
| SS2D | 6,917,464 | 1 | 79.15 | 86.59 | 89.91 | 0.1373 | 0.6667 | 0.476 | 1.546 | 0.6974 |
| SS2D control | 6,919,768 | 1 | 79.76 | 87.10 | 90.14 | 0.1319 | 0.6622 | 0.469 | 1.556 | 0.6942 |
| Zigzag | 6,385,496 | 1 | 79.49 | 86.77 | 89.69 | 0.1344 | 0.6606 | 0.476 | 1.560 | 0.6938 |
| Zigzag control | 6,384,252 | 1 | 79.36 | 86.81 | 89.13 | 0.1339 | 0.6746 | 0.463 | 1.527 | 0.7046 |
| I6 with five crops | 6,391,640 | 3 | 80.12 ± 0.84 | 87.42 ± 0.69 | 90.01 | 0.1296 | 0.6745 ± 0.0162 | 0.455 ± 0.022 | 1.527 ± 0.038 | 0.7043 ± 0.0138 |

The five-crop inference variant reaches 80.12 ± 0.84 percent exact match. Its paired bootstrap exact-match difference from I6 is 0.0092, with a 95 percent interval from 0.0071 to 0.0113. It improves the test result without changing the parameter count, but it increases inference cost.

TABLE Table 23. Phase B sentinel metrics on the Setting B test set

| Variant | Parameters | Seeds | Sentinel R² / NSE | Sentinel MAE | Sentinel RMSE | Sentinel r² |
|---|---:|---:|---:|---:|---:|---:|
| I6 | 6,391,640 | 3 | 0.4589 ± 0.0216 | 0.749 ± 0.030 | 2.143 ± 0.049 | 0.5185 ± 0.0172 |
| B4 ResNet18 | 12,873,176 | 3 | 0.5297 ± 0.0103 | 0.645 ± 0.021 | 1.980 ± 0.026 | 0.5737 ± 0.0087 |
| B5 CTC auxiliary | 6,397,283 | 1 | 0.4730 | 0.718 | 2.116 | 0.5303 |
| R18-L | 6,387,620 | 1 | 0.5197 | 0.647 | 1.992 | 0.5667 |
| VGG-H | 12,863,624 | 1 | 0.4928 | 0.709 | 2.073 | 0.5431 |
| SS2D | 6,917,464 | 1 | 0.4703 | 0.740 | 2.118 | 0.5275 |
| SS2D control | 6,919,768 | 1 | 0.4586 | 0.732 | 2.135 | 0.5204 |
| Zigzag | 6,385,496 | 1 | 0.4521 | 0.749 | 2.157 | 0.5166 |
| Zigzag control | 6,384,252 | 1 | 0.4414 | 0.766 | 2.190 | 0.5067 |
| I6 with five crops | 6,391,640 | 3 | 0.4690 ± 0.0256 | 0.726 ± 0.035 | 2.123 ± 0.058 | 0.5266 ± 0.0198 |

The valid-position and sentinel results lead to the same broad ordering. The sentinel scores are lower because length errors and missing digits receive a penalty. This convention is more sensitive to extra and missing output tokens. The squared Pearson correlation remains separate from both R² and NSE.

TABLE Table 24. Paired bootstrap comparisons for Phase B

| Variant | Control | Seeds | Metric | Difference | 95 percent interval | Holm-adjusted p |
|---|---|---|---|---:|---|---:|
| B4 | I6 | 0, 1, 2 | Exact match | 0.0240 | 0.0209 to 0.0270 | 0.0007 |
| B4 | I6 | 0, 1, 2 | RMSE | -0.1282 | -0.1513 to -0.1045 | n/a |
| R18-L | I6 | 0 | Exact match | 0.0163 | 0.0117 to 0.0209 | 0.0007 |
| R18-L | I6 | 0 | RMSE | -0.0884 | -0.1243 to -0.0526 | n/a |
| B4 | VGG-H | 0 | Exact match | 0.0210 | 0.0166 to 0.0255 | 0.0007 |
| B4 | VGG-H | 0 | RMSE | -0.0858 | -0.1227 to -0.0482 | n/a |
| VGG-H | I6 | 0 | Exact match | -0.0012 | -0.0055 to 0.0030 | n/a |
| B5 | I6 | 0 | Exact match | 0.0060 | 0.0016 to 0.0103 | 0.0156 |
| B5 | I6 | 0 | RMSE | -0.0269 | -0.0603 to 0.0071 | n/a |
| I6 with five crops | I6 | 0, 1, 2 | Exact match | 0.0092 | 0.0071 to 0.0113 | 0.0007 |
| SS2D | SS2D control | 0 | Exact match | -0.0061 | -0.0105 to -0.0018 | 0.0120 |
| Zigzag | Zigzag control | 0 | Exact match | 0.0013 | -0.0028 to 0.0054 | 0.5442 |

The paired bootstrap uses 10,000 image-level replicates [19]. It measures paired image-sampling uncertainty. It does not replace repeated training seeds. The B4 comparisons use three seeds for the I6 and B4 aggregates. The R18-L, VGG-H, B5, SS2D, and zigzag comparisons use one seed for the Phase B variant.

Validation rule and interpretation

The registered keep rule required at least one point of improvement on validation exact match. No Phase B variant met this rule. Validation exact match was already saturated. The Phase B values range from 93.41 to 93.76 percent, while test exact match ranges from 79.15 to 81.60 percent.

TABLE Table 25. Validation exact match and registered rule

| Variant | Parameters | Seeds | Validation exact % | Test exact % | Rule status |
|---|---:|---:|---:|---:|---|
| I6 | 6,391,640 | 0, 1, 2 | 93.69, 93.52, 93.56 | 79.20 ± 0.87 | Reference |
| B4 ResNet18 | 12,873,176 | 0, 1, 2 | 93.71, 93.70, 93.74 | 81.60 ± 0.58 | Not kept |
| B5 CTC auxiliary | 6,397,283 | 0 | 93.70 | 80.42 | Not kept |
| R18-L | 6,387,620 | 0 | 93.73 | 81.45 | Not kept |
| VGG-H | 12,863,624 | 0 | 93.76 | 79.70 | Not kept |
| SS2D | 6,917,464 | 0 | 93.41 | 79.15 | Not kept |
| SS2D control | 6,919,768 | 0 | 93.64 | 79.76 | Not kept |
| Zigzag | 6,385,496 | 0 | 93.72 | 79.49 | Not kept |
| Zigzag control | 6,384,252 | 0 | 93.50 | 79.36 | Not kept |

The test gains are therefore exploratory. They are not confirmed improvements under the registered validation rule. This conclusion is especially important for one-seed Phase B results. A one-seed result supports a conditional comparison for the observed run. It does not estimate training-seed variation.

FIG fig_task3_forest | Figure 14. Paired image-level differences between Phase B variants and their controls with 95 percent bootstrap intervals.

FIG fig_task3_valtest | Figure 15. Validation and test exact match for the Setting B variants.

Decoding analysis

The primary decoder is beam search for the GRU models. Alternative decodings include minimum Bayes-risk selection from the n-best list [24], length rescoring, and forward-backward DRAM rescoring [23]. The CTC model uses prefix beam search. The multi-head CNN uses exact MAP decoding from its independent length and digit heads.

The secondary decodings help separate recognition errors from search errors. They do not change the encoder parameters. MBR uses the candidate distribution to select a sequence with low expected loss. Length rescoring changes the preference for candidate lengths. DRAM rescoring adds a right-to-left sequence score to the forward score. These methods are shown for both image settings.

TABLE Table 26. Sequence decoding procedures

| Model family | Primary decoding | Secondary or diagnostic decoding | Parameters | Seeds |
|---|---|---|---:|---:|
| Attentive GRU | Beam search | MBR, length rescoring, DRAM rescoring | 6,202,898 for I0 | 0, 1, 2 |
| Pooled GRU | Beam search | Greedy decoding | 6,005,778 | 0, 1, 2 |
| CRNN-CTC | CTC prefix beam search | Greedy best path | 7,846,859 | 0, 1, 2 |
| Multi-head CNN | Exact MAP from length and digit heads | Greedy head selection | 31,484,407 | 0, 1, 2 |

FIG fig_task3_decoding | Figure 16. Primary beam and secondary MBR, length-rescored, and DRAM decodings in both image settings.

Overall, the attentive image-to-sequence model performs well when localization is supplied. The whole-image setting exposes the main difficulty. The improvement study shows that higher resolution and the combined recipe improve test performance, while the validation split remains saturated. The strongest Phase B result comes from the ResNet encoder. The parameter-matched R18-L comparison suggests that the gain is architectural as well as capacity-related. The widened VGG control does not match it.

The Mamba experiments do not show a consistent benefit over matched BiGRU mixers. SS2D is below its control, while zigzag is close to its control. These comparisons use one seed and support only conditional conclusions. The results therefore support a cautious interpretation of the Phase B gains. They identify promising architectures and failure modes, but they do not establish universal superiority.