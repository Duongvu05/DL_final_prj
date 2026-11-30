# Part 3: Conclusion

This report studied neural sequence models and practical baselines for load forecasting and multi-digit image recognition. The results show that model choice depends on the task, data regime, parameter budget, and evaluation setting.

For neural models, the tables report the best of the training runs, while deterministic baselines have a single result.

In Task 1, the BiGRU with attention [2, 4] reached 70.23 kW RMSE on the reported t+2 forecast. Window ridge regression [28] reached 68.78 kW RMSE. Window ridge regression was stronger on the test period.

In Task 2, the attentive LSTM encoder-decoder [3, 4] predicts five future loads at t+1, t+2, t+3, t+4, and t+5. The report evaluates R², NSE, MAE, and RMSE.

EQ R² = 1 - SSE / SST

R² and NSE use the same formula, so they are numerically identical. The squared Pearson correlation r² is reported separately because it measures association rather than the same error ratio [16].

On validation, the attentive LSTM encoder-decoder reached 84.31 kW RMSE. Window ridge regression reached 88.32 kW RMSE. On the test period, window ridge regression reached 70.76 kW RMSE, while the attentive model reached 72.69 kW RMSE. Window ridge regression was therefore the best practical model on the test period. The attentive LSTM encoder-decoder remains the required neural model, but it is not the overall winner.

For Task 3 Setting A, CRNN-CTC [23, 9] reached the highest exact match at 96.15 percent with 7,846,859 parameters. The attentive VGG-GRU [7, 2, 4] reached 95.90 percent with 6,202,898 parameters. Setting A uses an oracle crop, so it isolates recognition after localization.

For Setting B, ResNet-18 GRU [6] reached 82.05 percent exact match with 12,873,176 parameters. The Improved VGG-GRU [7, 2, 4, 8, 29] reached 79.82 percent with 6,391,640 parameters. ResNet-18 GRU narrow [6] reached 81.45 percent with 6,387,620 parameters. It exceeded the Improved VGG-GRU by 1.63 percentage points at a similar parameter count.

Task 3 uses two numeric conventions. The valid-position convention scores only the true digit positions, assigns 0 to a missing predicted digit, and ignores extra predicted digits. The sentinel convention scores every position up to the longer string and assigns 10 to a missing digit on either side.

Under valid-position scoring, ResNet-18 GRU [6] reached 0.7154 for R² and NSE, 0.401 MAE, 1.428 RMSE, and 0.7387 for Pearson r². Under sentinel scoring, it reached 0.5373 for R² and NSE, 0.631 MAE, 1.964 RMSE, and 0.5805 for Pearson r².

The Setting B validation split is easy and saturated. Exact match is about 93.4 to 93.8 percent across the variants. A pre-set rule requiring at least 1 percentage point of validation gain kept none of the newer variants. The test gains are therefore exploratory rather than confirmed improvements.

Overall, the results support window ridge regression [28] as the strongest practical model for Task 2. The attentive LSTM encoder-decoder [3, 4] is the required neural forecaster. CRNN-CTC [23, 9] has the highest Setting A exact match. ResNet-18 GRU [6] has the highest tested Setting B exact match. The main limitations are the oracle crop in Setting A, the saturated Setting B validation split, and the dependence of model rankings on the evaluation setting.

# References

[1] Hochreiter S, Schmidhuber J. 1997. Long short-term memory. Neural Computation 9(8).

[2] Cho K, van Merrienboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, Bengio Y. 2014. Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP.

[3] Sutskever I, Vinyals O, Le QV. 2014. Sequence to sequence learning with neural networks. NeurIPS.

[4] Bahdanau D, Cho K, Bengio Y. 2015. Neural machine translation by jointly learning to align and translate. ICLR. arXiv 1409.0473.

[5] Vaswani A et al. 2017. Attention is all you need. NeurIPS.

[6] He K, Zhang X, Ren S, Sun J. 2016. Deep residual learning for image recognition. CVPR.

[7] Simonyan K, Zisserman A. 2015. Very deep convolutional networks for large-scale image recognition. ICLR.

[8] Jaderberg M, Simonyan K, Zisserman A, Kavukcuoglu K. 2015. Spatial transformer networks. NeurIPS.

[9] Graves A, Fernandez S, Gomez F, Schmidhuber J. 2006. Connectionist temporal classification. ICML.

[10] Gu A, Dao T. 2023. Mamba: linear-time sequence modeling with selective state spaces. arXiv 2312.00752.

[11] Zhu L et al. 2024. Vision Mamba: efficient visual representation learning with bidirectional state space model. ICML. arXiv 2401.09417.

[12] Liu Y et al. 2024. VMamba: visual state space model. arXiv 2401.10166.

[13] Yang C et al. 2024. PlainMamba: improving non-hierarchical Mamba in visual recognition. arXiv 2403.17695.

[14] Yu W, Wang X. 2024. MambaOut: do we really need Mamba for vision? arXiv 2405.07992.

[15] Loshchilov I, Hutter F. 2019. Decoupled weight decay regularization. ICLR.

[16] Nash JE, Sutcliffe JV. 1970. River flow forecasting through conceptual models part I. Journal of Hydrology 10(3).

[17] Netzer Y, Wang T, Coates A, Bissacco A, Wu B, Ng AY. 2011. Reading digits in natural images with unsupervised feature learning. NIPS Workshop on Deep Learning and Unsupervised Feature Learning.

[18] Goodfellow IJ, Bulatov Y, Ibarz J, Arnoud S, Shet V. 2014. Multi-digit number recognition from street view imagery using deep convolutional neural networks. ICLR. arXiv 1312.6082.

[19] Trindade A. 2015. ElectricityLoadDiagrams20112014. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

[20] Ba J, Mnih V, Kavukcuoglu K. 2015. Multiple object recognition with visual attention. ICLR.

[21] Kumar S, Byrne W. 2004. Minimum Bayes-risk decoding for statistical machine translation. HLT-NAACL.

[22] Xu K et al. 2015. Show, attend and tell: neural image caption generation with visual attention. ICML.

[23] Shi B, Bai X, Yao C. 2017. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. IEEE TPAMI 39(11).

[24] Lai G, Chang WC, Yang Y, Liu H. 2018. Modeling long- and short-term temporal patterns with deep neural networks. SIGIR.

[25] Williams RJ, Zipser D. 1989. A learning algorithm for continually running fully recurrent neural networks. Neural Computation 1(2).

[26] Ioffe S, Szegedy C. 2015. Batch normalization: accelerating deep network training by reducing internal covariate shift. ICML.

[27] Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. 2014. Dropout: a simple way to prevent neural networks from overfitting. JMLR 15.

[28] Hoerl AR, Kennard RW. 1970. Ridge regression biased estimation for nonorthogonal problems. Technometrics.

[29] Szegedy C et al. 2016. Rethinking the inception architecture for computer vision. CVPR.