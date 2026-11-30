# Part 3: Conclusion

This report studied neural sequence models and practical baselines for load forecasting and multi-digit image recognition. The results show that model choice depends on the task, data regime, parameter budget, and evaluation setting.

In Task 1, the BiGRU with attention [2, 4] reached 70.68 ± 0.76 kW RMSE. Window ridge regression [31] reached 68.78 kW RMSE. Window ridge regression [31] was stronger on the reported test period.

In Task 2, the LSTM encoder-decoder with attention [3, 4] predicts five future loads at t+1, t+2, t+3, t+4, and t+5. The report evaluates R², NSE, MAE, and RMSE. R² and NSE use the same formula, 1 - SSE / SST, so they are numerically identical. The squared Pearson correlation r² is reported separately because it measures association rather than the same error ratio [16]. Window ridge regression [31] reached 70.76 kW RMSE. The LSTM encoder-decoder with attention [3, 4] reached 73.66 ± 0.85 kW RMSE. Window ridge regression [31] was therefore the best practical model on the test period. The LSTM encoder-decoder with attention [3, 4] remains the required neural model. An ensemble with seasonal ridge regression [31], direct heads, and scheduled sampling did not beat window ridge regression [31]. The test period contains a regime shift, so these results do not establish universal superiority.

For Task 3 Setting A, the attentive VGG-GRU with random resized crop [7, 2, 4, 32] reached 96.11 ± 0.16 percent exact match with 6.20M trainable parameters. This result uses seeds 0, 1, and 2. Setting A uses an oracle crop, so it does not include the full difficulty of locating the digit string in the original image.

For Setting B, the ResNet-18 GRU [6] reached 81.60 ± 0.58 percent exact match with 12.87M trainable parameters. This result also uses seeds 0, 1, and 2. The Improved VGG-GRU [7, 2, 4, 8, 32] lower-budget reference reached 79.20 ± 0.87 percent with 6.39M parameters. ResNet-18 GRU (narrow) [6] reached 81.45 percent with 6.39M parameters and one seed, seed 0. It provides a promising conditional comparison at a matched budget. ResNet-18 GRU (narrow) [6], Improved VGG-GRU (wide) [7, 2, 4, 8, 32], VGG with SS2D Mamba mixer [7, 12], VGG with BiGRU mixer (SS2D control) [7, 2], VGG with zigzag Mamba mixer [7, 13], VGG with BiGRU mixer (zigzag control) [7, 2], and Improved VGG-GRU with CTC loss [7, 2, 4, 8, 9, 32] use one seed. These results do not establish training-seed stability.

The Setting B validation split is easy and saturated. Exact match is about 93.4 to 93.8 percent across the variants. Test gains are therefore exploratory rather than confirmed improvements. Bootstrap intervals measure image-sampling uncertainty, not training-seed uncertainty [19].

Overall, the report supports window ridge regression [31] as the strongest practical model for Task 2, the LSTM encoder-decoder with attention [3, 4] as the required neural forecaster, the attentive VGG-GRU with random resized crop [7, 2, 4, 32] for oracle-crop recognition, and the ResNet-18 GRU [6] as the strongest tested Setting B model at its larger budget. The main limitations are the Task 2 regime shift, the oracle crop in Setting A, the saturated validation split, and the one-seed design of the newer experiments.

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

[17] Holm S. 1979. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2).

[18] Diebold FX, Mariano RS. 1995. Comparing predictive accuracy. Journal of Business and Economic Statistics 13(3).

[19] Efron B, Tibshirani RJ. 1993. An introduction to the bootstrap. Chapman and Hall.

[20] Netzer Y, Wang T, Coates A, Bissacco A, Wu B, Ng AY. 2011. Reading digits in natural images with unsupervised feature learning. NIPS Workshop on Deep Learning and Unsupervised Feature Learning.

[21] Goodfellow IJ, Bulatov Y, Ibarz J, Arnoud S, Shet V. 2014. Multi-digit number recognition from street view imagery using deep convolutional neural networks. ICLR. arXiv 1312.6082.

[22] Trindade A. 2015. ElectricityLoadDiagrams20112014. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

[23] Ba J, Mnih V, Kavukcuoglu K. 2015. Multiple object recognition with visual attention. ICLR.

[24] Kumar S, Byrne W. 2004. Minimum Bayes-risk decoding for statistical machine translation. HLT-NAACL.

[25] Xu K et al. 2015. Show, attend and tell: neural image caption generation with visual attention. ICML.

[26] Shi B, Bai X, Yao C. 2017. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. IEEE TPAMI 39(11).

[27] Lai G, Chang WC, Yang Y, Liu H. 2018. Modeling long- and short-term temporal patterns with deep neural networks. SIGIR.

[28] Williams RJ, Zipser D. 1989. A learning algorithm for continually running fully recurrent neural networks. Neural Computation 1(2).

[29] Ioffe S, Szegedy C. 2015. Batch normalization: accelerating deep network training by reducing internal covariate shift. ICML.

[30] Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. 2014. Dropout: a simple way to prevent neural networks from overfitting. JMLR 15.

[31] Hoerl AR, Kennard RW. 1970. Ridge regression biased estimation for nonorthogonal problems. Technometrics.

[32] Szegedy C et al. 2016. Rethinking the inception architecture for computer vision. CVPR.