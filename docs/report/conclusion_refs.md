# Part 3: Conclusion

This report studied neural sequence models and practical baselines for load forecasting and multi-digit image recognition. The experiments compared recurrent models, attention mechanisms, convolutional encoders, and state space models. The results show that model choice depends strongly on the task, data regime, parameter budget, and evaluation setting.

In Task 1, the attentive BiGRU reached 70.68 ± 0.76 kW RMSE, while the window ridge reached 68.78 kW RMSE. This result favors the ridge baseline on the reported test period.

The proposed Task 2 neural model is the registered attentive encoder-decoder. It predicts five future loads for hours t+1 through t+5 after the forecast origin. The window ridge is the strongest practical baseline on the test period. It reaches 70.76 kW RMSE, while the attentive encoder-decoder reaches 73.66 ± 0.85 kW RMSE. Lower RMSE is better, so the ridge is the stronger test-period model. This result shows the value of comparing deep models with simple local baselines. The test period also contains a regime shift. Therefore, test performance should not be interpreted as evidence of universal superiority. R² and NSE use the same formula in this report, so they are numerically identical. The squared Pearson correlation r² is reported separately because it measures association rather than the same error ratio [16].

For Task 3 Setting A, the proposed I2 recipe reached 96.11 ± 0.16 percent exact match with 6.20M trainable parameters. This result uses three seeds, namely seeds 0, 1, and 2. Setting A uses an oracle crop, so it does not represent the full difficulty of locating the digit string in the original image.

For Setting B, the proposed B4 ResNet-18 variant reached 81.60 ± 0.58 percent exact match with 12.87M trainable parameters. This result also uses three seeds. I6 provides the registered lower-budget reference at 79.20 ± 0.87 percent with 6.39M parameters. R18-L reached 81.45 percent with 6.39M parameters and one seed, seed 0. It is a promising budget-matched result, but it remains exploratory. The newest Phase B runs, including R18-L, VGG-H, SS2D, zigzag, their controls, and B5 with auxiliary CTC, use one seed. These results support conditional comparisons, but they do not establish training-seed stability [6] [9] [10].

The Setting B validation split is easy and saturated. Exact match is about 93.4 to 93.8 percent across the variants. The registered keep rule required at least one validation point and kept no Phase B variant. Thus, the observed test gains are exploratory and should not be presented as confirmed improvements. Bootstrap intervals measure image-sampling uncertainty, not training-seed uncertainty [19].

Overall, the report supports a practical ridge baseline for Task 2, an attentive LSTM encoder-decoder as the required neural forecaster, I2 for oracle-crop recognition, and B4 as the strongest tested Setting B model at its larger budget. The main limitations are the Task 2 regime shift, the oracle crop in Setting A, the saturated validation split, and the one-seed design of the newest experiments.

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