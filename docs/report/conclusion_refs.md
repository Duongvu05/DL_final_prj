# Part 3: Conclusion

This report studied practical and neural models for load forecasting and multi-digit image recognition. The results depend on the data regime, model design, and evaluation setting.

In Task 2, SR-LSTM (ours) forecasts five future loads from t+1 to t+5. It reaches 82.30 kW validation RMSE and 73.00 kW test RMSE, while Window ridge regression reaches 70.76 kW test RMSE and gives the best model on the test period. The attention variant reaches 84.02 kW validation RMSE and is not kept. The strong test result for Window ridge regression is consistent with findings that simple linear forecasters can outperform more complex neural forecasters on the Electricity benchmark [23, 24], although those studies compare linear models with Transformers at long horizons and do not directly test an LSTM at five hours.

R² and NSE use the same formula and are numerically identical. The squared Pearson correlation r² is reported separately as an association measure.

In Task 3 Setting A, CRNN-CTC [16, 8] reaches the highest exact match at 96.15 percent. The Attentive VGG-GRU [6, 2, 4] reaches 95.90 percent. Setting A uses an oracle crop and therefore evaluates recognition with supplied localization.

In Setting B, RSTA-GRU reaches 82.05 percent exact match. Its valid-position R² and NSE are 0.7154, its MAE is 0.401, its RMSE is 1.428, and its r² is 0.7387. Under sentinel scoring, its R² and NSE are 0.5373, its MAE is 0.631, its RMSE is 1.964, and its r² is 0.5805.

The Setting B validation split is easy and near saturation. RSTA-GRU reaches 93.74 percent validation exact match, compared with 92.68 percent for the Attentive VGG-GRU. The validation gain is small because validation is near saturation. The test gain is large. RSTA-GRU exceeds the Attentive VGG-GRU by 10.23 percentage points on test exact match.

The main limitations are the oracle crop in Setting A, the easy and saturated Setting B validation split, and the different image sources used for validation and test. Model rankings may change under another dataset, split, or evaluation convention.

# References

[1] Hochreiter S, Schmidhuber J. 1997. Long short-term memory. Neural Computation 9(8).

[2] Cho K, van Merrienboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, Bengio Y. 2014. Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP.

[3] Sutskever I, Vinyals O, Le QV. 2014. Sequence to sequence learning with neural networks. NeurIPS.

[4] Bahdanau D, Cho K, Bengio Y. 2015. Neural machine translation by jointly learning to align and translate. ICLR. arXiv 1409.0473.

[5] He K, Zhang X, Ren S, Sun J. 2016. Deep residual learning for image recognition. CVPR.

[6] Simonyan K, Zisserman A. 2015. Very deep convolutional networks for large-scale image recognition. ICLR.

[7] Jaderberg M, Simonyan K, Zisserman A, Kavukcuoglu K. 2015. Spatial transformer networks. NeurIPS.

[8] Graves A, Fernandez S, Gomez F, Schmidhuber J. 2006. Connectionist temporal classification. ICML.

[9] Loshchilov I, Hutter F. 2019. Decoupled weight decay regularization. ICLR.

[10] Nash JE, Sutcliffe JV. 1970. River flow forecasting through conceptual models part I. Journal of Hydrology 10(3).

[11] Netzer Y, Wang T, Coates A, Bissacco A, Wu B, Ng AY. 2011. Reading digits in natural images with unsupervised feature learning. NIPS Workshop on Deep Learning and Unsupervised Feature Learning.

[12] Goodfellow IJ, Bulatov Y, Ibarz J, Arnoud S, Shet V. 2014. Multi-digit number recognition from street view imagery using deep convolutional neural networks. ICLR. arXiv 1312.6082.

[13] Trindade A. 2015. ElectricityLoadDiagrams20112014. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

[14] Ba J, Mnih V, Kavukcuoglu K. 2015. Multiple object recognition with visual attention. ICLR.

[15] Kumar S, Byrne W. 2004. Minimum Bayes-risk decoding for statistical machine translation. HLT-NAACL.

[16] Shi B, Bai X, Yao C. 2017. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. IEEE TPAMI 39(11).

[17] Lai G, Chang WC, Yang Y, Liu H. 2018. Modeling long- and short-term temporal patterns with deep neural networks. SIGIR.

[18] Williams RJ, Zipser D. 1989. A learning algorithm for continually running fully recurrent neural networks. Neural Computation 1(2).

[19] Ioffe S, Szegedy C. 2015. Batch normalization: accelerating deep network training by reducing internal covariate shift. ICML.

[20] Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. 2014. Dropout: a simple way to prevent neural networks from overfitting. JMLR 15.

[21] Hoerl AR, Kennard RW. 1970. Ridge regression biased estimation for nonorthogonal problems. Technometrics.

[22] Szegedy C et al. 2016. Rethinking the inception architecture for computer vision. CVPR.

[23] Zeng A, Chen M, Zhang L, Xu Q. 2023. Are transformers effective for time series forecasting? AAAI 37(9), 11121-11128.

[24] Toner W, Darlow L. 2024. An analysis of linear time series forecasting models. ICML, PMLR 235, 48404-48427.
