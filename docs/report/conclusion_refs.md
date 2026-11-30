# Part 3: Conclusion

This report studied practical and neural models for load forecasting and multi-digit image recognition. The results depend on the data regime, model design, and evaluation setting.

In Task 2, SR-LSTM (ours) forecasts five future loads from t+1 to t+5. It reaches 82.30 kW validation RMSE and 73.00 kW test RMSE, while Window ridge regression reaches 70.76 kW test RMSE and gives the best model on the test period. The attention variant reaches 84.02 kW validation RMSE and is not kept. The strong test result for Window ridge regression is consistent with findings that linear forecasters can perform well on time series [23, 24], although those studies do not directly test an LSTM at five hours.

R² and NSE use the same formula and are numerically identical. The squared Pearson correlation r² is reported separately as an association measure.

In Task 3 Setting A, CRNN-CTC [16, 8] reaches the highest exact match at 96.15 percent. The Attentive VGG-GRU [6, 2, 4] reaches 95.90 percent. These top baseline results are within sampling noise and should be treated as ties. Setting A uses an oracle crop and therefore evaluates recognition with supplied localization.

In Setting B, RSTA-GRU reaches 82.05 percent exact match, compared with baseline results from 71.82 to 72.10 percent. These baseline results are within sampling noise and should be treated as ties. The comparison with Attentive VGG-GRU is system-level because the models differ in encoder, spatial transformer, input and crop sizes, augmentation, label smoothing, parameter count, and GPU. RSTA-GRU expands to Residual Spatial-Transformer Attentive GRU and combines known components. The observed gain cannot be assigned to one component.

RSTA-GRU's validation exact match is 93.74 percent, compared with 92.68 percent for Attentive VGG-GRU. Its test error is 17.95 percent, compared with 28.18 percent for Attentive VGG-GRU, or 36 percent fewer errors. Validation error falls from 7.32 to 6.26 percent, or 15 percent fewer errors. The smaller validation gain may reflect a near-saturated validation score, but saturation is only a hypothesis.

The conclusions are limited by the oracle crop in Setting A, the different validation and test image sources, and development selection. About fifteen Setting B variants were trained, their test results were visible during development, and RSTA-GRU had the best test exact match. It was within 0.02 points of the best variant on validation. The findings apply to the tested data and protocols.

# References

[1] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997. https://doi.org/10.1162/neco.1997.9.8.1735

[2] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in Proc. 2014 Conf. Empirical Methods in Natural Language Processing (EMNLP), pp. 1724-1734, 2014. https://doi.org/10.3115/v1/D14-1179

[3] I. Sutskever, O. Vinyals, and Q. V. Le, "Sequence to sequence learning with neural networks," in Advances in Neural Information Processing Systems 27 (NIPS 2014), pp. 3104-3112, 2014.

[4] D. Bahdanau, K. Cho, and Y. Bengio, "Neural machine translation by jointly learning to align and translate," in Proc. 3rd Int. Conf. Learning Representations (ICLR), 2015. https://arxiv.org/abs/1409.0473

[5] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 770-778, 2016. https://doi.org/10.1109/CVPR.2016.90

[6] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in Proc. 3rd Int. Conf. Learning Representations (ICLR), 2015. https://arxiv.org/abs/1409.1556

[7] M. Jaderberg, K. Simonyan, A. Zisserman, and K. Kavukcuoglu, "Spatial transformer networks," in Advances in Neural Information Processing Systems 28 (NIPS 2015), pp. 2017-2025, 2015.

[8] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification, labelling unsegmented sequence data with recurrent neural networks," in Proc. 23rd Int. Conf. Machine Learning (ICML), pp. 369-376, 2006. https://doi.org/10.1145/1143844.1143891

[9] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. 7th Int. Conf. Learning Representations (ICLR), 2019. https://arxiv.org/abs/1711.05101

[10] J. E. Nash and J. V. Sutcliffe, "River flow forecasting through conceptual models part I, a discussion of principles," Journal of Hydrology, vol. 10, no. 3, pp. 282-290, 1970. https://doi.org/10.1016/0022-1694(70)90255-6

[11] Y. Netzer, T. Wang, A. Coates, A. Bissacco, B. Wu, and A. Y. Ng, "Reading digits in natural images with unsupervised feature learning," in NIPS Workshop on Deep Learning and Unsupervised Feature Learning, 2011.

[12] I. J. Goodfellow, Y. Bulatov, J. Ibarz, S. Arnoud, and V. Shet, "Multi-digit number recognition from street view imagery using deep convolutional neural networks," in Proc. 2nd Int. Conf. Learning Representations (ICLR), 2014. https://arxiv.org/abs/1312.6082

[13] A. Trindade, "ElectricityLoadDiagrams20112014," UCI Machine Learning Repository, 2015. https://doi.org/10.24432/C58C86

[14] J. Ba, V. Mnih, and K. Kavukcuoglu, "Multiple object recognition with visual attention," in Proc. 3rd Int. Conf. Learning Representations (ICLR), 2015. https://arxiv.org/abs/1412.7755

[15] S. Kumar and W. Byrne, "Minimum Bayes-risk decoding for statistical machine translation," in Proc. Human Language Technology Conf. North American Chapter of the Association for Computational Linguistics (HLT-NAACL), pp. 169-176, 2004.

[16] B. Shi, X. Bai, and C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 39, no. 11, pp. 2298-2304, 2017. https://doi.org/10.1109/TPAMI.2016.2646371

[17] G. Lai, W.-C. Chang, Y. Yang, and H. Liu, "Modeling long- and short-term temporal patterns with deep neural networks," in Proc. 41st Int. ACM SIGIR Conf. Research and Development in Information Retrieval, pp. 95-104, 2018. https://doi.org/10.1145/3209978.3210006

[18] R. J. Williams and D. Zipser, "A learning algorithm for continually running fully recurrent neural networks," Neural Computation, vol. 1, no. 2, pp. 270-280, 1989. https://doi.org/10.1162/neco.1989.1.2.270

[19] S. Ioffe and C. Szegedy, "Batch normalization, accelerating deep network training by reducing internal covariate shift," in Proc. 32nd Int. Conf. Machine Learning (ICML), PMLR vol. 37, pp. 448-456, 2015.

[20] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout, a simple way to prevent neural networks from overfitting," Journal of Machine Learning Research, vol. 15, no. 56, pp. 1929-1958, 2014.

[21] A. E. Hoerl and R. W. Kennard, "Ridge regression, biased estimation for nonorthogonal problems," Technometrics, vol. 12, no. 1, pp. 55-67, 1970. https://doi.org/10.1080/00401706.1970.10488634

[22] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the inception architecture for computer vision," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 2818-2826, 2016. https://doi.org/10.1109/CVPR.2016.308

[23] A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are transformers effective for time series forecasting?" in Proc. AAAI Conf. Artificial Intelligence, vol. 37, no. 9, pp. 11121-11128, 2023. https://doi.org/10.1609/aaai.v37i9.26317

[24] W. Toner and L. Darlow, "An analysis of linear time series forecasting models," in Proc. 41st Int. Conf. Machine Learning (ICML), PMLR vol. 235, pp. 48404-48427, 2024.

[25] C. Szegedy, W. Liu, Y. Jia, P. Sermanet, S. Reed, D. Anguelov, D. Erhan, V. Vanhoucke, and A. Rabinovich, "Going deeper with convolutions," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 1-9, 2015. https://doi.org/10.1109/CVPR.2015.7298594
