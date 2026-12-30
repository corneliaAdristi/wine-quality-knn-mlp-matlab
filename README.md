# Wine Quality Prediction with kNN and an MLP in MATLAB

Two small machine learning models written from scratch in MATLAB, without any toolbox functions. They predict the quality score of Portuguese Vinho Verde wines from 11 physicochemical measurements such as acidity, residual sugar, sulphates and alcohol.

This started as coursework for the Knowledge Based Systems class (Sistem Berbasis Pengetahuan) at the Department of Electrical Engineering, Universitas Indonesia, in 2022. The scripts were cleaned up and corrected in December 2026. See [Changes from the coursework version](#changes-from-the-coursework-version).

## Models

| Script | Data | Method |
|---|---|---|
| `wine_quality_knn.m` | red wine, 1,599 samples | k-nearest-neighbour prediction, with k chosen by 10-fold cross-validation |
| `wine_quality_mlp.m` | white wine, 4,898 samples | multilayer perceptron trained with online backpropagation and momentum |

### kNN

1. Random 70:30 split into training and test sets.
2. Features are standardised with the mean and standard deviation of the training set.
3. For every k from 1 to 50, the cross-validation error is the RMSE between the true quality and the mean quality of the k nearest training samples.
4. The k with the lowest error is used on the test set. The prediction is rounded to the nearest quality level.

### MLP

1. Quality levels are turned into one-hot targets.
2. Features are scaled to the range -5 to 5 and then standardised, both with statistics from the training set.
3. The network has 11 inputs, one hidden layer of 11 sigmoid neurons and one sigmoid output per quality level.
4. Hidden weights start from the Nguyen-Widrow initialisation.
5. Training is sample by sample with learning rate 0.3 and momentum 0.6 for 1,000 epochs.

## Results

Numbers from one run with the random seed fixed at 0 (MATLAB R2026a).

| Model | Result on the test set |
|---|---|
| kNN, red wine | k = 44, RMSE 0.661, exact quality level for 57.3 % of wines |
| MLP, white wine | exact quality level for 54.9 % of wines, within one level for 94.8 % |

For comparison, always answering with the most common quality level would be right for about 43 % of the red wines and 45 % of the white wines. So both models learn something, but the gain is modest. The classes are very unbalanced and the confusion matrices show that the rare levels (3, 4, 8 and 9) are almost never predicted. The MLP reaches 61.5 % on its own training set, so the limit comes from the model and the data rather than from overfitting.

| kNN: cross-validation error against k | MLP: training error per epoch |
|---|---|
| ![kNN cross-validation](results/knn_cv_rmse.png) | ![MLP training error](results/mlp_training_error.png) |

## Running

Open the repository folder in MATLAB (R2020a or newer, no toolboxes needed) and run either script:

```matlab
wine_quality_knn
wine_quality_mlp
```

Each script prints its metrics and a confusion matrix, and saves its plot to `results/`. The kNN script takes a few seconds and the MLP about half a minute.

## Files

| Path | Content |
|---|---|
| `wine_quality_knn.m` | kNN model for red wine |
| `wine_quality_mlp.m` | MLP model for white wine |
| `data/` | the two Wine Quality CSV files from the UCI Machine Learning Repository |
| `results/` | plots produced by the scripts |

## Changes from the coursework version

The 2022 scripts had several mistakes. The versions here fix them.

**MLP**

* The target was read from the first column of the data file, which is fixed acidity, and encoded as three classes. The script now uses the quality column as the target.
* Only 10 of the 11 measurements were used as features. All 11 are used now.
* The network had a single output neuron for a multi-class target. It now has one output per quality level.
* Each layer shared one scalar bias. Every neuron now has its own bias.
* Scaling used statistics of the whole dataset, so the test set leaked into training. Statistics now come from the training set only.
* The split was a fixed 4,000 to 898 samples. It is now a real 70:30 split.
* The per-element loops were replaced with vectorised code.

**kNN**

* Features were not scaled, so the distance was dominated by the sulfur dioxide columns. They are now standardised.
* The test used the last k of the search loop (100) instead of the k chosen by cross-validation.
* The model trained on the first 480 rows only. It now uses a random 70:30 split.
* Distances are computed with one matrix expression instead of nested loops.

## Credits and references

* Dataset: P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis, "Modeling wine preferences by data mining from physicochemical properties," *Decision Support Systems*, vol. 47, no. 4, pp. 547 to 553, 2009. [doi:10.1016/j.dss.2009.05.016](https://doi.org/10.1016/j.dss.2009.05.016). Files from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality).
* Weight initialisation: D. Nguyen and B. Widrow, "Improving the learning speed of 2-layer neural networks by choosing initial values of the adaptive weights," in *Proc. International Joint Conference on Neural Networks*, 1990.
* The coursework kNN script was adapted from a public MATLAB example of kNN on this dataset. The original source was not recorded. The script in this repository is a rewrite that keeps the same idea: cross-validation over k, the mean of the neighbours as the prediction and a confusion matrix of rounded predictions.
