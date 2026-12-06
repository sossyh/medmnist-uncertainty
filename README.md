# Knowing When the Model Doesn't Know

**Uncertainty Estimation for Medical Image Classification**

Final project for CSCI 6366: Neural Networks and Deep Learning, The George Washington University.

## Project Summary

Deep neural networks can produce highly confident predictions even when their predictions are incorrect or when they encounter inputs that differ significantly from their training data. In medical imaging, such overconfidence can be particularly dangerous. A model that confidently produces an incorrect diagnosis may pose a risk, whereas a model capable of recognizing its uncertainty and referring the case to a clinician provides a safer approach.

This project investigates the following research question:

> **Which deep learning techniques enable a neural network to recognize when its predictions should not be trusted?**

To explore this question, we train a convolutional neural network (CNN) on chest X-ray images to distinguish between normal cases and pneumonia. We then compare four approaches to predictive uncertainty estimation:

1. **Softmax Baseline:** Uses the model's maximum softmax probability as a measure of prediction confidence.
2. **Monte Carlo (MC) Dropout:** Keeps dropout active during inference, evaluates each image 30 times, and measures uncertainty based on the variation in predictions.
3. **Deep Ensemble:** Trains five independently initialized networks and combines their predictions through averaging.
4. **Temperature Scaling:** Learns a single temperature parameter using the validation set to recalibrate the model's softmax probabilities.

Each approach is evaluated across three data conditions:

- **Clean test data:** The original chest X-ray test set.
- **Corrupted test data:** The same test images subjected to noise, blur, and reduced contrast at five severity levels.
- **Out-of-distribution (OOD) data:** Breast ultrasound and retinal scans that the model has never encountered during training.

The evaluation includes accuracy, Expected Calibration Error (ECE), Negative Log-Likelihood (NLL), Brier score, AUROC for out-of-distribution detection, and accuracy versus coverage when the model abstains from making predictions on its most uncertain cases.

The final demonstration accepts a single medical image and returns a predicted class, an uncertainty score, and a flag indicating whether the case should be referred for further clinical review.

## Team Members

| Name | GitHub Username |
|---|---|
| Sosna Worku Achamyeleh | [@sossyh](https://github.com/sossyh) |
| Sinchana Manjula Prabhakara | [@sinchanaprabhakar](https://github.com/sinchanaprabhakar) |

## Datasets

All datasets used in this project are obtained from **MedMNIST v2**, a collection of standardized 28 × 28 medical images. These datasets are publicly available and can be downloaded automatically using the `medmnist` Python package.

| Dataset | Image Type | Classes | Role in This Project |
|---|---|---|---|
| PneumoniaMNIST | Pediatric chest X-ray | Normal, Pneumonia | Training, validation, and testing |
| BreastMNIST | Breast ultrasound | Not used | Out-of-distribution test set |
| OCTMNIST | Retinal OCT scan | Not used | Out-of-distribution test set |

**MedMNIST (Processed Versions Used in This Project)**

- Official dataset download (Zenodo): https://doi.org/10.5281/zenodo.10519652
- Project website: https://medmnist.com/
- Source code and data loader: https://github.com/MedMNIST/MedMNIST
- License: CC BY 4.0

**Original Sources of the Images**

- PneumoniaMNIST and OCTMNIST: Kermany, D., Zhang, K., and Goldbaum, M. (2018). *Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images.* Mendeley Data. https://data.mendeley.com/datasets/rscbjbr9sj/3
- BreastMNIST: Al-Dhabyani, W., Gomaa, M., Khaled, H., and Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863

## Repository Structure

```
.
├── LICENSE
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_data_exploration_and_baseline.ipynb   # initial stage: data and baseline CNN
    └── 02_full_project.ipynb                    # full project: all methods, evaluation, and demo
```

## Model

A small CNN built for this project (240,962 trainable parameters). Each of three convolutional blocks applies convolution, batch normalization, ReLU activation, max pooling, and dropout (p = 0.3), followed by a classifier with dropout. Standard architectures such as ResNet do not include dropout layers, so the model was built with dropout in place to support MC Dropout.

Training: five models (seeds 0 to 4), Adam optimizer, learning rate 0.001, 15 epochs, keeping the weights with the best validation accuracy. The first model serves as the baseline for Softmax, Temperature Scaling, and MC Dropout; all five form the Deep Ensemble. Total training time was about 4.4 minutes on a Colab GPU.

## Results

**Clean test set (624 X-rays).** Lower is better for ECE, NLL, and Brier.

| Method | Accuracy | ECE | NLL | Brier | Accuracy at 80% coverage |
|---|---|---|---|---|---|
| Softmax | 0.854 | 0.100 | 0.476 | 0.233 | 0.914 |
| Temperature Scaling | 0.854 | 0.094 | 0.450 | 0.230 | 0.914 |
| **MC Dropout** | **0.862** | **0.075** | **0.389** | **0.211** | 0.922 |
| Deep Ensemble | 0.845 | 0.092 | 0.442 | 0.232 | **0.924** |

**Out-of-distribution detection (AUROC).** 0.5 means no better than guessing; 1.0 means perfect separation.

| Method | BreastMNIST | OCTMNIST |
|---|---|---|
| Softmax | 0.826 | 0.716 |
| Temperature Scaling | 0.826 | 0.716 |
| **MC Dropout** | **0.848** | **0.807** |
| Deep Ensemble | 0.787 | 0.660 |

**Key findings**

- **MC Dropout gave the most trustworthy confidence in our run.** It was best on ECE, NLL, Brier, and OOD detection, and made the fewest mistakes while more than 90% confident (33, compared with 44 for Softmax).
- **The Deep Ensemble did not outperform the single model.** Its five members appear to share the same bias toward the majority class (pneumonia), so averaging does not cancel it.
- **Severe blur and low contrast fooled every method.** At high severity, accuracy fell to 0.625, which equals the share of pneumonia images in the test set: every method predicted pneumonia for every image while remaining almost fully confident (ECE about 0.375).
- **Referring uncertain cases raises accuracy.** Answering only the 80% most certain cases raised accuracy from about 85% to 92%, and answering the most certain 50% gave about 96%. The 50 most certain test images contained 0 errors; the 50 least certain contained 27.
- **The test set is itself slightly shifted.** Training and validation data are 74.2% pneumonia, while the test set (from separate patients) is 62.5%. This explains why validation accuracy (about 97%) is higher than test accuracy (about 85%), why recall on normal X-rays is low (about 0.62), and why Temperature Scaling, fitted on validation data, changed little (T = 1.08).

**Second run (robustness check).** We ran the full notebook a second time on a different Colab GPU and PyTorch version. The main findings held: MC Dropout again had the best clean accuracy and calibration (ECE 0.081) and the best OOD detection, the ensemble again did not beat the single model, blur and low contrast again collapsed every method, and the 50 most certain test X-rays again had 0 errors. Two things changed: OOD AUROC was lower for every method (MC Dropout 0.771 and 0.658), and under Gaussian noise the ranking flipped, with the ensemble staying best calibrated while MC Dropout's ECE rose to 0.51. GPU computation is not perfectly repeatable even with fixed seeds, so the noise result should be treated as unstable. The notebook in this repository contains the first run.

**Limitations and future work:** Softmax, Temperature Scaling, and MC Dropout come from one trained model, results under noise vary between runs, and images are 28 × 28. Natural next steps are a class-weighted loss for the minority class, averaging results over several full runs, and larger MedMNIST+ images.

## Notebooks

**01: Data Exploration and Baseline** (`notebooks/01_data_exploration_and_baseline.ipynb`)

Loads the datasets, examines class distributions, visualizes samples, defines the CNN with dropout, trains a baseline, and takes a first look at softmax confidence.

**02: Full Project** (`notebooks/02_full_project.ipynb`)

The complete project in one notebook:

1. Data loading and class distributions
2. CNN with dropout, trained with five seeds
3. The four uncertainty methods
4. Clean test results with reliability diagrams
5. Distribution shift: Gaussian noise, Gaussian blur, and low contrast at five severity levels
6. Out-of-distribution detection with uncertainty histograms and AUROC
7. Accuracy versus coverage
8. Gallery of the most and least certain test images
9. Demo: one image in; prediction, uncertainty score, and referral flag out

Running it saves all figures to `figures/` and all result tables to `results/`.

## How to Run

**Option 1: Google Colab (Recommended)**

1. Open Google Colab.
2. Navigate to File → Open notebook → GitHub and paste the repository URL.
3. Select `notebooks/02_full_project.ipynb`.
4. Select Runtime → Change runtime type and choose GPU.
5. Run all cells. The datasets download automatically, and the full notebook takes about 10 to 15 minutes on a GPU.

**Option 2: Run Locally**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/02_full_project.ipynb
```

## References

1. Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML. https://arxiv.org/abs/1506.02142
2. Lakshminarayanan, B., Pritzel, A., and Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NIPS. https://arxiv.org/abs/1612.01474
3. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML. https://arxiv.org/abs/1706.04599
4. Ovadia, Y. et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS. https://arxiv.org/abs/1906.02530
5. Hendrycks, D. and Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR. https://arxiv.org/abs/1610.02136
6. Yang, J. et al. (2023). MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification. Scientific Data, 10, 41. https://github.com/MedMNIST/MedMNIST
