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
├── Final Project Report.pdf                   # written report (APA style)
├── Final Project Presentation Slides.pptx     # presentation slides
└── notebooks/
    ├── 01_data_exploration_and_baseline.ipynb # initial stage: data and baseline CNN
    ├── 02_development_run.ipynb                  # earlier full version (development run)
    └── 03_final_full_project.ipynb            # FINAL: all experiments and results reported below
```

**The final results come from `notebooks/03_final_full_project.ipynb`.** Notebook 02 is an earlier development version; its numbers differ slightly because each run retrains the models (see Reproducibility below).

## Model

A small CNN built for this project (240,962 trainable parameters). Each of three convolutional blocks applies convolution, batch normalization, ReLU activation, max pooling, and dropout (p = 0.3), followed by a classifier with dropout. Standard architectures such as ResNet do not include dropout layers, so the model was built with dropout in place to support MC Dropout.

Training: five models (seeds 0 to 4), Adam optimizer, learning rate 0.001, batch size 128, 15 epochs, keeping the checkpoint with the best validation accuracy (validation loss breaks ties). Best validation accuracies range from 0.973 to 0.977. The first model is the baseline for Softmax, Temperature Scaling (T = 1.082), and MC Dropout (30 passes); all five form the Deep Ensemble. Training all five takes under a minute on a Colab T4 GPU.

## Results (notebook 03)

**Clean test set (624 X-rays).** Lower is better for ECE, NLL, and Brier.

| Method | Accuracy | ECE | NLL | Brier | Accuracy at 80% coverage | Wrong while >90% sure | Normal recall |
|---|---|---|---|---|---|---|---|
| Softmax | 0.830 | 0.131 | 0.690 | 0.287 | 0.892 | 67 | 0.551 |
| Temperature Scaling | 0.830 | 0.130 | 0.646 | 0.284 | 0.892 | 64 | 0.551 |
| **MC Dropout** | **0.843** | **0.100** | **0.533** | **0.258** | 0.894 | **53** | **0.585** |
| Deep Ensemble | 0.827 | 0.130 | 0.637 | 0.285 | **0.898** | 58 | 0.538 |

**Under corruption and on never-seen images.** AUROC: 0.5 means no better than guessing; 1.0 means perfect separation.

| Method | Mean ECE under corruption | OOD AUROC, BreastMNIST | OOD AUROC, OCTMNIST |
|---|---|---|---|
| Softmax | 0.233 | 0.747 | 0.664 |
| Temperature Scaling | 0.234 | 0.747 | 0.664 |
| MC Dropout | **0.231** | 0.762 | **0.723** |
| Deep Ensemble | 0.249 | **0.777** | 0.686 |

**Key findings**

- **MC Dropout gave the most trustworthy probabilities on clean data.** It had the best accuracy, ECE, NLL, and Brier score, the highest recall on normal X-rays, and the fewest mistakes made with more than 90% confidence (53, compared with 67 for Softmax).
- **No method won everywhere.** The Deep Ensemble had the best accuracy at 80% coverage and the best BreastMNIST AUROC; MC Dropout had the best OCTMNIST AUROC. OOD detection was moderate for every method (AUROC 0.66 to 0.78).
- **Severe blur and low contrast collapse every method.** At severity 5, all four methods classified all 624 test images as pneumonia (accuracy 0.625, normal recall 0). A severely blurred normal X-ray was called pneumonia with 99.89% confidence and was not referred.
- **Selective prediction can hide class failures.** Referring uncertain cases raises accuracy (Deep Ensemble: 0.827 to 0.955 at 50% coverage), but at 50% coverage every normal X-ray the ensemble keeps is misclassified: normal recall 0 and balanced accuracy 0.500. Accuracy must be read together with per-class recall.
- **Uncertainty partly tracks class, not just difficulty.** The ensemble's 50 most certain test images had 0 errors and were all pneumonia; its 50 least certain had 24 errors and were 45 normal, 5 pneumonia.
- **Temperature scaling changed little** (T = 1.082). It adjusts confidence but never changes which images are ranked most uncertain, so its AUROC and coverage results equal Softmax.

**Reproducibility.** Each run retrains all five models, and GPU computation is not perfectly repeatable across sessions, so exact numbers vary between runs. Across our development runs (notebook 02) and the final run, these findings held every time: MC Dropout had the lowest clean ECE, NLL, and Brier score; blur and low contrast collapsed every method to 0.625 accuracy; and the most certain cases contained no errors. Which method was best at OOD detection and under Gaussian noise changed between runs, so those comparisons should be treated as unstable.

**Limitations and future work.** Images are 28 × 28, one in-distribution dataset and two OOD domains are used, the validation set is reused for checkpointing, calibration, and the referral threshold, and the demo's OOD referral uses a supplied domain label rather than a learned detector. Next steps: class-weighted training, averaging over repeated runs, an independent calibration split, image-quality checks, and higher-resolution MedMNIST+ data.

## Notebooks

**01: Data Exploration and Baseline.** Loads the datasets, examines class distributions, visualizes samples, defines the CNN with dropout, and trains a baseline.

**02: Full Project (development version).** The first complete version of all experiments. Superseded by notebook 03.

**03: Final Full Project.** The final, complete project:

1. Environment setup, fixed seeds, and deterministic cuDNN settings
2. Data loading, class distributions, and sample images
3. CNN with dropout, trained with five seeds
4. The four uncertainty methods, with checks that MC Dropout and the ensemble produce varying predictions
5. Clean test results: metrics, confusion matrix, confidence analysis, and reliability diagrams
6. Distribution shift: Gaussian noise, Gaussian blur, and low contrast at five severity levels, including per-class recall
7. Out-of-distribution detection with uncertainty histograms and AUROC
8. Selective prediction: accuracy and balanced accuracy versus coverage
9. Most and least certain test images, and uncertainty by class
10. Demo: one image in; prediction, uncertainty score, and referral flag out
11. Summary table and conclusions

Running it saves all figures to `figures/` and all result tables to `results/`.

## How to Run

**Option 1: Google Colab (Recommended)**

1. Open Google Colab.
2. Navigate to File → Open notebook → GitHub and paste the repository URL.
3. Select `notebooks/03_final_full_project.ipynb`.
4. Select Runtime → Change runtime type and choose GPU.
5. Run all cells. The datasets download automatically, and the full notebook takes about 10 to 15 minutes on a GPU.

**Option 2: Run Locally**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/03_final_full_project.ipynb
```

## References

1. Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML. https://arxiv.org/abs/1506.02142
2. Lakshminarayanan, B., Pritzel, A., and Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NIPS. https://arxiv.org/abs/1612.01474
3. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML. https://arxiv.org/abs/1706.04599
4. Ovadia, Y. et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS. https://arxiv.org/abs/1906.02530
5. Hendrycks, D. and Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR. https://arxiv.org/abs/1610.02136
6. Yang, J. et al. (2023). MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification. Scientific Data, 10, 41. https://github.com/MedMNIST/MedMNIST
