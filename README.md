<div align="center">

# 🧠 EEG SIGNAL CLASSIFICATION USING MACHINE LEARNING

### A Comparative Study of Logistic Regression, Feature Engineering, Regularization & Class Imbalance Handling

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Classification-purple?style=for-the-badge" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Algorithm-Logistic%20Regression-orange?style=for-the-badge" alt="Logistic Regression">
  <img src="https://img.shields.io/badge/Domain-EEG%20Analysis-green?style=for-the-badge" alt="EEG Analysis">
</p>

<p>
  <img src="https://img.shields.io/github/stars/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression?style=social" alt="GitHub Stars">
  <img src="https://img.shields.io/github/forks/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression?style=social" alt="GitHub Forks">
  <img src="https://img.shields.io/github/last-commit/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression?style=flat-square" alt="Last Commit">
  <img src="https://img.shields.io/github/repo-size/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression?style=flat-square" alt="Repository Size">
</p>

<p>
  <a href="https://github.com/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression">
    <img src="https://img.shields.io/badge/VIEW%20REPOSITORY-GitHub-black?style=for-the-badge&logo=github" alt="View Repository">
  </a>
  <a href="https://github.com/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression/archive/refs/heads/main.zip">
    <img src="https://img.shields.io/badge/DOWNLOAD-PROJECT%20ZIP-blue?style=for-the-badge&logo=github" alt="Download Project">
  </a>
</p>

**Exploring the impact of preprocessing, feature representation, regularization, and class imbalance on EEG classification performance.**

</div>

---

## 📌 Table of Contents

- [Overview](#-project-overview)
- [Research Objectives](#-research-objectives)
- [Key Features](#-key-features)
- [Dataset Overview](#-dataset-overview)
- [Technology Stack](#-technology-stack)
- [Project Workflow](#-project-workflow)
- [Data Preprocessing](#-data-preprocessing)
- [Experimental Pipelines](#-experimental-pipelines)
- [Machine Learning Model](#-machine-learning-model)
- [Model Evaluation](#-model-evaluation)
- [Experimental Results](#-experimental-results)
- [Research Findings](#-key-research-findings)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation-and-setup)
- [Execution Guide](#-execution-guide)
- [Skills Demonstrated](#-skills-demonstrated)
- [Limitations](#-project-limitations)
- [Future Improvements](#-future-improvements)
- [About the Developer](#-about-the-developer)
- [Connect With Me](#-connect-with-me)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Project Overview

This project investigates the application of **Machine Learning techniques to EEG (Electroencephalography) signal classification**, using Logistic Regression as the primary classification algorithm.

The main objective is to investigate how different preprocessing strategies, feature engineering techniques, dimensionality reduction methods, regularization approaches, and class imbalance handling techniques influence classification performance.

The project compares alternative feature-processing pipelines and evaluates their performance using multiple machine learning metrics.

### 🔬 Research Focus

- EEG signal data exploration.
- Feature engineering and transformation.
- Data preprocessing and standardization.
- Feature selection and dimensionality reduction.
- Logistic Regression classification.
- L1, L2, and Elastic Net regularization.
- Class imbalance handling.
- Comparative experimental evaluation.

> **Research Note:** This is an educational and experimental EEG classification project. It is not a clinically validated seizure prediction, diagnosis, or treatment system.

---

## 🎯 Research Objectives

| No. | Research Objective |
|:---:|---|
| 01 | Analyze EEG datasets using Python. |
| 02 | Perform data cleaning and preprocessing. |
| 03 | Handle missing values and standardize EEG features. |
| 04 | Apply rolling-window smoothing for denoising. |
| 05 | Compare alternative feature-processing pipelines. |
| 06 | Implement Logistic Regression as the baseline classifier. |
| 07 | Investigate underfitting and overfitting. |
| 08 | Compare L1, L2, and Elastic Net regularization. |
| 09 | Evaluate class imbalance handling strategies. |
| 10 | Compare classification performance using Accuracy, F1 Score, and PR AUC. |
| 11 | Identify effective experimental configurations. |

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🧠 EEG Analysis
- EEG dataset exploration
- Multi-channel EEG measurements
- Seizure-related classification
- EEG feature analysis

</td>
<td width="50%">

### ⚙️ Data Preprocessing
- Missing value imputation
- Feature standardization
- Rolling-window smoothing
- Feature transformation

</td>
</tr>
<tr>
<td width="50%">

### 🔬 Feature Engineering
- Statistical feature extraction
- Variance threshold selection
- Principal Component Analysis
- Feature dimensionality reduction

</td>
<td width="50%">

### 🤖 Machine Learning
- Logistic Regression
- L1 regularization
- L2 regularization
- Elastic Net regularization

</td>
</tr>
<tr>
<td width="50%">

### ⚖️ Imbalance Handling
- Class weighting
- SMOTE
- Random undersampling

</td>
<td width="50%">

### 📊 Model Evaluation
- Accuracy
- F1 Score
- Precision-Recall AUC
- Experimental comparison

</td>
</tr>
</table>

---

## 📂 Dataset Overview

The project examines three EEG-related datasets for classification and experimental analysis.

| Dataset | Samples | Features | Purpose |
|---|---:|---:|---|
| EEG Dataset | 8,064 | 32 | EEG signal exploration |
| Epileptic Seizure Recognition | 11,500 | 178 | Seizure vs. non-seizure classification |
| EEG Eye State | 14,980 | 14 | Eyes-open vs. eyes-closed classification |

### 1. EEG Dataset

Contains measurements from multiple EEG electrode channels, including:

`Fp1`, `AF3`, `F3`, `F7`, `FC5`, `C3`, `T7`, `CP5`, `Cz`, `C4`, `T8`, `P4`, `P8`, and `O2`.

### 2. Epileptic Seizure Recognition Dataset

Contains 178 signal features and a target variable named `y`.

For the binary classification experiment:

- `1` — Seizure class
- `0` — Non-seizure classes

### 3. EEG Eye State Dataset

Contains measurements from 14 EEG channels.

Target variable: `eyeDetection`

- `0` — Eyes closed
- `1` — Eyes open

**Class Distribution**

| Class | Samples |
|---|---:|
| Eyes Closed (0) | 8,257 |
| Eyes Open (1) | 6,723 |
| **Total** | **14,980** |

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning and preprocessing |
| Imbalanced-learn | SMOTE and undersampling |
| Jupyter Notebook | Experimental development |
| Kaggle | Dataset and notebook environment |

### Technology Badges

<p>
<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
<img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white">
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white">
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white">
<img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white">
</p>

---

## 🔄 Project Workflow

The project follows a structured machine learning workflow.

```mermaid
flowchart TD
    A["EEG Datasets"] --> B["Data Loading"]
    B --> C["Data Exploration"]
    C --> D["Data Cleaning"]
    D --> E["Missing Value Handling"]
    E --> F["Feature Standardization"]
    F --> G{"Feature Processing"}
    G --> H["Pipeline A: Original Features"]
    G --> I["Pipeline B: Statistical Features"]
    H --> J["Variance Threshold"]
    I --> K["PCA: 95% Variance"]
    J --> L["Logistic Regression"]
    K --> L
    L --> M["Regularization Experiments"]
    M --> N["Class Imbalance Experiments"]
    N --> O["Model Evaluation"]
    O --> P["Comparative Results"]
```

---

## ⚙️ Data Preprocessing

Data preprocessing is an important stage of the experimental workflow.

### 1. Missing Value Handling

Mean imputation is used to handle missing numerical values.

```python
df = df.fillna(df.mean())
```

### 2. Feature Standardization

EEG features are standardized using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

### 3. Signal Denoising

Rolling-window smoothing is applied to reduce short-term fluctuations in EEG measurements.

### 4. Feature Processing

Alternative feature-processing approaches are investigated to evaluate their impact on classification performance.

---

## 🔬 Experimental Pipelines

The project investigates two different feature-processing pipelines.

### Pipeline A — Original EEG Feature Processing

This pipeline focuses on preserving the original EEG feature representation.

```mermaid
flowchart TD
    A["Original EEG Features"] --> B["Standardization"]
    B --> C["Rolling Window Smoothing"]
    C --> D["Variance Threshold"]
    D --> E["14 Retained Features"]
    E --> F["Logistic Regression"]
    F --> G["Classification Results"]
```

**Experimental Configuration**

| Component | Configuration |
|---|---|
| Input | Original EEG features |
| Standardization | StandardScaler |
| Smoothing | Rolling window |
| Window Size | 3 |
| Feature Selection | Variance Threshold |
| Retained Features | 14 |
| Classifier | Logistic Regression |

### Pipeline B — Statistical Feature Extraction and PCA

This pipeline extracts statistical information and applies dimensionality reduction.

```mermaid
flowchart TD
    A["Original EEG Measurements"] --> B["Statistical Feature Extraction"]
    B --> C["Mean, Standard Deviation"]
    C --> D["Maximum, Minimum, Range"]
    D --> E["Standardization"]
    E --> F["PCA: 95% Variance"]
    F --> G["2 Principal Components"]
    G --> H["Logistic Regression"]
    H --> I["Classification Results"]
```

**Extracted Statistical Features**

- Mean
- Standard Deviation
- Maximum
- Minimum
- Range

| Component | Configuration |
|---|---|
| Input | Original EEG measurements |
| Feature Extraction | Statistical features |
| Extracted Features | 5 |
| Dimensionality Reduction | PCA |
| Explained Variance Target | 95% |
| Final Representation | 2 principal components |
| Classifier | Logistic Regression |

---

## 🤖 Machine Learning Model

### Logistic Regression

Logistic Regression is used as the baseline classification algorithm.

It estimates the probability of a class using a logistic function.

**Logistic Function**

```math
P(y=1|x)=\frac{1}{1+e^{-z}}
```

Where:

- `P(y=1|x)` represents the predicted probability.
- `z` represents the linear combination of input features.
- `e` is the exponential constant.

### Model Implementation

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)
```

### Training and Testing

The dataset is divided using an 80:20 stratified train-test split.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

---

## 📊 Model Evaluation Metrics

The project uses multiple evaluation metrics to compare classification performance.

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness |
| F1 Score | Balances precision and recall |
| PR AUC | Evaluates precision-recall performance across thresholds |

### Evaluation Formulas

**Accuracy**

```math
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
```

**Precision**

```math
Precision=\frac{TP}{TP+FP}
```

**Recall**

```math
Recall=\frac{TP}{TP+FN}
```

**F1 Score**

```math
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
```

Where:

- `TP` — True Positives
- `TN` — True Negatives
- `FP` — False Positives
- `FN` — False Negatives

---

## 🧪 Experimental Results

The following results are taken from the experiments documented in the project.

### 1. Pipeline Comparison

| Pipeline | Accuracy | F1 Score | PR AUC |
|---|---:|---:|---:|
| Pipeline A | 58.01% | 0.435 | 0.572 |
| Pipeline B | 55.31% | 0.210 | 0.489 |

**Observation:** Pipeline A performed better than Pipeline B across all three reported evaluation metrics.

This suggests that aggressive feature compression may discard useful information from the original EEG measurements.

### 2. Underfitting and Overfitting Investigation

The regularization parameter `C` is investigated to understand its effect on model performance.

| Experiment | C | Accuracy | F1 Score |
|---|---:|---:|---:|
| Underfitting | 0.001 | 56.74% | 0.238 |
| Overfitting Experiment | 1000 | 64.25% | 0.554 |

**Observation:** The experiments demonstrate how changing regularization strength influences model performance.

### 3. Regularization Comparison

Three regularization approaches are evaluated.

| Regularization | Accuracy | F1 Score |
|---|---:|---:|
| L1 | 62.45% | 0.518 |
| L2 | 58.01% | 0.435 |
| Elastic Net | 57.34% | 0.426 |

**Best Reported Approach: L1 Regularization**

L1 regularization can reduce less useful model coefficients toward zero, providing a form of feature selection.

### 4. Class Imbalance Handling

The project investigates three strategies for handling class imbalance.

- Class Weighting
- SMOTE
- Random Undersampling

**Experimental Comparison**

| Method | F1 Score | PR AUC |
|---|---:|---:|
| Class Weighting | 0.533 | 0.570 |
| SMOTE | 0.532 | 0.571 |
| Random Undersampling | 0.536 | 0.568 |

**Observations**

- Random Undersampling achieved the highest F1 Score.
- SMOTE achieved the highest PR AUC.
- All three approaches produced relatively similar results.

---

## 🏆 Key Research Findings

| Research Area | Main Finding |
|---|---|
| Feature Representation | Pipeline A outperformed Pipeline B |
| Feature Compression | Aggressive compression reduced performance |
| Regularization | L1 achieved the best reported regularization results |
| Class Imbalance | The three tested strategies produced similar results |
| Preprocessing | Feature-processing decisions influenced classification performance |

### Overall Conclusion

The experiments demonstrate that preprocessing and feature representation are important factors in EEG classification.

Preserving the original EEG feature structure produced better results than the statistical feature extraction and PCA pipeline tested in this study.

The results also highlight the importance of regularization and class imbalance handling when developing machine learning classification models.

> **Important:** These experimental results should not be interpreted as evidence of clinical seizure prediction accuracy or medical diagnostic performance.

---

## 📁 Repository Structure

The currently visible repository contains the following files:

```text
EEG-Seizure-Prediction-Using-Logistic-Regression/
│
├── 📦 Major Assignment.rar
│
└── 📄 README.md
```

The compressed archive contains the project materials.

**Main Implementation Notebook**

```text
shahid-assignment(1).ipynb
```

The notebook contains the experimental implementation and analysis described in this README.

---

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/shahidazam2020-oss/EEG-Seizure-Prediction-Using-Logistic-Regression.git
```

### 2. Navigate to the Project Directory

```bash
cd EEG-Seizure-Prediction-Using-Logistic-Regression
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn jupyter
```

### 5. Extract the Project Archive

Extract:

```text
Major Assignment.rar
```

Use an archive extraction utility to access the project materials.

### 6. Open the Notebook

Open the main notebook using:

- Jupyter Notebook
- JupyterLab
- Visual Studio Code
- Kaggle Notebook

### 7. Configure Dataset Paths

If running locally, update the original Kaggle dataset paths to match your local dataset locations.

### 8. Execute the Notebook

Run the notebook cells sequentially to reproduce the preprocessing, experiments, evaluation, and analysis.

---

## 📚 Skills Demonstrated

### Technical Skills

- Python Programming
- Machine Learning
- EEG Signal Analysis
- Binary Classification
- Data Cleaning and Preprocessing
- Feature Engineering
- Feature Selection
- Principal Component Analysis
- Logistic Regression
- Model Regularization
- Class Imbalance Handling
- Model Evaluation
- Experimental Comparison
- Data Visualization

### Research Skills

- Experimental Design
- Comparative Analysis
- Performance Evaluation
- Research Documentation
- Model Optimization
- Analytical Problem Solving

---

## ⚠️ Project Limitations

The project has several limitations that should be considered when interpreting the results.

1. Logistic Regression is the primary classifier evaluated in the documented experiments.
2. The experiments use an 80:20 stratified train-test split.
3. Additional cross-validation experiments are not documented in the current README.
4. Independent clinical validation is not established.
5. The reported metrics represent experimental classification results, not clinical performance.
6. The project should not be used for medical diagnosis, treatment, or clinical decision-making.

---

## 🔭 Future Improvements

Potential directions for extending this project include:

- Compare Logistic Regression with Random Forest, SVM, and Gradient Boosting.
- Explore advanced EEG signal-processing techniques.
- Investigate frequency-domain feature extraction.
- Evaluate additional feature-selection methods.
- Apply cross-validation for more robust performance estimation.
- Explore deep learning architectures for EEG classification.
- Include confusion matrices, ROC curves, and precision-recall curves.
- Evaluate performance on independent datasets.
- Investigate explainable AI techniques for EEG classification.
- Explore more robust patient-independent evaluation strategies.

---

## 👨‍💻 About the Developer

<div align="center">

# Shahid Azam

### MS Computer Science | Artificial Intelligence

**Institute of Management Sciences, Peshawar, Pakistan**

</div>

I am interested in Artificial Intelligence, Machine Learning, Deep Learning, Natural Language Processing, and research-oriented software development.

My work focuses on developing practical machine learning solutions, exploring research problems, and building projects that demonstrate the application of AI and computational techniques to real-world challenges.

### Areas of Interest

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Healthcare AI
- Natural Language Processing
- Large Language Models
- Explainable AI
- Predictive Modeling
- Cybersecurity
- Internet of Things

---

## 🌐 Connect With Me

<div align="center">

<a href="https://www.linkedin.com/in/shahid-azam-mughal-787b58235">
<img src="https://img.shields.io/badge/LinkedIn-Connect-blue?style=for-the-badge&logo=linkedin" alt="LinkedIn">
</a>

<a href="https://github.com/shahidazam2020-oss">
<img src="https://img.shields.io/badge/GitHub-Follow-black?style=for-the-badge&logo=github" alt="GitHub">
</a>

<a href="https://www.researchgate.net/profile/Shahid-Azam-5">
<img src="https://img.shields.io/badge/ResearchGate-Profile-00CCBB?style=for-the-badge&logo=researchgate&logoColor=white" alt="ResearchGate">
</a>

<a href="https://orcid.org/0009-0001-6825-8863">
<img src="https://img.shields.io/badge/ORCID-Profile-A6CE39?style=for-the-badge&logo=orcid&logoColor=white" alt="ORCID">
</a>

<a href="https://t.me/shahiduoch">
<img src="https://img.shields.io/badge/Telegram-Contact-26A5E4?style=for-the-badge&logo=telegram" alt="Telegram">
</a>

<a href="mailto:shahidazam2020@gmail.com">
<img src="https://img.shields.io/badge/Gmail-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Gmail">
</a>

</div>

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

To contribute:

1. Fork this repository.
2. Create a new feature branch.
3. Make your improvements.
4. Commit your changes.
5. Submit a pull request.

You can also open an issue to report bugs or suggest improvements.

---

## 📜 License

This repository is intended for educational, academic, and experimental research purposes.

Please provide appropriate attribution when reusing project materials. Check the repository and the original dataset sources for applicable licensing and citation requirements.

---

## ⭐ Support This Project

If you find this project useful, consider supporting it:

- ⭐ Star this repository.
- 🍴 Fork the project.
- 🐛 Report issues.
- 💡 Share suggestions.
- 🤝 Contribute improvements.

<div align="center">

### 🧠 Explore EEG Signals
### 🤖 Build Machine Learning Models
### 📊 Evaluate Experimental Results
### 🚀 Advance AI Research

**Made with ❤️ by Shahid Azam**

[⬆ Back to Top](#-eeg-signal-classification-using-machine-learning)

</div>
