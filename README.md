# Product Demand Forecasting for the Semiconductor Industry Using an Ensemble
---
DISCLAIMER: This repository has been sanitized to be showcased in this public repository, sensitive data has been removed, the script will not run. Through this process, individual contributions of team members are not visible anymore.

MY CONTRIBUTIONS: 
- Set up preprocessing, feature engineering, and training pipeline for all base learners and the ensembles (except LSTM)
- Feature selection through feature importance scores
- Helped: feature extraction, evaluation
- Not invovled: LSTM, external feature analysis

---
This repository contains the implementation and related materials for the demand forecasting model developed for Infineon Technologies AG. The model leverages
an ensemble comprised of various machine learning base learners to predict the demand for Infineon’s extensive product portfolio.

## Project Overview

<details open>
Our solution employs an ensemble approach combining various machine learning and deep learning models to enhance predictive accuracy and robustness. The models used include:

- Tree-based models (Random Forest, XGBoost, LGBM)
- Regularized regression models (ElasticNet, Lasso, Bayesian Ridge, RANSAC)
- Seasonal ARIMA (SARIMA)
- Support Vector Machine (SVM)
- Deep learning models (MLP, LSTM)

The final ensemble model uses a Random Forest meta-learner to combine the predictions of the base learners (due to multiple testing and overfitting, the LSTM was excluded).

Further details are provided in the report.
</details>

---

## Project Structure
More detailed information on each file and its structure is provided in the resepective script through comments.

<details open>
<summary><b>Folder Structure</b></summary>

```
.
├── data                                                -> Contains raw and processed data
├── external_data                                       -> Contains additional raw external indicators (downloaded as CSV files from the respective websites)
├── feature_selection                                   -> Resulting files of feature selection process as well as script to create visualizations and import csv files                      
│
├── models                                              -> Includes different model implementations. The individual model folders include the model files for both the first training iteration, the refitted model, predictions, and graphs
│   ├── elasticnet                 
│   ├── ensemble                   
│   ├── individual_sarima          
│   ├── lasso                      
│   ├── lgbm                       
│   ├── lstm                      
│   ├── mlp                        
│   ├── ransac                     
│   ├── rf                         
│   ├── ridge                      
│   ├── svm                        
│   └── xgboost                    
│
├── training                                            -> All Scripts relevant for training the different base learners and ensembles
│   ├── ensemble_helper_functions.py                    -> Helper functions for the ensemble training scripts       
│   ├── ensemble_robustness_check.py
│   ├── ensemble_selection.py
│   ├── helper_functions.py                             -> Helper functions for the base learner training scripts
│   ├── lstm_helper_functions.py
│   ├── training_elasticnet.py
│   ├── training_ensemble_rf.py
│   ├── training_ensemble_weighted_unweighted.py
│   ├── training_individual_sarima.py
│   ├── training_lasso.py
│   ├── training_lgbm.py
│   ├── training_lstm.py                              
│   ├── training_mlp.py
│   ├── training_ransac.py
│   ├── training_rf.py
│   ├── training_ridge.py
│   ├── training_svm.py
│   └── training_xgboost.py
│
├── demo.ipynb                                      -> Demonstration of the model replication
├── coldstart_exploration.ipynb                     -> Exploratory data analysis for the cold start problem on tsfresh data
├── data_understanding.ipynb                        -> Data understanding and visualization used for the report
├── demand_extending.py                             -> Extending the internal demand data
├── demand_cluster_analysis.ipynb                   -> Cluster analysis of demand data using TS-FRESH features and k-means
├── demand_shifting.py                              -> Shifting the demand & tsfresh data
├── tsfresh_feature_extraction.py                   -> Feature extraction using tsfresh
├── descriptive_statistics.ipynb                    -> Descriptive statistics of the datasets 
├── evaluation.ipynb                                -> Evaluation of the individual models (insert model test predictions that is to be evaluated)
├── external_feature_analysis.ipynb                 -> Analysis of the predictive power of external features on demand
├── preprocessing.py                                -> Preprocessing of the data
├── requirements.txt                                -> Required packages for the project                                    
└── README.md 
```

</details>

---

## Setup and Installation

<details open>
<summary><b>1. Unzip the folder & extract content:</b></summary>

Windows:

```bash
tar -xf DAIA-INFINEON-GROUP5.zip
```

Mac & Linux:

```bash
unzip DAIA-INFINEON-GROUP5.zip
```

</details>


<details open>
<summary><b>2. (Optional) Create a virtual environment and activate it:</b></summary>

 ```bash
conda create -n DAIA-Infineon-Group5 python=3.10
conda activate DAIA-Infineon-Group5
```

</details>


<details open>
<summary><b>3. Install the required packages:</b></summary>

```bash
pip install -r requirements.txt
```

</details>

---

## Usage

<details open>
<summary><b>Evaluate the results</b></summary>
To reconstruct the different models and forecasts, we set up the <b>demo.ipynb</b>. More details are included in the file itself.

Go to demo.ipynb and execute it through your IDE or the Jupyter Notebook interface.

</details>
<br>


<details open>
<summary><b>Retraining of Models</b></summary>
The final ensemble model can be loaded by using the pickle file <b>rf_model_refit.pkl</b> and imputing the data formatted in the right way (please see <b>preprocessing.py</b> for further insights). If one wants to retrain the models, one can execute the individual training files in the training folder.
One limitation of our implementation is that due to extreme demands of computing power, no coherent pipeline could be established. In case of retraining with the presence of more computational resources, one can establish such a pipeline. 

Alternatively, the scripts/actions need to be executed in the following order:
- download of additional external data from the websites (more infos/links in <b>preprocessing.py</b>)
- <b>tsfresh_feature_extraction.py</b>
- <b>demand_cluster_analysis.ipynb</b>
- <b>coldstart_exploration.ipynb</b>
- <b>demand_extending.py</b>
- <b>demand_shifting.py</b>
- iterative training of Random Forst and XGBoost for feature selection with adapted settings (3 rounds of recursive feature elimination) and <b>feature_selection.py</b>
- training of all base learners with reduced feature set (parallelizable)
- training of ensemble models

The other scripts, specifically the jupyter notebooks, are used for exploratory analyses and not further used in the quasi-pipeline.

</details>
<br>

<details open>
<summary><b>Results</b></summary>
The final ensemble model, using Random Forest as the meta learner, achieves an overall accuracy of <b>75.27%</b> on the test set using the provided accuracy formula by Infineon and showed robustness across different product categories​ and time horizons.

</details>
<br>
<details open>
  <summary><b>Instructions for the Final Infineon Test</b></summary>

  1. Navigate to the Folder:
     ```
     models/ensemble/ensemble_rf/
     ```

  2. Retrieve the CSV File:
     ```
     rf_predictions.csv
     ```

  3. To comply with the evaluation setup, eventually rename the columns as follows:
     - Change the column name `datetime` to `reporting_month_start`.
     - Change the column name `demand` to `forecast`.

</details>

<br>
<details open>
  <summary><b>Contact</b></summary>

- **Tan-Colin Wei:** [tan-colin.wei@tum.de](mailto:tan-colin.wei@tum.de)
- **Lucas Lange:** [lucas.lange@tum.de](mailto:lucas.lange@tum.de)
- **Johannes Laurin Vorbach:** [Johannes.Vorbach@tum.de](mailto:Johannes.Vorbach@tum.de)
- **Niklas Kothe:** [n.kothe@tum.de](mailto:n.kothe@tum.de)
</details>

---