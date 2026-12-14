# Recommending Text based on First Two Words
Cheng Guo's CSDS 435 Final Project Codebase

## Install Dependencies
- I used **numpy**, **pandas**, and **sentence_transformers** for data pre-processing, **scikit-learn** for training the clustering algorithms and compare results, **tqdm** for tracking progress, as well as **matplotlib** for visualizing results, where **numpy** requires version 1.26.4. 
- I listed those six packages in the file **requirements.txt**.
- To install those packages, you can run `pip3 install -r requirements.txt`.

## Run the code for each dataset
- I used a separate file for each of the two datasets, and you can find the commands for running them here.

| Dataset | Command |
| --------- | ------- |
| UCI Sentiment Labelled Sentences | `python3 code/uci.py` |
| Amazon Data Science Book Review | `python3 code/book.py` |

## Outputs 
- When running the code for each dataset, the printed output contains the following parts:
    - TF-IDF results
        - Accuracy, Precision, Recall, F1 score, average recommmended sentence similarity for UCI dataset.
        - MSE of recommended sentences and average recommmended sentence similarity for Book dataset.

    - K-Means Clustering results
        - When K = 10
            - Accuracy, Precision, Recall, F1 score, average recommmended sentence similarity for UCI dataset.
            - MSE of recommended sentences and average recommmended sentence similarity for Book dataset.
        - When K = 100
            - Accuracy, Precision, Recall, F1 score, average recommmended sentence similarity for UCI dataset.
            - MSE of recommended sentences and average recommmended sentence similarity for Book dataset.
    
    - Gaussian Mixture Model Clustering results
        - When n = 10
            - Accuracy, Precision, Recall, F1 score, average recommmended sentence similarity for UCI dataset.
            - MSE of recommended sentences and average recommmended sentence similarity for Book dataset.
        - When n = 100
            - Accuracy, Precision, Recall, F1 score, average recommmended sentence similarity for UCI dataset.
            - MSE of recommended sentences and average recommmended sentence similarity for Book dataset.

- The `plots` folder contains all the plots produced from my code. For the UCI Sentiment Labelled Sentences dataset, there are 5 confusion matrix. For the Amazon Data Science Book Review dataset, there are 5 residual plot. Both of these 5 plots contains one for TF-IDF, two for K-means clustering, and two for Gaussian Mixture Model clustering. Additionaly, there are 4 scatter plot for each datasets on the clustering results. 
