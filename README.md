# Recommending Text based on First Two Words
Cheng Guo's CSDS 435 Final Project Codebase

## Install Dependencies
- I used **numpy**, **pandas**, and **sentence_transformers** for data pre-processing, **scikit-learn** for training the clustering algorithms and compare results, **tqdm** for tracking progress, as well as **matplotlib** for visualizing results, where **numpy** requires version 1.26.4. 
- I listed those six packages in the file **requirements.txt**.
- To install those packages, you can run `pip3 install -r requirements.txt`.

## Dataset References
- [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- [Amazon Data Science Book Review](https://www.kaggle.com/datasets/vvorotnikov/amazon-data-science-book-reviews)

## Run the code for each dataset
- I used a separate file for each of the two datasets, and you can find the commands for running them below.

| Dataset | Command |
| --------- | ------- |
| UCI Sentiment Labelled Sentences | `python3 code/uci.py` |
| Amazon Data Science Book Review | `python3 code/book.py` |

## Outputs 
- When running the code for each dataset, the printed output contains the following parts:
    - TF-IDF results
        - Accuracy, Precision, Recall, F1 score, average recommended sentence similarity for the UCI dataset.
        - MSE of recommended sentences and average recommended sentence similarity for the Book dataset.
    - K-Means Clustering results
        - When K = 10
            - Accuracy, Precision, Recall, F1 score, average recommended sentence similarity for the UCI dataset.
            - MSE of recommended sentences and average recommended sentence similarity for the Book dataset.
        - When K = 100
            - Accuracy, Precision, Recall, F1 score, average recommended sentence similarity for the UCI dataset.
            - MSE of recommended sentences and average recommended sentence similarity for the Book dataset.
    - Gaussian Mixture Model Clustering results
        - When n = 10
            - Accuracy, Precision, Recall, F1 score, average recommended sentence similarity for the UCI dataset.
            - MSE of recommended sentences and average recommended sentence similarity for the Book dataset.
        - When n = 100
            - Accuracy, Precision, Recall, F1 score, average recommended sentence similarity for the UCI dataset.
            - MSE of recommended sentences and average recommended sentence similarity for the Book dataset.

- The `plots` folder contains all the plots produced from my code. For the UCI Sentiment Labelled Sentences dataset, there are 5 confusion matrices. For the Amazon Data Science Book Review dataset, there are 5 residual plots. All of these 5 plots contain one for TF-IDF, two for K-means clustering, and two for Gaussian Mixture Model clustering. Additionally, there are 4 scatter plots for each dataset on the clustering results. 
