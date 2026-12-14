# Import Necessary Libraries
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

####################################
##### Import and Preprocessing #####
####################################

# Import and check shape
dataset_book_full = pd.read_csv("amazon_book_reviews.csv")
dataset_book_full = dataset_book_full.drop('book_url', axis=1)

# Remove NA and convert stars to int
dataset_book_full = dataset_book_full.dropna()
dataset_book_full['stars'] = dataset_book_full['stars'].astype(int)

# Sample from each ratings
dataset_book = dataset_book_full.groupby("stars").sample(n=600, random_state=1).reset_index(drop=True)

# Extract the first two words
def extract_two(text):
  if not text.strip():
    return ""
  words = text.strip().split()
  if len(words) < 2:
    prefix = " ".join(words)
  else:
    prefix = " ".join(words[:2])
  return prefix
dataset_book['first_two'] = dataset_book['comment'].apply(extract_two)

print("\n Import and Preprocessing Finished \n")

######################################
##### Create Sentence Embeddings #####
######################################

# Create sentence embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
tqdm.pandas()
dataset_book["embedding_whole"] = dataset_book["comment"].progress_apply(lambda x: model.encode(x))
dataset_book["embedding_first_two"] = dataset_book["first_two"].progress_apply(lambda x: model.encode(x))

# Split into train and test set
train_df, test_df = train_test_split(dataset_book, test_size=0.2, random_state=1)
X_train = np.vstack(train_df["embedding_first_two"].values)
X_test = np.vstack(test_df["embedding_first_two"].values)

print("\n Create Sentence Embeddings Finished \n")

##################
##### TF-IDF #####
##################

# Initialize the TF-IDF vectorizer and compute cosine similarity
vectorizer = TfidfVectorizer()
tfidf_train = vectorizer.fit_transform(train_df['first_two'])
tfidf_test = vectorizer.transform(test_df['first_two'])
cos_sim_test_to_train = cosine_similarity(tfidf_test, tfidf_train)

# Prepare to calculate cosine similarity
full_vectorizer = TfidfVectorizer()
full_tfidf_train = full_vectorizer.fit_transform(train_df['comment'])
full_tfidf_test = full_vectorizer.transform(test_df['comment'])
cos_sim_full = cosine_similarity(full_tfidf_test, full_tfidf_train)

# Recommend the top 3 similar reviews
def recommend_from_train(test_index):
    sim_scores = list(enumerate(cos_sim_test_to_train[test_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    recommended_indices = [i[0] for i in sim_scores[:3]]
    return recommended_indices, train_df.iloc[recommended_indices]['stars'].tolist()

# Collect result for all test set
average_similarlty = []
ratings = []
for i in range(len(test_df)):
  indices, labels = recommend_from_train(i)
  score_average = 0
  for index in indices:
    score_average += cos_sim_full[i][index]
  score_average /= 3
  average_similarlty.append(score_average)
  label_average = 0
  for label in labels:
    label_average += int(label)
  label_average /= 3
  ratings.append(label_average)
test_df['TF-IDF_Similarity'] = average_similarlty
test_df['TF-IDF_Predict'] = ratings

# Calculate performance metrics
mse = mean_squared_error(test_df["stars"], test_df["TF-IDF_Predict"])
print(f"The TF-IDF mean squared error is {mse}")
print(f"The TF-IDF average similarity is {test_df['TF-IDF_Similarity'].mean()}")

# Create Residual Plot
plt.clf()
residuals = test_df["TF-IDF_Predict"] - test_df["stars"]
plt.scatter(test_df["stars"], residuals, alpha=0.1)
plt.hlines(0, test_df["stars"].min(), test_df["stars"].max())
plt.title('Residual Plot - TF-IDF')
plt.savefig('plots/book_TF-IDF_residual.png')

print("\n TF-IDF Finished \n")

############################
##### K-Means (K = 10) #####
############################

# Start K-means
kmeans = KMeans(n_clusters=10, random_state=1)
kmeans.fit(X_train)
train_df["cluster_k10"] = kmeans.labels_
test_df["cluster_k10"] = kmeans.predict(X_test)

# Group the clusters in training
grouped_dict = {}
for i in range(10):
  filter_df = train_df[train_df['cluster_k10'] == i]
  grouped_dict[i] = filter_df

# Visualize the clustering results
plt.clf()
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_test)
plt.scatter(pca_components[:, 0], pca_components[:, 1], c=test_df['cluster_k10'], s = 10)
plt.title("Book Dataset - K-Means - K = 10")
plt.savefig('plots/book_kmeans_10_clustering.png')

# Function for calculating cosine similarity
def calculate_cosine_similarity(text1, text2):
    corpus = [text1, text2]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return similarity_score

# Test set items recommendation
all_similarity = []
all_labels = []
for index, row in test_df.iterrows():
  cluster = row['cluster_k10']
  all_candidate = grouped_dict[cluster]
  pick_3 = all_candidate.sample(n=3)
  score_average = 0
  predicted_labels = 0
  for current_index, current_row in pick_3.iterrows():
    current_row['stars'] = int(current_row['stars'])
    predicted_labels += current_row['stars']
    current_score = calculate_cosine_similarity(current_row['comment'], row['comment'])
    score_average += current_score
  score_average /= 3
  all_similarity.append(score_average)
  predicted_labels /= 3
  all_labels.append(predicted_labels)
test_df['kmeans_10_Similarity'] = all_similarity
test_df['kmeans_10_stars'] = all_labels

# Calculate performance metrics
mse = mean_squared_error(test_df["stars"], test_df["kmeans_10_stars"])
print(f"The K-Means when K = 10 mean squared error is {mse}")
print(f"The K-Means when K = 10 average similarity is {test_df['kmeans_10_Similarity'].mean()}")

# Create Residual Plot
plt.clf()
residuals = test_df["kmeans_10_stars"] - test_df["stars"]
plt.scatter(test_df["stars"], residuals, alpha=0.1)
plt.hlines(0, test_df["stars"].min(), test_df["stars"].max())
plt.title('Residual Plot - K-Means - K = 10')
plt.savefig('plots/book_kmeans_10_residual.png')

print("\n K-Means (K = 10) Finished \n")

#############################
##### K-Means (K = 100) #####
#############################

# Start K-means
kmeans = KMeans(n_clusters=100, random_state=1)
kmeans.fit(X_train)
train_df["cluster_k100"] = kmeans.labels_
test_df["cluster_k100"] = kmeans.predict(X_test)

# Group the clusters in training
grouped_dict = {}
for i in range(100):
  filter_df = train_df[train_df['cluster_k100'] == i]
  grouped_dict[i] = filter_df

# Visualize the clustering results
plt.clf()
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_test)
plt.scatter(pca_components[:, 0], pca_components[:, 1], c=test_df['cluster_k100'], s = 10)
plt.title("Book Dataset - K-Means - K = 100")
plt.savefig('plots/book_kmeans_100_clustering.png')

# Test set items recommendation
all_similarity = []
all_labels = []
for index, row in test_df.iterrows():
  cluster = row['cluster_k100']
  all_candidate = grouped_dict[cluster]
  pick_3 = all_candidate.sample(n=3)
  score_average = 0
  predicted_labels = 0
  for current_index, current_row in pick_3.iterrows():
    current_row['stars'] = int(current_row['stars'])
    predicted_labels += current_row['stars']
    current_score = calculate_cosine_similarity(current_row['comment'], row['comment'])
    score_average += current_score
  score_average /= 3
  all_similarity.append(score_average)
  predicted_labels /= 3
  all_labels.append(predicted_labels)
test_df['kmeans_100_Similarity'] = all_similarity
test_df['kmeans_100_stars'] = all_labels

# Calculate performance metrics
mse = mean_squared_error(test_df["stars"], test_df["kmeans_100_stars"])
print(f"The K-Means when K = 100 mean squared error is {mse}")
print(f"The K-Means when K = 100 average similarity is {test_df['kmeans_100_Similarity'].mean()}")

# Create Residual Plot
plt.clf()
residuals = test_df["kmeans_100_stars"] - test_df["stars"]
plt.scatter(test_df["stars"], residuals, alpha=0.1)
plt.hlines(0, test_df["stars"].min(), test_df["stars"].max())
plt.title('Residual Plot - K-Means - K = 100')
plt.savefig('plots/book_kmeans_100_residual.png')

print("\n K-Means (K = 100) Finished \n")

###########################################
##### Gaussian Mixture Model (n = 10) #####
###########################################

# Start Gaussian Mixture Model
gmm = GaussianMixture(n_components=10, random_state=1)
gmm.fit(X_train)
train_df["cluster_g10"] = gmm.predict(X_train)
test_df["cluster_g10"] = gmm.predict(X_test)

# Group the clusters in training
grouped_dict = {}
for i in range(10):
  filter_df = train_df[train_df['cluster_g10'] == i]
  grouped_dict[i] = filter_df

# Visualize the clustering results
plt.clf()
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_test)
plt.scatter(pca_components[:, 0], pca_components[:, 1], c=test_df['cluster_g10'], s = 10)
plt.title("Book Dataset - GMM - n = 10")
plt.savefig('plots/book_gmm_10_clustering.png')

# Test set items recommendation
all_similarity = []
all_labels = []
for index, row in test_df.iterrows():
  cluster = row['cluster_g10']
  all_candidate = grouped_dict[cluster]
  pick_3 = all_candidate.sample(n=3)
  score_average = 0
  predicted_labels = 0
  for current_index, current_row in pick_3.iterrows():
    current_row['stars'] = int(current_row['stars'])
    predicted_labels += current_row['stars']
    current_score = calculate_cosine_similarity(current_row['comment'], row['comment'])
    score_average += current_score
  score_average /= 3
  all_similarity.append(score_average)
  predicted_labels /= 3
  all_labels.append(predicted_labels)
test_df['gmm_10_Similarity'] = all_similarity
test_df['gmm_10_stars'] = all_labels

# Calculate performance metrics
mse = mean_squared_error(test_df["stars"], test_df["gmm_10_stars"])
print(f"The GMM when n = 10 mean squared error is {mse}")
print(f"The GMM when n = 10 average similarity is {test_df['gmm_10_Similarity'].mean()}")

# Create Residual Plot
plt.clf()
residuals = test_df["gmm_10_stars"] - test_df["stars"]
plt.scatter(test_df["stars"], residuals, alpha=0.1)
plt.hlines(0, test_df["stars"].min(), test_df["stars"].max())
plt.title('Residual Plot - GMM - n = 10')
plt.savefig('plots/book_gmm_10_residual.png')

print("\n Gaussian Mixture Model (n = 10) Finished \n")

############################################
##### Gaussian Mixture Model (n = 100) #####
############################################

# Start Gaussian Mixture Model
gmm = GaussianMixture(n_components=100, random_state=1)
gmm.fit(X_train)
train_df["cluster_g100"] = gmm.predict(X_train)
test_df["cluster_g100"] = gmm.predict(X_test)

# Group the clusters in training
grouped_dict = {}
for i in range(100):
  filter_df = train_df[train_df['cluster_g100'] == i]
  grouped_dict[i] = filter_df

# Visualize the clustering results
plt.clf()
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_test)
plt.scatter(pca_components[:, 0], pca_components[:, 1], c=test_df['cluster_g100'], s = 10)
plt.title("Book Dataset - GMM - n = 100")
plt.savefig('plots/book_gmm_100_clustering.png')

# Test set items recommendation
all_similarity = []
all_labels = []
for index, row in test_df.iterrows():
  cluster = row['cluster_g100']
  all_candidate = grouped_dict[cluster]
  pick_3 = all_candidate.sample(n=3)
  score_average = 0
  predicted_labels = 0
  for current_index, current_row in pick_3.iterrows():
    current_row['stars'] = int(current_row['stars'])
    predicted_labels += current_row['stars']
    current_score = calculate_cosine_similarity(current_row['comment'], row['comment'])
    score_average += current_score
  score_average /= 3
  all_similarity.append(score_average)
  predicted_labels /= 3
  all_labels.append(predicted_labels)
test_df['gmm_100_Similarity'] = all_similarity
test_df['gmm_100_stars'] = all_labels

# Calculate performance metrics
mse = mean_squared_error(test_df["stars"], test_df["gmm_100_stars"])
print(f"The GMM when n = 100 mean squared error is {mse}")
print(f"The GMM when n = 100 average similarity is {test_df['gmm_100_Similarity'].mean()}")

# Create Residual Plot
plt.clf()
residuals = test_df["gmm_100_stars"] - test_df["stars"]
plt.scatter(test_df["stars"], residuals, alpha=0.1)
plt.hlines(0, test_df["stars"].min(), test_df["stars"].max())
plt.title('Residual Plot - GMM - n = 100')
plt.savefig('plots/book_gmm_100_residual.png')

print("\n Gaussian Mixture Model (n = 100) Finished \n")

print("\n All Finished \n")