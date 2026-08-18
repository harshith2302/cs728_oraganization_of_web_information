import numpy as np
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity




#load token-Document-count-matrix from Task-2
X_counts =load_npz("token_document_count_csr.npz")

#TF-IDF transformer
tfidf =TfidfTransformer(
    norm=None,# no normalization
    use_idf=True,# inverse document frequency
    smooth_idf=True,# numerical stability
    sublinear_tf=False# raw term frequency
)
X_tf_idf=tfidf.fit_transform(X_counts)

#truncated SVD with dimensionalty 300
svd=TruncatedSVD(
    n_components=300,
    random_state=0
)

# Left singular vectors
U =svd.fit_transform(X_tf_idf)
# Singular values
Sigma=svd.singular_values_
# Final embedding matrix: U * Sigma
W_tf_idf=U*Sigma

# Save embeddings
np.save("svd_tfidf_embeddings_d300.npy", W_tf_idf)
print("TF-IDF SVD embeddings saved.")

#load vocabulary
with open("tokens.txt", encoding="utf-8") as f:
    vocabulary=[line.strip() for line in f]
tokentoid={tok: i for i, tok in enumerate(vocabulary)}
embedding_dimension=W_tf_idf.shape[1]
UNK_EMB=np.zeros(embedding_dimension)  # OOV embedding


#load CoNLL-2003 Dataset
dataset =load_dataset("tner/CoNLL2003")
tag_names =["O","B-PER","I-PER","B-ORG","I-ORG","B-LOC","I-LOC","B-MISC","I-MISC"]

#building tokenlevel features
def build_xy(split):
    X,y =[],[]
    for sent in split:
        tokens=sent["tokens"]
        tags= sent["tags"]
        for tok,tag in zip(tokens,tags):
            if tok in tokentoid:
                emb=W_tf_idf[tokentoid[tok]]
            else:
                emb=UNK_EMB
            X.append(emb)
            y.append(tag)
    return np.array(X),np.array(y)

# Build datasets
X_train,y_train=build_xy(dataset["train"])
X_val,y_val=build_xy(dataset["validation"])
X_test,y_test=build_xy(dataset["test"])

print("Train:",X_train.shape,y_train.shape)
print("Val:",X_val.shape,y_val.shape)
print("Test:",X_test.shape,y_test.shape)


#same MLP Classifier for NER in task-4
clf = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    batch_size=128,
    learning_rate_init=1e-3,
    max_iter=50,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=0,
    verbose=True
)

# Train model
clf.fit(X_train,y_train)

#evaluation
y_pred=clf.predict(X_test)
accuracy=accuracy_score(y_test, y_pred)
macro_f1= f1_score(y_test, y_pred, average="macro")

print("Token-level Accuracy:\n",accuracy)
print("Macro-F1:",macro_f1)

print("Classification Report:\n")
print(classification_report(
    y_test,
    y_pred,
    target_names=tag_names
))

#Quality Check-1(Nearest Neighbors)
with open("tokens.txt", encoding="utf-8") as f:
    tokens=[line.strip() for line in f]
tokentoid__nn={t: i for i, t in enumerate(tokens)}

# Load embeddings
W_raw=np.load("svd_embeddings_d300.npy")
W_tf_idf=np.load("svd_tfidf_embeddings_d300.npy")

WORDS=["Actor", "India", "government", "run", "London"]
top_k=5
def neighbors(word,W):
    if word not in tokentoid__nn:
        return []
    idx=tokentoid__nn[word]
    sims=cosine_similarity(W[idx:idx+1],W)[0]
    sims[idx]=-1 #ignoring self similarity
    top_Indices=np.argsort(sims)[-top_k:][::-1]
    return [(tokens[i],sims[i]) for i in top_Indices]

# Print nearest neighbours
for w in WORDS:
    print(f"WORD: {w}\n")
    print("Raw SVD:")
    for tok,score in neighbors(w,W_raw):
        print(f" {tok} {score:.3f}")
    print("TF-IDF SVD:")
    for tok,score in neighbors(w,W_tf_idf):
        print(f" {tok} {score:.3f}")
