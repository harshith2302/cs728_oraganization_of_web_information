import numpy as np
from datasets import load_dataset
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


# loading pretraind SVD embeddings from task-2
W = np.load("svd_embeddings_d300.npy")
embedding_dim = W.shape[1]

with open("tokens.txt", encoding="utf-8") as f:
    vocab = [line.strip() for line in f]

tokentoid = {tok: i for i, tok in enumerate(vocab)}

#setting <UNK> tokens to zero vector(OOV handling stratergy)
UNK_EMB = np.zeros(embedding_dim)

# load CoNLL-2003 dataset
dataset = load_dataset("tner/CoNLL2003")
tag_names =["O","B-PER", "I-PER","B-ORG","I-ORG","B-LOC","I-LOC","B-MISC","I-MISC"]


#token level features
def build_xy(split):
    X,y =[],[]
    for sentence in split:
        tokens=sentence["tokens"]
        tags=sentence["tags"]
        for tok,tag in zip(tokens,tags):
            if tok in tokentoid:
                emb=W[tokentoid[tok]]
            else:
                # OOV handling
                emb=UNK_EMB
            X.append(emb)
            y.append(tag)
    return np.array(X),np.array(y)


#data split
X_train,y_train=build_xy(dataset["train"])
X_val,y_val=build_xy(dataset["validation"])
X_test,y_test=build_xy(dataset["test"])

print("Train:",X_train.shape,y_train.shape)
print("Val:",X_val.shape,y_val.shape)
print("Test:",X_test.shape,y_test.shape)

# MLP Classifier for NER same will be used in Task-5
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

# training the model
clf.fit(X_train,y_train)

#evaluation on test set
y_pred=clf.predict(X_test)

# Token level metrics
accuracy=accuracy_score(y_test,y_pred)
macro_f1=f1_score(y_test,y_pred,average="macro")

print("\nToken-level Accuracy:",accuracy)
print("Macro-F1:",macro_f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=tag_names
))
