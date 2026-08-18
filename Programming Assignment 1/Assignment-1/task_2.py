import numpy as np
import json
from collections import Counter
from scipy.sparse import csr_matrix, save_npz
from sklearn.decomposition import TruncatedSVD

with open('updated_vocab_document_dict.json', 'r') as f:
    datavocab = json.load(f)

# Inspection of vocab doc
#print(datavocab.keys())
#print(datavocab['Actor'][0])

tokens = list(datavocab.keys())
tokentorow = {token: i for i, token in enumerate(tokens)}

numtokens = len(tokens)
numdocs = 614664

rows = []
cols = []
vals = []

for token, occs in datavocab.items():
    rowid = tokentorow[token]

    doc_ids = [entry[0] for entry in occs]
    doc_counts = Counter(doc_ids)

    for doc_id, count in doc_counts.items():
        rows.append(rowid)
        cols.append(doc_id)
        vals.append(count)

# building csr matrix
csr = csr_matrix(
    (vals, (rows, cols)),
    shape=(numtokens, numdocs),
    dtype=np.int32
)

# inspection of csr matrix
#print(csr.shape)
#print(csr.nnz)

save_npz("token_document_count_csr.npz", csr) # saving the csr matrix as a .npz file

with open("tokens.txt", "w", encoding="utf-8") as f:
    for token in tokens:
        f.write(token + "\n") # saving the tokens in tokens.txt file

for d in [50, 100, 200, 300]:
    # performing SVD for different dimesnions
    svd = TruncatedSVD(n_components=d,random_state=0)

    U = svd.fit_transform(csr)
    Sigma = svd.singular_values_
    W = U * Sigma

    # inspecting the shapes of U, Sigma, W
    #print(U.shape)
    #print(Sigma.shape)
    #print(W.shape)
    np.save(f"svdembeddingsd{d}.npy", W) # saving the embeddings as .npy files