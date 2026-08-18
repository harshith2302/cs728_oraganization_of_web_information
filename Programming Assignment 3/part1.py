import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from utils import get_queries_and_items

train_queries, test_queries, tools = get_queries_and_items()

def recallk_score(rankedTools, goldTool, k):
    rankedTools = rankedTools[:k]
    if goldTool in rankedTools:
        return 1
    else:
        return 0

#preparing for bm25
tool_names = list(tools.keys())
tool_descriptions = [tools[tool_name] for tool_name in tool_names]

tokenized_descriptions = [ desc.lower().split() for desc in tool_descriptions]

bm25 = BM25Okapi(tokenized_descriptions)

#bm25 score function
def bm25_score(query):
    tokenized_query = query.lower().split()
    ranking_scores = bm25.get_scores(tokenized_query)
    indices = list(range(len(ranking_scores)))
    indices.sort(key=lambda x: ranking_scores[x], reverse=True)
    ranked_tools = [tool_names[i] for i in indices]
    return ranked_tools


#preparing for sentence transformer
model_msmarco_MiniLM = SentenceTransformer('msmarco-MiniLM-L-6-v3')
minilm_tool_embeddings = model_msmarco_MiniLM.encode(tool_descriptions, convert_to_numpy=True)

#sentence transformer score function
def miniLM_score(query):
    query_embedding = model_msmarco_MiniLM.encode([query], convert_to_numpy=True)
    scores = cosine_similarity(query_embedding, minilm_tool_embeddings)[0]
    ranked_indices = np.argsort(scores)[::-1]
    ranked_tools = [tool_names[i] for i in ranked_indices]
    return ranked_tools

# preparing for UAE_large
model_UAE_large = SentenceTransformer('WhereIsAI/UAE-Large-V1')
uaeLarge_tool_embeddings = model_UAE_large.encode(tool_descriptions, convert_to_numpy=True)

#sentence transformer score function
def UAE_large_score(query):
    query_embedding = model_UAE_large.encode([query], convert_to_numpy=True)
    scores = cosine_similarity(query_embedding, uaeLarge_tool_embeddings)[0]
    ranked_indices = np.argsort(scores)[::-1]
    ranked_tools = [tool_names[i] for i in ranked_indices]
    return ranked_tools

#computing recall scores for each models

results = {}

methods = {
    "bm25": bm25_score,
    "minilm": miniLM_score,
    "uae_large": UAE_large_score
}

n = len(test_queries)

for name, method in methods.items():
    recall1_score=0
    recall5_score=0
    
    for query in test_queries:
        gold = query["gold_tool_name"]
        ranked = method(query["text"])
        recall1_score += recallk_score(ranked, gold, 1)
        recall5_score += recallk_score(ranked, gold, 5)

    recall1_score /= n
    recall5_score /= n
    results[name] = {
        "recall@1": recall1_score,
        "recall@5": recall5_score
    }

print(results)

