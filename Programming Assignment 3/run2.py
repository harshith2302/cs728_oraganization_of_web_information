'''
Part 2: are we lost in the middle?

Goal:
    - visualize the attention from the query to gold document based on the distance between them
    - use attention as a metric to rank documents for a query 
'''
import gc
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import json 
import time
import pandas as pd
from tqdm import tqdm
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import os
from utils import load_model_tokenizer, PromptUtils, get_queries_and_items

# -------------------------
# Do NOT change
# -------------------------
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) 
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def query_to_docs_attention(attentions, query_span, doc_spans):
    """
    attentions: tuple(num_layers) of [1, heads, N, N]
    query_span: (start, end)
    doc_spans: list of (start, end)
    """
    doc_scores = torch.zeros(len(doc_spans), device=attentions[0].device)
    
    # TODO 1: implement to get final query to doc attention stored in doc_scores
    q_start, q_end = query_span
    num_layers = len(attentions)
    for layer_attn in attentions:
        layer_attn = layer_attn[0]  # [num_heads, N, N]
        for doc_idx, (d_start, d_end) in enumerate(doc_spans):
            # mean attention from query tokens -> doc tokens, across all heads
            doc_scores[doc_idx] += layer_attn[:, q_start:q_end, d_start:d_end].mean()
    doc_scores /= num_layers
    return doc_scores


def analyze_gold_attention(result, save_path="plot2/gold_attention_plot.png"):
    # TODO 2: visualize graph
    """
    input -> result: list of dicts with keys:
                        - gold_position
                        - gold_score
                        - gold_rank
    GOAL: Using the results data, generate a visualization that shows how attention to the gold tool varies with its position in the prompt.

    Requirements:
        - The plot should clearly illustrate whether position affects attention.
        - Save the plot as an image file under folder plot2.
        - You are free to choose how to aggregate and visualize the data.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    positions = np.array([r["gold_position"] for r in result])
    scores    = np.array([r["gold_score"] for r in result], dtype=float)

    # Bin positions to show trend clearly
    num_bins = 20
    bins = np.linspace(positions.min(), positions.max() + 1, num_bins + 1)
    bin_indices = np.digitize(positions, bins) - 1
    bin_centers, bin_means, bin_stds = [], [], []
    for b in range(num_bins):
        mask = bin_indices == b
        if mask.sum() > 0:
            bin_centers.append((bins[b] + bins[b + 1]) / 2)
            bin_means.append(scores[mask].mean())
            bin_stds.append(scores[mask].std())
    bin_centers = np.array(bin_centers)
    bin_means   = np.array(bin_means)
    bin_stds    = np.array(bin_stds)

    plt.figure(figsize=(10, 5))
    plt.scatter(positions, scores, alpha=0.15, s=8, color="steelblue", label="Individual queries")
    plt.plot(bin_centers, bin_means, color="crimson", linewidth=2, marker="o", label="Binned mean")
    plt.fill_between(bin_centers, bin_means - bin_stds, bin_means + bin_stds,
                     alpha=0.2, color="crimson", label="±1 std")
    plt.xlabel("Position of Gold Tool in Prompt")
    plt.ylabel("Attention Score (Gold Tool)")
    plt.title("Attention to Gold Tool vs. Its Position in Prompt")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved to {save_path}")


def get_query_span(input_ids, tokenizer, putils):
    # TODO 3: Query span
    """
    Identify the token span corresponding to the query.
    Note: you are free to add/remove args in this function
    """
    # Prompt layout (from create_prompt):
    #   prompt_prefix + all_docs + sep + add_text1 + sep + "Query: {q}\nCorrect tool_id:" + prompt_suffix
    sep_len         = len(tokenizer(" \n\n",             add_special_tokens=False).input_ids)
    query_tag_len   = len(tokenizer("Query: ",           add_special_tokens=False).input_ids)
    correct_tag_len = len(tokenizer("\nCorrect tool_id:", add_special_tokens=False).input_ids)

    last_doc_end = putils.doc_spans[-1][1]
    query_start  = last_doc_end + sep_len + putils.add_text1_length + sep_len + query_tag_len
    query_end    = input_ids.shape[0] - putils.prompt_suffix_length - correct_tag_len
    return (query_start, query_end)


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=64)
parser.add_argument('--model', type=str, default="/home/cccp/25m0834/RND/cs728/Llama-3.2-1B-Instruct-local")
parser.add_argument('--top_heads', type=int, default=20)
parser.add_argument("--debug", action="store_true", help="Enable debug mode")
args = parser.parse_args()


if __name__ == '__main__':
    seed_all(seed=args.seed)
    model_name = args.model
    device = "cuda:0"
    
    tokenizer, model = load_model_tokenizer(model_name=model_name, device=device, dtype=torch.float16)
    num_heads = model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers
    d = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    num_key_value_groups = num_heads//model.config.num_key_value_heads
    softmax_scaling=d**-0.5
    train_queries, test_queries, tools = get_queries_and_items()
 

    print("---- debug print start ----")
    print(f"seed: {args.seed}, model: {model_name}")  # removed args.dataset (not defined)
    print("model.config._attn_implementation: ", model.config._attn_implementation)

    dict_head_freq = {}
    df_data = []
    avg_latency = []
    count = 0
    start_time = time.time()
    results = []
    correct_at_1 = 0
    correct_at_5 = 0
    total = 0
    for qix in tqdm(range(len(test_queries))):
        sample =  test_queries[qix]
        qid = sample["qid"]
        question = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        # --------------------
        # Do Not change the shuffling here
        # --------------------
        num_dbs = len(tools)
        shuffled_keys = list(tools.keys())
        random.shuffle(shuffled_keys)

        putils = PromptUtils(
            tokenizer=tokenizer, 
            doc_ids=shuffled_keys, 
            dict_all_docs=tools,
            )
        item_spans = putils.doc_spans
        doc_lengths = putils.doc_lengths
        map_docname_id = putils.dict_doc_name_id
        map_id_docname = {v:k for k, v in map_docname_id.items()}
        db_lengths_pt = torch.tensor(doc_lengths, device=device)
        
        gold_tool_id = map_docname_id[gold_tool_name]

        prompt = putils.create_prompt(query=question)
        inputs = tokenizer(prompt, return_tensors = "pt", add_special_tokens = False).to(device)

        if args.debug and qix < 5:
            ip_ids = inputs.input_ids[0].cpu()
            print("-------"*5)
            print(prompt)
            print("-------"*5)
            print("---- doc1 ----")
            print(tokenizer.decode(ip_ids[item_spans[0][0]: item_spans[0][1]]))
            print("---- lastdoc ----")
            print(tokenizer.decode(ip_ids[item_spans[-1][0]: item_spans[-1][1]]))
            print("-------"*5)


        with torch.no_grad():
            attentions = model(**inputs).attentions
            '''
                attentions - tuple of length = # layers
                attentions[0].shape - [1, h, N, N] : first layer's attention matrix for h heads
            '''
        
        query_span = get_query_span(inputs.input_ids[0], tokenizer, putils)

        doc_scores = query_to_docs_attention(attentions, query_span, item_spans)

        # TODO: find gold_rank- rank of gold tool in doc_scores
        # TODO: find gold_score - score of gold tool
        ranked_docs = torch.argsort(doc_scores, descending=True)
        gold_rank  = (ranked_docs == gold_tool_id).nonzero(as_tuple=True)[0].item()
        gold_score = doc_scores[gold_tool_id].item()
        
        results.append({
            "qid": qid,
            "gold_position": gold_tool_id,
            "gold_score": gold_score,
            "gold_rank": gold_rank
        })

        # TODO: calucalte recall@1, recall@5 metric and print at end of loop
        total += 1
        if gold_rank == 0:
            correct_at_1 += 1
        if gold_rank < 5:
            correct_at_5 += 1

        del attentions
        torch.cuda.empty_cache()

    print(f"\nRecall@1: {correct_at_1 / total:.4f}")
    print(f"Recall@5: {correct_at_5 / total:.4f}")
    analyze_gold_attention(results)
