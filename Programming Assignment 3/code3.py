import torch
from tqdm import tqdm
from utils import PromptUtils
import random 

def select_retrieval_heads(train_queries, model, tokenizer, tools, device, max_heads=20):
    # TODO 3: Head selection
    """
    Identify a subset of attention heads that are most useful for retrieving the correct tool.

    Requirements:
    - Use the same prompt structure as Part-2
    - Use attention patterns(query -> tool) to score heads
    - Aggregate signals across training queries
    - Return "max_heads" heads as (layer, head)

    Notes:
    - You must construct prompts and extract attentions inside this function
    - Avoid hardcoding specific queries or tools
    """

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads

    # accumulate scores per head
    head_scores = torch.zeros(num_layers, num_heads, device=device)

    sep_len=len(tokenizer(" \n\n",add_special_tokens=False).input_ids)
    query_tag_len=len(tokenizer("Query: ",add_special_tokens=False).input_ids)
    correct_tag_len=len(tokenizer("\nCorrect tool_id:",add_special_tokens=False).input_ids)

    for qix in tqdm(range(len(train_queries))):

        sample=train_queries[qix]
        question=sample["text"]
        gold_tool_name=sample["gold_tool_name"]

        tool_ids=list(tools.keys())
        random.shuffle(tool_ids)
        putils=PromptUtils(
        tokenizer=tokenizer, 
        doc_ids=tool_ids, 
        dict_all_docs=tools,
        )
        item_spans=putils.doc_spans
        doc_lengths=putils.doc_lengths
        map_docname_id=putils.dict_doc_name_id
        map_id_docname={v:k for k, v in map_docname_id.items()}
        db_lengths_pt=torch.tensor(doc_lengths, device=device)
        
        prompt=putils.create_prompt(query=question)
        inputs=tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to(device)

        input_ids=inputs.input_ids[0]

        # compute query span
        last_doc_end=putils.doc_spans[-1][1]
        query_start=last_doc_end+sep_len+putils.add_text1_length+sep_len+query_tag_len
        query_end=input_ids.shape[0]-putils.prompt_suffix_length-correct_tag_len
        q_start,q_end=query_start, query_end

        gold_tool_id=map_docname_id[gold_tool_name]

        with torch.no_grad():
            attentions=model(**inputs).attentions 

        # Add your head scoring logic after this line
        # Strategy: for each head, score all docs and give +1 credit if gold tool is ranked #1
        num_docs=len(item_spans)
        for layer_idx,layer_attn in enumerate(attentions):
            layer_attn=layer_attn[0]  # [num_heads, N, N]
            # compute per-head score for each doc: [num_heads, num_docs]
            doc_scores_per_head=torch.zeros(num_heads,num_docs,device=device)
            for doc_idx, (d_start,d_end) in enumerate(item_spans):
                doc_scores_per_head[:,doc_idx] = layer_attn[:,q_start:q_end,d_start:d_end].mean(dim=[1, 2])
            # check which heads ranked gold tool first
            ranked=torch.argsort(doc_scores_per_head,dim=1,descending=True)
            gold_ranks=(ranked==gold_tool_id).nonzero(as_tuple=False)
            top1_heads=gold_ranks[gold_ranks[:,1]==0,0]
            head_scores[layer_idx,top1_heads]+=1

        del attentions
        torch.cuda.empty_cache()

    # TODO: select top heads
    flat_scores=head_scores.view(-1)
    topk_indices=torch.topk(flat_scores,k=max_heads).indices.cpu().tolist()
    selected_heads=[(idx//num_heads,idx%num_heads) for idx in topk_indices]

    # example expected format:
    # [(layer1, head3), (layer5, head10), ...]
    assert len(selected_heads)==max_heads
    return selected_heads
