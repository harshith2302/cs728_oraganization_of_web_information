import torch
from tqdm import tqdm
from utils import PromptUtils
import random

def select_retrieval_heads(train_queries, model, tokenizer, tools, device, max_heads=20):
    num_layers=model.config.num_hidden_layers
    num_heads= model.config.num_attention_heads
    head_scores= torch.zeros(num_layers, num_heads, device=device)

    sep_len= len(tokenizer(" \n\n",add_special_tokens=False).input_ids)
    query_tag_len= len(tokenizer("Query: ",add_special_tokens=False).input_ids)
    correct_tag_len=len(tokenizer("\nCorrect tool_id:", add_special_tokens=False).input_ids)

    for qix in tqdm(range(len(train_queries))):
        sample=train_queries[qix]
        question=sample["text"]
        gold_tool_name=sample["gold_tool_name"]

        tool_ids =list(tools.keys())
        random.shuffle(tool_ids)
        putils =PromptUtils(tokenizer=tokenizer, doc_ids=tool_ids, dict_all_docs=tools)
        item_spans= putils.doc_spans
        map_docname_id=putils.dict_doc_name_id

        prompt =putils.create_prompt(query=question)
        inputs =tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        input_ids= inputs.input_ids[0]

        last_doc_end=putils.doc_spans[-1][1]
        q_start=last_doc_end+sep_len+putils.add_text1_length+sep_len+query_tag_len
        q_end= input_ids.shape[0]-putils.prompt_suffix_length-correct_tag_len
        gold_tool_id= map_docname_id[gold_tool_name]

        with torch.no_grad():
            attentions=model(**inputs).attentions

        num_docs=len(item_spans)
        for layer_idx,layer_attn in enumerate(attentions):
            layer_attn=layer_attn[0]
            doc_scores_per_head=torch.zeros(num_heads,num_docs,device=device)
            for doc_idx, (d_start,d_end) in enumerate(item_spans):
                doc_scores_per_head[:,doc_idx]=layer_attn[:,q_start:q_end,d_start:d_end].mean(dim=[1, 2])
            ranked=torch.argsort(doc_scores_per_head,dim=1,descending=True)
            for h in range(num_heads):
                gold_rank=(ranked[h]==gold_tool_id).nonzero(as_tuple=True)[0].item()
                head_scores[layer_idx, h]+=1.0/(gold_rank+1)

        del attentions
        torch.cuda.empty_cache()

    flat_scores=head_scores.view(-1)
    topk_indices=torch.topk(flat_scores,k=max_heads).indices.cpu().tolist()
    selected_heads=[(idx//num_heads,idx%num_heads) for idx in topk_indices]
    assert len(selected_heads)==max_heads
    return selected_heads
