import click
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import os

from chunked_pooling.wrappers import load_model
from chunked_pooling.chunked_eval_tasks import * from chunked_pooling.fusion_models import ChunkAttnResFusion

# 复用上一版的 Collate 和数据准备函数
def custom_collate(batch):
    q_embs = torch.stack([item['query_emb'] for item in batch])
    chunk_list = [item['chunks_emb'] for item in batch]
    max_len = max(c.size(0) for c in chunk_list)
    B, D = len(batch), chunk_list[0].size(1)
    
    padded_chunks = torch.zeros(B, max_len, D)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    targets = []
    
    for i, c in enumerate(chunk_list):
        l = c.size(0)
        padded_chunks[i, :l, :] = c
        mask[i, :l] = True
        targets.append(i * max_len + batch[i]['target_idx'])
        
    return {'q_embs': q_embs, 'padded_chunks': padded_chunks, 'mask': mask, 'targets': torch.tensor(targets, dtype=torch.long)}

def prepare_train_data_from_mteb(task_instance, model, tokenizer, split='test'):
    from tqdm import tqdm
    print(f"\n📦 正在从 {task_instance.metadata.name} 提取训练特征...")
    corpus = task_instance.corpus[split]
    queries = task_instance.queries[split]
    relevant_docs = task_instance.relevant_docs[split]
    
    processed_data = []
    for qid, qrels in tqdm(relevant_docs.items()):
        query_text = queries[qid]
        doc_id = list(qrels.keys())[0]
        doc_item = corpus[doc_id]
        full_doc = f"{doc_item.get('title', '')} {doc_item['text']}"
        
        chunks = []
        best_chunk_idx = 0
        max_overlap = -1
        query_words = set(query_text.lower().split())
        
        for idx, i in enumerate(range(0, len(full_doc), 256)):
            chunk = full_doc[i:i+256]
            chunks.append(chunk)
            overlap = len(query_words.intersection(set(chunk.lower().split())))
            if overlap > max_overlap:
                max_overlap = overlap
                best_chunk_idx = idx
                
        if len(chunks) < 2: continue
        
        q_emb = torch.tensor(model.encode(query_text)).unsqueeze(0)
        c_embs = torch.tensor(model.encode(chunks))
        processed_data.append({'query_emb': q_emb.squeeze(0), 'chunks_emb': c_embs, 'target_idx': best_chunk_idx})
    return processed_data

@click.command()
@click.option('--task-name', default='SciFactChunked', help='用于提取训练数据的数据集名称')
@click.option('--epochs', default=10, help='训练轮次')
def main(task_name, epochs):
    model_name = 'jinaai/jina-embeddings-v2-small-en'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"🔥 启动独立训练模块 | 数据集: {task_name}")
    
    base_model, _ = load_model(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if torch.cuda.is_available(): base_model = base_model.cuda()
    base_model.eval()

    TaskClass = globals()[task_name]
    dummy_task = TaskClass(chunking_strategy='fixed')
    dummy_task.load_data()

    train_data = prepare_train_data_from_mteb(dummy_task, base_model, tokenizer)
    dataloader = DataLoader(train_data, batch_size=128, shuffle=True, collate_fn=custom_collate)
    
    fusion_model = ChunkAttnResFusion(hidden_size=512).to(device)
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=2e-3)
    
    print(f"\n🧠 正在训练融合网络...")
    fusion_model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            q_embs, c_embs, valid_mask = batch['q_embs'].to(device), batch['padded_chunks'].to(device), batch['mask'].view(-1).to(device)
            fused_c_embs = fusion_model(c_embs)
            
            q_embs = F.normalize(q_embs, p=2, dim=1)
            fused_c_embs_flat = F.normalize(fused_c_embs.view(-1, 512), p=2, dim=1)
            
            sim_scores = torch.matmul(q_embs, fused_c_embs_flat.T) / 0.05
            sim_scores[:, ~valid_mask] = -1e9
            
            loss = F.cross_entropy(sim_scores, batch['targets'].to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f} | Gate: {fusion_model.gate.item():.4f}")
    
    # 【解耦核心】：显式保存权重！
    os.makedirs("checkpoints", exist_ok=True)
    save_path = f"checkpoints/fusion_best_{task_name}.pt"
    torch.save(fusion_model.state_dict(), save_path)
    print(f"\n✅ 训练完成！模型权重已保存至: {save_path}")

if __name__ == "__main__":
    main()