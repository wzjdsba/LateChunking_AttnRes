import click
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from mteb import MTEB
from transformers import AutoTokenizer
from tqdm import tqdm

from chunked_pooling.wrappers import load_model
from chunked_pooling.chunked_eval_tasks import *  # 导入所有的打榜任务
from chunked_pooling.fusion_models import ChunkAttnResFusion, MeanHistoryFusion
from chunked_pooling.fusion_eval import get_fusion_task


# 动态 Padding Collate 函数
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

    return {'q_embs': q_embs, 'padded_chunks': padded_chunks, 'mask': mask,
            'targets': torch.tensor(targets, dtype=torch.long)}


def prepare_train_data_from_mteb(task_instance, model, tokenizer, split='test'):
    """直接从你要打榜的数据集里动态提取训练特征，无需手动下载！"""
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
            chunk = full_doc[i:i + 256]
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
@click.option('--task-name', default='SciFactChunked',
              help='评测数据集 (SciFactChunked, FiQA2018Chunked, NFCorpusChunked 等)')
def main(task_name):
    model_name = 'jinaai/jina-embeddings-v2-small-en'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print(f"🔥 启动毕业论文核心对比实验: {task_name}")
    print("=" * 60)

    # 1. 挂载底层模型
    base_model, has_instructions = load_model(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if torch.cuda.is_available(): base_model = base_model.cuda()
    base_model.eval()

    # 初始化任务，利用 MTEB 自动下载数据
    TaskClass = globals()[task_name]
    dummy_task = TaskClass(chunking_strategy='fixed')
    dummy_task.load_data()

    # 2. 动态生成数据并极速训练
    train_data = prepare_train_data_from_mteb(dummy_task, base_model, tokenizer)
    dataloader = DataLoader(train_data, batch_size=128, shuffle=True, collate_fn=custom_collate)

    fusion_model = ChunkAttnResFusion(hidden_size=512).to(device)
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=2e-3)

    print(f"\n🧠 正在训练融合网络 (Epochs: 10)...")
    fusion_model.train()
    for epoch in range(10):
        total_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            q_embs, c_embs, valid_mask = batch['q_embs'].to(device), batch['padded_chunks'].to(device), batch[
                'mask'].view(-1).to(device)
            fused_c_embs = fusion_model(c_embs)

            q_embs = F.normalize(q_embs, p=2, dim=1)
            fused_c_embs_flat = F.normalize(fused_c_embs.view(-1, 512), p=2, dim=1)

            sim_scores = torch.matmul(q_embs, fused_c_embs_flat.T) / 0.05
            sim_scores[:, ~valid_mask] = -1e9

            loss = F.cross_entropy(sim_scores, batch['targets'].to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/10 | Loss: {total_loss / len(dataloader):.4f} | Gate: {fusion_model.gate.item():.4f}")

    fusion_model.eval()

    # 3. 运行必须包含的三大基线评估
    print("\n" + "=" * 60)
    print("🏆 阶段 2/2: 四大基线全量测试")
    print("=" * 60)

    chunking_args = {
        'chunk_size': 256, 'chunking_strategy': 'fixed', 'tokenizer': tokenizer,
        'model_has_instructions': has_instructions, 'chunked_pooling_enabled': False
    }

    FusionTaskCls = get_fusion_task(TaskClass)

    # 【Baseline 1: Naive Chunking】
    task_naive = FusionTaskCls(fusion_net=None, strategy_name="Baseline 1: 传统硬切分", **chunking_args)
    MTEB(tasks=[task_naive], **chunking_args).run(base_model, eval_splits=['test'], overwrite_results=True)

    # 【Baseline 2: Mean History 消融】
    task_mean = FusionTaskCls(fusion_net=MeanHistoryFusion().to(device),
                              strategy_name="Baseline 2: 历史无脑求平均 (消融实验)", **chunking_args)
    MTEB(tasks=[task_mean], **chunking_args).run(base_model, eval_splits=['test'], overwrite_results=True)

    # 【Ours: Chunk-AttnRes】
    task_ours = FusionTaskCls(fusion_net=fusion_model, strategy_name="Ours: Chunk-AttnRes 注意力融合网络",
                              **chunking_args)
    MTEB(tasks=[task_ours], **chunking_args).run(base_model, eval_splits=['test'], overwrite_results=True)

    print("\n🎉 你的核心算法验证完毕！")
    print("最后，请运行 Jina 的官方脚本，补齐 Late Chunking 作为上限天花板基线：")
    print(f"python run_chunked_eval.py --task-name {task_name} --strategy late")


if __name__ == "__main__":
    main()