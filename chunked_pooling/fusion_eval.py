import torch
import numpy as np
from tqdm import tqdm
from mteb.evaluation.evaluators import RetrievalEvaluator

def get_fusion_task(base_task_cls):
    class FusionTask(base_task_cls):
        def __init__(self, fusion_net=None, strategy_name="Custom", **kwargs):
            super().__init__(**kwargs)
            self.fusion_net = fusion_net
            self.strategy_name = strategy_name

        def _evaluate_monolingual(self, model, corpus, queries, relevant_docs, lang=None, batch_size=1, encode_kwargs=None, **kwargs):
            print(f"\n🚀 正在评估策略: [{self.strategy_name}]")
            
            query_ids = list(queries.keys())
            query_texts = [queries[k] for k in query_ids]
            
            # 使用官方正确的 encode_queries 获取查询向量
            if hasattr(model, 'encode_queries'):
                query_embs = model.encode_queries(query_texts)
            else:
                query_embs = model.encode(query_texts)

            corpus_ids = list(corpus.keys())
            corpus_texts = [f"{corpus[k].get('title', '')} {corpus[k]['text']}" for k in corpus_ids]
            
            corpus_embs = []
            with torch.no_grad():
                for i in tqdm(range(len(corpus_texts)), desc="提取与特征融合"):
                    text = corpus_texts[i]
                    
                    # 【核心修复】：直接调用 chunker，绝对不要用带 CLS 偏移的 _calculate_annotations！
                    raw_annotations = self.chunker.chunk(text, self.tokenizer, chunking_strategy=self.chunking_strategy, **self.chunking_args)
                    
                    # 修复极短/空文档导致的 0 向量 (除以0警告)
                    if len(raw_annotations) == 0:
                        chunk_texts = [text if text.strip() else "empty"]
                    else:
                        tokens = self.tokenizer.encode_plus(text, add_special_tokens=False)
                        chunk_texts = [self.tokenizer.decode(tokens.encodings[0].ids[s:e]) for s, e in raw_annotations]
                    
                    # 【核心修复】：使用官方正确的 encode_corpus 编码文章
                    if hasattr(model, 'encode_corpus'):
                        base_embs = torch.tensor(model.encode_corpus(chunk_texts)).to(model.device).unsqueeze(0)
                    else:
                        base_embs = torch.tensor(model.encode(chunk_texts)).to(model.device).unsqueeze(0)
                    
                    # 挂载我们的创新融合网络
                    if self.fusion_net is not None:
                        fused_embs = self.fusion_net(base_embs)
                    else:
                        fused_embs = base_embs
                        
                    corpus_embs.append(fused_embs.squeeze(0).cpu().numpy())

            max_chunks = max([len(x) for x in corpus_embs])
            k_values = self._calculate_k_values(max_chunks)
            max_k = int(max(k_values) / max_chunks)
            
            chunk_id_list, doc_to_chunk, flattened_corpus_embs = self.flatten_corpus_embs(corpus_embs, corpus_ids)
            similarity_matrix = np.dot(query_embs, flattened_corpus_embs.T)
            results = self.get_results(chunk_id_list, k_values, query_ids, similarity_matrix)
            doc_results = self.get_doc_results(results)

            ndcg, _map, recall, precision, _ = RetrievalEvaluator.evaluate(
                relevant_docs, doc_results, [k for k in k_values if k <= max_k], ignore_identical_ids=True
            )
            mrr, _ = RetrievalEvaluator.evaluate_custom(
                relevant_docs, doc_results, [k for k in k_values if k <= max_k], 'mrr'
            )
            
            scores = {
                "Recall@10": recall.get("Recall@10", 0),
                "nDCG@10": ndcg.get("NDCG@10", 0),
                "MRR@10": mrr.get("MRR@10", 0)
            }
            print(f"📊 最终成绩 => Recall@10: {scores['Recall@10']:.4f} | nDCG@10: {scores['nDCG@10']:.4f} | MRR@10: {scores['MRR@10']:.4f}")
            
            mteb_scores = {**{f"ndcg_at_{k.split('@')[1]}": v for (k, v) in ndcg.items()}}
            mteb_scores["main_score"] = mteb_scores.get("ndcg_at_10", 0)
            return mteb_scores

    return FusionTask