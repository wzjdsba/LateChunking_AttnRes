import click
import torch
import os
from mteb import MTEB
from transformers import AutoTokenizer

from chunked_pooling.wrappers import load_model
from chunked_pooling.chunked_eval_tasks import *
from chunked_pooling.fusion_models import ChunkAttnResFusion
from chunked_pooling.fusion_eval import get_fusion_task

@click.command()
@click.option('--task-name', default='FiQA2018Chunked', help='评测数据集')
@click.option('--ckpt-path', required=True, help='权重路径')
def main(task_name, ckpt_path):
    model_name = 'jinaai/jina-embeddings-v2-small-en'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}")
    
    fusion_model = ChunkAttnResFusion(hidden_size=512).to(device)
    fusion_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    fusion_model.eval()
    
    base_model, has_instructions = load_model(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if torch.cuda.is_available(): base_model = base_model.cuda()
    base_model.eval()

    chunking_args = {
        'chunk_size': 256, 'chunking_strategy': 'fixed', 'tokenizer': tokenizer,
        'model_has_instructions': has_instructions, 'chunked_pooling_enabled': False
    }
    
    TaskClass = globals()[task_name]
    FusionTaskCls = get_fusion_task(TaskClass)

    print("\n" + "="*50)
    print("▶️ 开始评估 Ours: Chunk-AttnRes")
    task_ours = FusionTaskCls(fusion_net=fusion_model, strategy_name="Ours: Chunk-AttnRes", **chunking_args)
    # 将我们的模型打榜结果也保存下来
    MTEB(tasks=[task_ours], **chunking_args).run(
        base_model, eval_splits=['test'], output_folder='results-ours-attnres', overwrite_results=True
    )

if __name__ == "__main__":
    main()