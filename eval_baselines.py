import click
import torch
from mteb import MTEB
from transformers import AutoTokenizer

from chunked_pooling.wrappers import load_model
from chunked_pooling.chunked_eval_tasks import *
from chunked_pooling.fusion_models import MeanHistoryFusion
from chunked_pooling.fusion_eval import get_fusion_task

@click.command()
@click.option('--task-name', default='FiQA2018Chunked', help='评测数据集')
def main(task_name):
    model_name = 'jinaai/jina-embeddings-v2-small-en'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"📊 启动独立评测模块: 纯基线测试 | 数据集: {task_name}")
    
    base_model, has_instructions = load_model(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if torch.cuda.is_available(): base_model = base_model.cuda()
    base_model.eval()

    chunking_args = {
        'chunk_size': 256, 'chunking_strategy': 'fixed', 'tokenizer': tokenizer,
        'model_has_instructions': has_instructions, 'chunked_pooling_enabled': False
    }
    
    TaskClass = globals()[task_name]

    print("\n" + "="*50)
    print("▶️ Baseline 1: Naive Chunking (官方纯净版硬切分，绝对保证公平)")
    # 【核心修改】：不使用我们的 Wrapper，直接调 Jina 原版！
    task_naive_official = TaskClass(**chunking_args)
    # 【核心修改】：添加 output_folder，将结果持久化保存到硬盘
    MTEB(tasks=[task_naive_official], **chunking_args).run(
        base_model, eval_splits=['test'], output_folder='results-naive-pooling', overwrite_results=True
    )

    print("\n" + "="*50)
    print("▶️ Baseline 2: Mean History (消融实验)")
    FusionTaskCls = get_fusion_task(TaskClass)
    task_mean = FusionTaskCls(fusion_net=MeanHistoryFusion().to(device), strategy_name="Baseline 2: Mean History", **chunking_args)
    MTEB(tasks=[task_mean], **chunking_args).run(
        base_model, eval_splits=['test'], output_folder='results-mean-history', overwrite_results=True
    )

if __name__ == "__main__":
    main()