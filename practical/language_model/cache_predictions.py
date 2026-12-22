"""Cache exact frozen GPT-2-medium next-token probabilities for output-bias tuning."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data'
MODEL_ID = 'openai-community/gpt2-medium'
MODEL_REVISION = '6dcaa7a952f72f9298047fd5137cd6e4f05f41da'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID,
                        help='Hugging Face model ID or local checkpoint directory')
    parser.add_argument('--revision', default=MODEL_REVISION,
                        help='Pinned model revision used by the manuscript')
    parser.add_argument('--local-files-only', action='store_true',
                        help='Use only model/tokenizer files already available locally')
    args = parser.parse_args()
    started = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                               local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                local_files_only=args.local_files_only).eval()
    blocks = {}
    file_hashes = {}
    for split, count in [('train', 64), ('validation', 16)]:
        file = DATA / ('wikitext_' + split + '_rows_0_100.json')
        file_hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        rows = json.loads(file.read_text())['rows']
        text = '\n'.join(row['row']['text'] for row in rows)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        needed = count * 65
        assert len(tokens) >= needed
        blocks[split] = np.array(tokens[:needed], dtype=np.int64).reshape(count, 65)
    target_ids, counts = np.unique(blocks['train'][:, 1:], return_counts=True)
    order = np.lexsort((target_ids, -counts))
    selected = target_ids[order[:16]]
    out = {'token_ids': selected}
    for split, data in blocks.items():
        probabilities, base_logp, targets = [], [], []
        for start in range(0, len(data), 4):
            x = torch.tensor(data[start:start+4])
            with torch.inference_mode():
                logits = model(x[:, :-1]).logits
                logz = torch.logsumexp(logits, dim=-1)
                probs = torch.exp(logits[..., selected] - logz[..., None])
                truth = x[:, 1:]
                lp = torch.gather(logits, -1, truth[..., None]).squeeze(-1)-logz
            probabilities.append(probs.numpy().reshape(-1, len(selected)))
            base_logp.append(lp.numpy().reshape(-1))
            targets.append(truth.numpy().reshape(-1))
            print(split, min(start+4, len(data)), '/', len(data), flush=True)
        out[split+'_p0'] = np.concatenate(probabilities).astype(np.float64)
        out[split+'_logp_y'] = np.concatenate(base_logp).astype(np.float64)
        out[split+'_target_ids'] = np.concatenate(targets)
        out[split+'_blocks'] = data
    np.savez_compressed(ROOT/'cached_predictions.npz', **out)
    meta = {'model': 'openai-community/gpt2-medium', 'revision': args.revision,
            'parameters': sum(p.numel() for p in model.parameters()),
            'model_source': 'https://huggingface.co/openai-community/gpt2-medium',
            'dataset_source': 'https://huggingface.co/datasets/Salesforce/wikitext',
            'dataset': 'wikitext-2-raw-v1', 'source_rows_per_split': [0,100],
            'train_tokens': len(out['train_logp_y']), 'validation_tokens': len(out['validation_logp_y']),
            'context': '64 nonoverlapping training blocks and 16 validation blocks; each has 65 tokens, predicting tokens 2--65 from preceding tokens in that block',
            'trainable_parameters': '16 additive output-logit biases for most frequent training target token IDs; all original GPT-2 parameters frozen',
            'selected_token_ids': selected.tolist(), 'selected_token_strings': [tokenizer.decode([int(i)]) for i in selected],
            'selection_rule': '16 most frequent target tokens in fixed training slice; ties by token ID',
            'data_sha256': file_hashes, 'forward_dtype': 'float32', 'optimizer_dtype': 'float64',
            'device': 'CPU', 'threads': 2, 'python': platform.python_version(),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'elapsed_seconds': time.time()-started}
    (ROOT/'cache_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(meta, indent=2))

if __name__ == '__main__':
    main()
