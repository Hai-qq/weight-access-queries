@echo off
cd /d C:\Users\user\wspb
set "PYTHONPATH=C:\Users\user\wspb\src"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_OFFLINE=1"
.venv\Scripts\python.exe -c "from pathlib import Path; from transformers import GPT2TokenizerFast; from wspb.ioi import GPT2_REPO, GPT2_REVISION; from wspb.ioi.protect import load_wikitext_chunks; path = Path('data/wikitext2/test.txt'); tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_REPO, revision=GPT2_REVISION, local_files_only=True); tokens = tokenizer.encode(path.read_text(encoding='utf-8'), add_special_tokens=False, verbose=False); print('tokens:', len(tokens), 'complete chunks:', len(tokens)//128); chunks = load_wikitext_chunks(lambda source: tokens, tokenizer.bos_token_id, path, n_chunks=256, chunk_len=128, start_chunk=768); assert chunks.shape == (256, 129) and chunks[0, 1:].tolist() == tokens[768*128:769*128] and chunks[-1, 1:].tolist() == tokens[1023*128:1024*128]; print('chunk bounds verified:', tuple(chunks.shape))"
