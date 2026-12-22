"""Поиск по смыслу. Запускается в отдельном окружении с PyTorch, только на CPU."""
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from threading import Lock

BASE=Path(__file__).resolve().parent
DATA=BASE/'materials.json'
INDEX=BASE/'e5.npz'
ENV=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'NetologyIBYM/models/Scripts/python.exe'
PYTHON=os.getenv('IBYM_E5_PYTHON',str(ENV))
worker=None
unavailable=False
lock=Lock()

def semantic(query):
    global worker,unavailable
    if unavailable or not INDEX.exists() or not Path(PYTHON).exists() or os.getenv('IBYM_DENSE','1')=='0':
        return {}
    with lock:
        try:
            if worker is None:
                worker=subprocess.Popen([PYTHON,'-X','utf8','-B',str(Path(__file__).resolve()),'--serve'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8',
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            worker.stdin.write(json.dumps(query,ensure_ascii=False)+'\n')
            worker.stdin.flush()
            return json.loads(worker.stdout.readline())
        except (OSError,ValueError):
            unavailable=True
            print('E5 недоступна, продолжаю с TF-IDF и BM25.',file=sys.stderr)
            return {}

def shutdown():
    if worker is not None and worker.poll() is None:
        worker.stdin.close()
        try:worker.wait(timeout=5)
        except subprocess.TimeoutExpired:worker.terminate()
if __name__!='__main__':
    import atexit
    atexit.register(shutdown)

def main():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false',TRANSFORMERS_VERBOSITY='error',CUDA_VISIBLE_DEVICES='')
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(6)
    signature=hashlib.sha256(DATA.read_bytes()).hexdigest()
    model=SentenceTransformer('intfloat/multilingual-e5-base',device='cpu',local_files_only=True)
    model.max_seq_length=384
    if '--serve' in sys.argv:
        with np.load(INDEX,allow_pickle=False) as index:
            if signature!=str(index['signature']):raise ValueError('Пересоберите e5.npz')
            vectors=index['vectors'].astype('float32')
            keys=index['keys'].tolist()
        for line in sys.stdin:
            query=json.loads(line)
            vec=model.encode('query: '+query,normalize_embeddings=True,show_progress_bar=False)
            scores=vectors @ vec
            ids=np.argsort(scores)[-30:][::-1]
            print(json.dumps({keys[i]:round(float(scores[i]),5) for i in ids}),flush=True)
    else:
        entries=json.loads(DATA.read_text('utf-8'))
        passages=['passage: '+x['text'] for x in entries]
        vectors=model.encode(passages,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
        np.savez(INDEX,vectors=vectors.astype('float16'),keys=[x['id'] for x in entries],signature=signature)
        print('Индекс E5',vectors.shape)

if __name__=='__main__':main()
