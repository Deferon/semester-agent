"""Пять вызовов Qwen4 и тестовый набор поиска в локальном Langfuse."""
import json
import os
from pathlib import Path
import tempfile
import uuid
from urllib.parse import urlparse

NAME='semester-retrieval-26'
def main():
    url=os.getenv('LANGFUSE_BASE_URL','http://127.0.0.1:3086')
    if urlparse(url).hostname not in {'localhost','127.0.0.1'}:
        raise ValueError('Укажите локальный адрес Langfuse')
    if not all(os.getenv(k) for k in ('LANGFUSE_PUBLIC_KEY','LANGFUSE_SECRET_KEY')):
        raise SystemExit('Нужны переменные LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY')
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(IBYM_DATA=tmp,IBYM_LIVE_TRACING='1',LANGFUSE_BASE_URL=url)
        from agent import CourseAgent
        from evaluate import evaluate
        from library import BASE
        agent=CourseAgent()
        lf=agent.tracer
        traces=[]
        try:
            lf.create_dataset(name=NAME,description='Эталонные карточки для проверки поиска')
            tests=evaluate(False)['examples']
            for row in tests:
                lf.create_dataset_item(id=str(uuid.uuid5(uuid.NAMESPACE_URL,NAME+'/'+row['question'])),
                    dataset_name=NAME,input={'question':row['question']},
                    expected_output={'card':row['expected']},metadata={'retrieved':row['retrieved'],'rank':row['rank']})
            items=lf.get_dataset(NAME).items
            assert {(x.input['question'],x.expected_output['card']) for x in items}=={(r['question'],r['expected']) for r in tests}
            requests=['Найди слайды про гибридный поиск','Объясни, как работает BM25 в RAG',
                      'Сгенерируй один новый вопрос по RAG','Б','Мой результат']
            token=None
            for question in requests:
                result=agent.ask(question,'demo',token)
                step=result['steps'][0]
                token=(result.get('active') or {}).get('token')
                traces.append(dict(trace=result['trace'],tool=step['name'],route=step['route'],model=result['model']))
                print(step['name'],result['trace'],flush=True)
            assert len({t['tool'] for t in traces})==5
            receipt=dict(dataset=NAME,items=len(items),traces=traces)
            (BASE/'demo/live.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf-8')
        finally:
            lf.shutdown()

if __name__=='__main__':
    main()
