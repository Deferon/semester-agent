"""Семь настоящих запросов к модели. Отдельная временная БД, без облака."""
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime

def read_demo(base):
    rows = json.loads((base/"demo"/"runs.json").read_text(encoding="utf-8"))
    spans = [json.loads(v) for v in (base/"demo"/"langfuse.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        events = []
        for span in sorted(spans, key=lambda x:x["start_time"]):
            if span["context"]["trace_id"] != "0x"+row["trace"]:
                continue
            attrs = span["attributes"]
            duration = datetime.fromisoformat(span["end_time"]) - datetime.fromisoformat(span["start_time"])
            events.append(dict(name=span["name"], kind=attrs["langfuse.observation.type"],
                ms=round(duration.total_seconds()*1000,2), span=span["context"]["span_id"],
                usage=attrs.get("langfuse.observation.usage_details"),
                output=attrs.get("langfuse.observation.output")))
        row["events"]=events
    return rows


def render(base):
    template = (base/"index.html").read_text(encoding="utf-8")
    data = json.dumps(read_demo(base), ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace('id="offline" type="application/json">null</script>', 'id="offline" type="application/json">'+data+'</script>')
    # Встроенные страницы для просмотра примера без веб-сервера и без сети.
    from cards import card
    import base64
    from library import DOCS
    slides={}
    for turn in json.loads(data):
        for citation in turn['steps'][0]['result']['sources']:
            key=citation['id']
            raw=card(DOCS[key]).encode('utf-8')
            slides[key]='data:image/svg+xml;base64,'+base64.b64encode(raw).decode('ascii')
    html=html.replace('id="slideData" type="application/json">{}</script>', 'id="slideData" type="application/json">'+json.dumps(slides)+'</script>')
    (base/"Демонстрация.html").write_text(html, encoding="utf-8")



def run():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['IBYM_DATA']=tmp
        os.environ.pop('IBYM_LIVE_TRACING',None)
        from agent import CourseAgent, STORE
        from tools_course import BASE, LETTERS
        agent=CourseAgent()
        turns=[]
        def ask(q,expected,token=None):
            row=agent.ask(q,'демонстрация',token)
            step=row['steps'][0]
            print(q,step['name'],step['route'],row['ms'],row['answer'],flush=True)
            assert step['name']==expected
            turns.append(row)
            return row
        def choose(right):
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(agent.db)) as db:
                pending=json.loads(db.execute('SELECT data FROM sessions').fetchone()[0])['pending']
            pos=pending['order'].index(0 if right else 1)
            row=ask(LETTERS[pos],'check_answer',pending['token'])
            grade=row['steps'][0]['result']['grade']
            assert grade['ok']==right and grade['evidence'] in row['steps'][0]['result']['sources'][0]['text']
        ask('Где в наших слайдах разбирают BM25 и гибридный поиск?','search_materials')
        ask('Чем гибридный поиск отличается от реранжирования в RAG?','explain_topic')
        first=ask('Сгенерируй тест из 2 новых вопросов по этой теме.','make_quiz')
        assert first['active'] and first['active']['generated']
        choose(False)
        second=ask('Следующий вопрос','make_quiz')
        assert second['active']['generated'] and second['active']['title']!=first['active']['title']
        choose(True)
        ask('Какой у меня результат и что повторить?','review_progress')
        spans=[json.loads(line) for line in (STORE/'langfuse.jsonl').read_text('utf-8').splitlines()]
        for span in spans:
            span['resource']['attributes'].pop('service.instance.id',None)
        for turn in turns:
            subset=[s for s in spans if s['context']['trace_id']=='0x'+turn['trace']]
            kinds=[s['attributes']['langfuse.observation.type'] for s in subset]
            assert kinds.count('agent')==1 and kinds.count('tool')==1 and kinds.count('generation')>=1
            assert len([s for s in subset if not s['parent_id']])==1
        dest=BASE/'demo'
        dest.mkdir(exist_ok=True)
        (dest/'runs.json').write_text(json.dumps(turns,ensure_ascii=False,indent=2),'utf-8')
        (dest/'langfuse.jsonl').write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in spans),'utf-8')
        (dest/'tools.jsonl').write_bytes((STORE/'tools.jsonl').read_bytes())
        if (BASE/'index.html').exists(): render(BASE)
        print(len(turns),'запросов,',len(spans),'событий Langfuse')
if __name__=='__main__':run()
