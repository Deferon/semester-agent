"""Оценка первого попадания на заданных слайдах. Никаких запросов к LLM."""
import json
from library import BASE, DOCS, search, subject

TEST_SET = [
 ('Что такое токен у языковой модели?', 'L1P5'),
 ('Для чего нужен системный промпт?', 'L1P19'),
 ('Чем агент отличается от LLM?', 'L1P8'),
 ('Как температура влияет на ответ?', 'L1P23'),
 ('Где посмотреть пример JSON Schema?', 'L2P7'),
 ('Зачем нужна квантизация?', 'L2P17'),
 ('Как проследить вызовы через Langfuse?', 'L3P10'),
 ('Как хранят версии промптов?', 'L3P11'),
 ('Как работает гибридный поиск?', 'L4P13'),
 ('Что делает реранкер в RAG?', 'L4P15'),
 ('Как оценивают Faithfulness в RAGAS?', 'L4P21'),
 ('Как остановить граф через interrupt?', 'L5P27'),
 ('Краткосрочная память агента', 'L5P14'),
 ('Что такое MCP?', 'L6P3'),
 ('Сравни MCP tool и resource', 'L6P19'),
 ('Как защитить персональные данные PII?', 'L7P31'),
 ('Что делает GEPA?', 'L7P20'),
 ('Где найти введение в Langflow?', 'L8P4'),
 ('Как сделать ответы почти одинаковыми и убрать креативность?', 'L1P23'),
 ('Как заставить модель возвращать объект с обязательными полями?', 'L2P7'),
 ('Как посчитать стоимость с учётом входящих и исходящих токенов?', 'L3P5'),
 ('Как пересортировать уже найденные фрагменты с помощью CrossEncoder?', 'L4P15'),
 ('Как дождаться подтверждения от человека перед выполнением действия?', 'L5P27'),
 ('Как разрешить модели выполнять реальные действия через внешний сервер?', 'L6P15'),
 ('Как маскировать email и номера в сообщениях пользователя?', 'L7P31'),
 ('Зачем нужны структурированные данные для генерации слайдов и отчётов?', 'L8P20'),
]

def evaluate(hybrid=True):
    rows=[]
    for query,target in TEST_SET:
        assert target in DOCS
        ids=[d['id'] for d in search(query,subject(query),4,hybrid=hybrid)]
        rank=ids.index(target)+1 if target in ids else None
        rows.append(dict(question=query,expected=target,retrieved=ids,rank=rank))
    metrics={'hits@1':sum(r['rank']==1 for r in rows),'hits@4':sum(bool(r['rank']) for r in rows),
             'n':len(rows),'MRR@4':round(sum(1/r['rank'] for r in rows if r['rank'])/len(rows),4)}
    return dict(metrics=metrics,examples=rows)
if __name__=='__main__':
    data=evaluate(False)
    from dense import INDEX, semantic
    if INDEX.exists() and semantic('Поиск по тексту'):
        data['with_e5']=evaluate(True)
    (BASE/'demo').mkdir(exist_ok=True)
    (BASE/'demo/retrieval.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf-8')
    print(data['metrics'])
    for row in data['examples']:
        if row['rank']!=1:print(row)
