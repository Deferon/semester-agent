"""Лексический поиск по текстам курса. Локальные разреженные векторы TF-IDF и BM25."""
from collections import Counter
import json,math,re,unicodedata,os
from pathlib import Path
from dense import semantic
BASE=Path(__file__).resolve().parent
DATA=json.loads((BASE/'materials.json').read_text(encoding='utf-8'))
DOCS={x['id']:x for x in DATA}
TOPICS={1:'Основы LLM',2:'API и модели',3:'Мониторинг',4:'Поиск и RAG',5:'Агенты и LangGraph',6:'MCP',7:'Защита и оценка',8:'Low-code'}
SOURCES=len({x['source'] for x in DATA})
STOP=set("""а будет будут бы в во вопрос все выглядит где говорят давай дай делать для есть еще же зависит задает зачем значит и идет из изучить или использует источники к как какая какие какими каких каковы какого какой когда конспекте которого котором который кратко курса курсе курсу лекции лекция лекциях ли материалах материалы между меня мне можно моих мой на найди найти наш нашему наши нашим наших нужен нужна нужно нужны об обучение объяснение объясни объясните объяснишь описан определение определения от ответ отличается отличие отличия первую по подготовка подготовь подробнее пожалуйста покажи получить помоги понятие понять посмотреть почему поэтому пояснение поясни практикуме приведи приведите привести пример примере примером про проверяют происходит простое простой простыми простых проходили работает работу разбери разбирают разница разницу расписание расскажи рассказывается с сделать слайд слайдах слайды словами сравни странице так такое такой текст темам теме тему темы тест тоже тот у увидеть учебный учили чем что эти это этого этом этот эту""".split())
ALIASES={
 'раг':'rag','рэг':'rag','рагас':'ragas','мсп':'mcp','мср':'mcp','эмсипи':'mcp','ллм':'llm',
 'реранжирование':'реранкер','переранжирование':'реранкер','reranking':'реранкер','reranker':'реранкер',
 'лангграф':'langgraph','лангфьюз':'langfuse','лангфлоу':'langflow','лангчейн':'langchain',
 'инструменты':'tool','инструмент':'tool','tools':'tool','ресурс':'resource','ресурсы':'resource',
 'resources':'resource','промпт':'prompt','промпты':'prompt','prompts':'prompt','temperature':'температура',
 'middleware':'middleware','мидлварь':'middleware','мидлвар':'middleware','контекста':'контекст',
 'квантизация':'квант','квантизации':'квант','token':'токен','tokens':'токен','chunk':'чанк','chunks':'чанк',
 'agent':'агент','memory':'память','retrieval':'поиск','генерации':'генерация','tracing':'трассировка'}
KEYS={1:'токен|системн.*промпт|температур|основы llm|агент и llm|модел.*агент|введение',
      2:'квант|json|локальн|api|галлюцинац|контекстн.*окн|структурирован',
      3:'langfuse|langsmith|лангфью|трассир|мониторинг|версии промпт|версионир|стоимост|a/b',
      4:r'\brag(?:as)?\b|р[аэ]г|поиск|bm25|гибрид|реран|ранжир|rerank|эмбеддинг|вектор|чанк|faithfulness|exact match|qdrant|chroma|ретрив',
      5:r'langgraph|лангграф|граф|памят|middleware|мидлвар|interrupt|human.in.the.loop|разработка агент|состоян|tool.call|инструмент',
      6:r'mcp|мср|эмсипи|model context protocol|fastmcp|stdio|транспорт|ресурс',
      7:r'giskard|gepa|guard|dspy|безопасн|защит|персональн|pii|сканер|уязвим',
      8:r'langflow|лангфло|low.?code|no.?code|mistral|ai studio|визуальн'}
TAGS={'L1P5':'токен токенизация','L1P8':'агент llm отличие','L1P19':'системный промпт','L1P23':'температура',
      'L1P26':'langgraph граф состояний','L2P6':'rag галлюцинации','L2P7':'structured output json schema','L2P17':'квантизация',
      'L3P10':'трассировка langfuse','L3P11':'версии промптов','L4P6':'RAG генерация поиск','L4P13':'гибридный поиск BM25',
      'L4P15':'реранкер реранжирование cross encoder','L4P21':'RAGAS faithfulness','L5P27':'interrupt human in the loop',
      'L5P14':'краткосрочная память','L5P15':'долгосрочная память','L6P3':'MCP протокол','L6P14':'MCP prompt tool resource',
      'L6P19':'MCP инструменты ресурсы','L7P31':'PII защита guardrails','L7P20':'GEPA DSPy','L8P4':'low code Langflow'}
def norm(s):return unicodedata.normalize('NFKC',s).lower().replace('ё','е')
def tokens(s):
    out=[]
    for w in re.findall(r'[а-яa-z0-9_]+',norm(s)):
        if len(w)<2 or w in STOP or w.isnumeric():continue
        if re.match('реран|переранж|rerank',w):w='реранкер'
        elif w.startswith('инструмент'):w='tool'
        elif w.startswith('ресурс'):w='resource'
        elif w.startswith('промпт'):w='prompt'
        elif w.startswith('агент'):w='агент'
        elif w.startswith('квант'):w='квант'
        w=ALIASES.get(w,w)
        if re.fullmatch('[а-я]{5,}',w):
            w=re.sub('(иями|ами|ого|ему|ыми|ыми|ых|ий|ой|ая|ые|ов|ей|ом|ям|ах|ам|ем|ия|ие|ию|ии|ть|ую|ы|а|и|е|у|я|ь|ю)$','',w)
        out.append(w)
    return out
def subject(s):
    s=norm(s)
    n=re.search(r'(?:лекци[яию]|тема|теме|тему|раздел)\s*№?\s*0?([1-8])\b',s)
    if n:return int(n[1])
    for topic in (6,7,8,4,3,2,1,5):
        if re.search(KEYS[topic],s):return topic
    return None

COUNTS=[]
DF=Counter()
for doc in DATA:
    cnt=Counter(tokens(doc['text']+' '+TAGS.get(doc['id'],'')))
    COUNTS.append(cnt)
    DF.update(cnt.keys())
AVG=sum(c.total() for c in COUNTS)/len(DATA)
IDF={k:math.log(1+(len(DATA)-v+.5)/(v+.5)) for k,v in DF.items()}
def vec(cnt):return {k:IDF[k]*(1+math.log(v)) for k,v in cnt.items() if k in IDF}
def length(v):return math.sqrt(sum(x*x for x in v.values())) or 1
VECTORS=[vec(c) for c in COUNTS]
NORMS=[length(v) for v in VECTORS]
HEADS=[set(tokens(TAGS.get(x['id'],'')+' '+x['text'][:80])) for x in DATA]
def source(key):
    d=DOCS[key]
    title=Path(d['source']).stem
    if title=='Отчёт':title='Опыт · '+TOPICS[d['topic']]
    if d['kind']=='Расшифровка':title=title.split(' — ')[0]
    return dict(id=key,title=title,kind=d['kind'],loc=d['loc'],text=d['text'],topic=d['topic'],page=d['page'])
def search(query,topic=None,k=4,*,hybrid=None):
    if hybrid is None:hybrid=os.getenv('IBYM_DENSE')=='1'
    q=Counter(tokens(query))
    v=vec(q)
    if not v or len(v)*3<len(q):return []
    dense=semantic(query) if hybrid else {}
    if dense and max(dense.values())<.805:dense={}
    qnorm=length(v)
    ranking=[]
    for i,doc in enumerate(DATA):
        c=COUNTS[i]
        hits=c.keys() & q.keys()
        if not hits:continue
        bm=sum(IDF[t]*c[t]*2.2/(c[t]+1.2*(.25+.75*c.total()/AVG)) for t in hits)
        sim=sum(v[t]*VECTORS[i][t] for t in hits)/(qnorm*NORMS[i])
        weight={'Слайды':1.26,'Конспект':1.16,'Практикум':.87,'Расшифровка':.73,'Отчёт':.96}[doc['kind']]
        if topic and topic==doc['topic']:weight*=1.24
        if doc['kind']=='Отчёт' and re.search('эксперимент|опыт|результат|замер|проверили|отч[её]т',query,re.I):weight*=2.6
        if doc['kind']=='Слайды' and re.search('слайд|страниц|лекци',query,re.I):weight*=1.35
        score=weight*(bm+sim*14+sum(IDF[t]*1.3 for t in HEADS[i]&q.keys()))
        if doc['kind']=='Слайды' and doc['page'] in (1,2):score*=.36
        if doc['kind']=='Слайды' and doc['id'] in TAGS:
            tag=set(tokens(TAGS[doc['id']]))
            matching=tag & q.keys()
            if matching:
                score+=13*len(matching)/len(tag)+sum(min(IDF[t],6) for t in matching)
                if doc['id']=='L6P3' and set(q)=={'mcp'}:score+=20
                if 'реранкер' in matching:score+=16
        ranking.append((score,doc['id']))
    if dense:
        combined={key:score for score,key in ranking}
        peak=max(combined.values(),default=1)
        lo,hi=min(dense.values()),max(dense.values())
        for pos,(key,cosine) in enumerate(dense.items()):
            bonus=.36*(.4*10/(10+pos)+.6*(cosine-lo)/max(.03,hi-lo))
            if DOCS[key]['kind']=='Слайды':bonus*=1.18
            if DOCS[key]['topic']==topic:bonus*=1.15
            combined[key]=combined.get(key,0)+peak*bonus
        ranking=[(score,key) for key,score in combined.items()]
    top=[]
    pages=set()
    for score,key in sorted(ranking,reverse=True):
        doc=DOCS[key]
        if (doc['source'],doc['loc']) in pages:continue
        if top and score<top[0]['score']*.22:break
        top.append(dict(**source(key),score=round(score,3),cosine=dense.get(key)))
        pages.add((doc['source'],doc['loc']))
        if len(top)>=k:break
    return top
