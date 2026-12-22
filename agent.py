"""Локальный агент. Модель выбирает функции, приложение проверяет и исполняет их."""
import json
import logging
import re
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import Lock
from uuid import uuid4

import httpx
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from models import LABEL, PROMPT, messages, call
from tools_course import REGISTRY, TOPICS, initial, stats, only_letter, compose_card, norm, subject

STORE = Path(os.getenv("IBYM_DATA") or (Path(os.getenv("LOCALAPPDATA", Path.home())) / "NetologyIBYM" / "semester-public"))
logger = logging.getLogger("ibym")
file_lock = Lock()


def append_json(path, row):
    with file_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


class FileSpans(SpanExporter):
    """Получает настоящие OpenTelemetry-спаны Langfuse без сетевого экспорта."""
    def export(self, spans):
        for span in spans:
            append_json(STORE / "langfuse.jsonl", json.loads(span.to_json()))
        return SpanExportResult.SUCCESS


def make_tracer():
    provider = TracerProvider()
    if os.getenv("IBYM_LIVE_TRACING") == "1":
        return Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
                        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                        base_url=os.environ["LANGFUSE_BASE_URL"],
                        tracer_provider=provider)
    # SDK требует непустые идентификаторы даже при файловом экспорте.
    return Langfuse(public_key="pk-lf-offline", secret_key="offline",
                    base_url="http://127.0.0.1:3000", tracer_provider=provider,
                    span_exporter=FileSpans())



def resolve(question, state, response):
    """Только разрешённые вызовы. Команды активной карточки однозначны."""
    fn = (response.get('calls') or [{}])[0]
    proposed = fn.get('name')
    name = proposed
    try:
        args = fn.get('arguments') or {}
        if isinstance(args, str):
            args = json.loads(args)
    except ValueError:
        args = {}
    term = args.get('topic') if isinstance(args, dict) else None
    low = question.lower().rstrip('.!? ')
    low = norm(low)
    explicit = re.match(r'^(?:мой ответ|отвечаю|проверь мой ответ|выбираю|мой вариант)\s*[:—-]?\s+\S',low)
    if only_letter(question) is not None or low in ('пропустить','пропусти','пропускаю','сдаюсь','не знаю','покажи ответ') or explicit:
        name = 'check_answer'
    elif low in ('следующий вопрос','повторить ошибки','дальше','замени вопрос','замени текущий вопрос') or re.search(
            r'\b(?:сгенерируй|создай|придумай|составь|задай|дай|сделай|подготовь)\b.{0,65}\b(?:вопрос\w*|тест\w*|задани\w*|викторин\w*)\b|^(?:новый|другой|еще один) вопрос\b',low):
        name = 'make_quiz'
    elif name == 'check_answer':
        if any(v in low for v in ('проверь меня','протестируй','тест из','задай вопрос','опроси меня')):
            name = 'make_quiz'
        else:
            # Обычный чат не является отправкой ответа, даже если LLM так решила.
            name = 'explain_topic'
            term = None
    elif low in ('мой результат','мои ошибки','итоги'):
        name = 'review_progress'
    elif name not in REGISTRY:
        if any(s in low for s in ('тест','задай','проверь меня')):
            name = 'make_quiz'
        elif 'результат' in low or 'что повторить' in low:
            name = 'review_progress'
        elif 'найд' in low or 'где ' in low:
            name = 'search_materials'
        else:
            name = 'explain_topic'
    if name == 'make_quiz' and not any(w in low for w in (
            'вопрос','задач','задани','опрос','тест','экзамен','проверь','проверим','проверку','потрен','продолж','трениров','ошиб','дальше','следующ','поспраш','погоняй','викторин')):
        name,term='explain_topic',None
    args = {'topic':term[:120]} if name in ('make_quiz','search_materials','explain_topic') and isinstance(term,str) else {}
    return name, args, 'модель' if name == proposed else 'правило приложения'


class CourseAgent:
    def __init__(self, backend=call, data=STORE, tracer=None):
        self.backend = backend
        self.tracer = tracer or make_tracer()
        self.data = Path(data)
        self.data.mkdir(parents=True,exist_ok=True)
        self.db = self.data/'exam.sqlite'
        self.lock = Lock()
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(session TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS turns(session TEXT, data TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS turn_sessions ON turns(session);
            """)

    def history(self, sid, limit=30):
        with closing(sqlite3.connect(self.db)) as db:
            rows = db.execute("SELECT data FROM turns WHERE session=? ORDER BY rowid DESC LIMIT ?",(sid,limit)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def ask(self, question, session, token=None):
        question = question.strip()
        if not 1 <= len(question) <= 900:
            raise ValueError('Введите от 1 до 900 символов.')
        with self.lock, closing(sqlite3.connect(self.db)) as db:
            row = db.execute('SELECT data FROM sessions WHERE session=?',(session,)).fetchone()
            state = json.loads(row[0]) if row else initial()
            if token is not None and (not state['pending'] or token != state['pending']['token']):
                raise ValueError('Этот вопрос уже закрыт. Обновите страницу для синхронизации.')
            try:
                result = self._run(question,state,self.history(session,4))
                with db:
                    db.execute('INSERT OR REPLACE INTO sessions VALUES(?,?)',(session,json.dumps(state,ensure_ascii=False)))
                    db.execute('INSERT INTO turns VALUES(?,?)',(session,json.dumps(result,ensure_ascii=False)))
                return result
            finally:
                self.tracer.flush()

    def _run(self,question,state,history):
        start = time.perf_counter()
        observe = self.tracer.start_as_current_observation
        timings = []
        def generate(msgs, tools=False, limit=310, *, label=None, **options):
            label = label or ('Выбор инструмента' if tools else 'Ответ по материалам' if limit>24 else 'Проверка смысла')
            before = time.perf_counter()
            with observe(name=label,as_type='generation',model=LABEL,input=msgs) as g:
                res = self.backend(msgs,tools,limit,**options)
                usage = res.get('usage',{})
                g.update(output=res['calls'] or res['text'],usage_details={
                    'input':usage.get('prompt_tokens',0),'output':usage.get('completion_tokens',0)})
            timings.append(dict(name=label,ms=round(1000*(time.perf_counter()-before))))
            return res

        with observe(name='Подготовка к экзамену',as_type='agent',input=question) as root:
            trace = self.tracer.get_current_trace_id()
            card = compose_card(state)
            info = {'тема':TOPICS.get(state['topic']),'понятие':state['focus'],
                    'активный вопрос':card['title'] if card else None,
                    'история':[(x['question'][:95],x['steps'][0]['name']) for x in history]}
            ctx = json.dumps(info,ensure_ascii=False)+'\nПоследнее сообщение ученика: '+question
            response = generate(messages(PROMPT,ctx),True,115)
            name,args,route = resolve(question,state,response)
            before = time.perf_counter()
            with observe(name=name,as_type='tool',input=dict(question=question,**args)) as tool:
                out = REGISTRY[name](state,question,args.get('topic',''),generate)
                tool.update(output=out)
            step = dict(name=name,args=args,route=route,result=out,ms=round(1000*(time.perf_counter()-before),2))
            append_json(self.data/'tools.jsonl',dict(trace=trace,question=question,**step))
            logger.info('trace=%s tool=%s args=%s',trace,name,args)
            result = dict(question=question,answer=out['answer'],steps=[step],trace=trace,model=LABEL,
                memory=len(history),stats=stats(state),active=compose_card(state),timings=timings,
                ms=round(1000*(time.perf_counter()-start)))
            root.update(output=out['answer'],metadata={'tool':name,'route':route})
        return result
