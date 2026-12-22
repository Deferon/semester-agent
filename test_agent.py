"""Независимые от LLM тесты. Внешние запросы не нужны."""
import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from collections import Counter

TEMP=tempfile.TemporaryDirectory()
os.environ.update(IBYM_DATA=TEMP.name,IBYM_DENSE='0',IBYM_LIVE_TRACING='0')
from agent import CourseAgent, resolve
from app import create_app
from tools_course import *
from evaluate import evaluate

def backend(messages,tools=False,limit=300):
    text=messages[-1]['content'].split('Последнее сообщение ученика: ')[-1].removesuffix(' /no_think')
    name={'Мой результат':'review_progress','А':'check_answer','Б':'check_answer','В':'check_answer',
          'Найди RAG':'search_materials','Что такое MCP?':'explain_topic','пересказ':'check_answer'}.get(text,'make_quiz')
    return {'text':'1' if limit==24 else 'По слайду [1].','finish':'stop','usage':{},
            'calls':[{'name':name,'arguments':'{"topic":"RAG"}'}] if tools else []}

class CourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent=CourseAgent(backend=backend)
        cls.web=create_app(cls.agent).test_client()
    def test_questions(self):
        self.assertEqual(len(BANK),37)
        self.assertEqual(set(x['topic'] for x in BANK.values()),set(TOPICS))
        self.assertEqual(len(set(x['title'] for x in BANK.values())),37)
        for q in BANK.values():
            self.assertEqual(len(set(q['choices'])),3)
            doc=DOCS[q['page']]
            self.assertTrue(doc['page'])
            self.assertTrue(doc['text'].strip())
    def test_source_accuracy(self):
        m=evaluate(False)['metrics']
        self.assertGreaterEqual(m['hits@4'],23)
        self.assertEqual(search('как испечь яблочный пирог из антоновки'),[])
        self.assertCountEqual([x['id'] for x in search('Чем гибридный поиск отличается от реранжирования в RAG?',4)][:2],['L4P13','L4P15'])
    def test_lecture_scope(self):
        for topic in TOPICS:
            s=initial()
            card=make_quiz(s,'Дай 3 вопроса из банка по теме '+str(topic),'',None)['card']
            self.assertEqual(card['topic'],TOPICS[topic])
            self.assertEqual(card['size'],3)
        self.assertFalse('card' in make_quiz(initial(),'тест по теме 10','',None))
        self.assertFalse(search_materials(initial(),'Что в лекции 9?','LLM',None)['sources'])
    def test_all_topics(self):
        s=initial()
        make_quiz(s,'смешанный тест из 8 вопросов из банка','',None)
        self.assertEqual(len({BANK[x]['topic'] for x in [s['pending']['id']]+s['queue']}),8)
    def test_quiz(self):
        s=initial()
        for key in BANK:
            s.update(queue=[key],size=1,number=0)
            card=make_quiz(s,'Следующий вопрос','',None)['card']
            self.assertFalse({'note','right','id','order'} & card.keys())
            self.assertTrue(check_answer(s,LETTERS[s['pending']['order'].index(0)],'',None)['grade']['ok'])
        self.assertEqual(stats(s)['correct'],37)
    def test_memory_and_retry(self):
        ask=lambda q,k=None:self.agent.ask(q,'test',k)
        ask('Что такое MCP?')
        r=ask('Дай 2 вопроса из банка по этой теме')
        self.assertEqual(r['active']['topic'],'MCP')
        key=r['active']['token']
        self.assertEqual(self.agent.history('other'),[])
        self.assertNotIn('grade',self.agent.ask('А','other')['steps'][0]['result'])
        checked=ask('Пропустить',key)
        missed=checked['stats']['missed']
        self.assertEqual(len(missed),1)
        with self.assertRaises(ValueError):ask('А',key)
        self.assertEqual(ask('Следующий вопрос')['active']['number'],2)
        ask('Мой ответ — с помощью инструмента MCP')
        retry=ask('Повторить ошибки')
        self.assertEqual(retry['active']['skill'],missed[0])
        self.assertEqual(ask('Мой ответ — с помощью инструмента MCP')['stats']['missed'],[])
        self.assertEqual(ask('Мой результат')['stats']['correct'],2)
    def test_http(self):
        with patch('app.httpx.Client') as client:
            client.return_value.__enter__.return_value.get.return_value.json.return_value={'data':[]}
            self.web.get('/api/history')
        for q in ('', 'x'*901):
            self.assertEqual(self.web.post('/api/chat',json={'question':q}).status_code,400)
        self.assertEqual(self.web.post('/api/new').status_code,415)
        self.assertEqual(self.web.get('/api/slide/no_id').status_code,404)
        self.assertEqual(self.web.get('/api/slide/L4P13').mimetype,'image/svg+xml')
        large=self.web.get('/api/slide/L4P13?view=large')
        self.assertIn('Гибридный поиск',large.data.decode('utf-8'))
        self.assertEqual(self.web.get('/questions.txt').status_code,404)
        a=self.web.post('/api/chat',json={'question':'Найди RAG'}).get_json()
        self.assertTrue(a['steps'][0]['result']['sources'])
        self.assertEqual(self.web.post('/api/new',json={}).get_json()['turns'],[])
    def test_smalltalk_never_grades(self):
        for active in (False,True):
            s=initial()
            if active:make_quiz(s,'Вопрос из банка по теме 1','',None)
            before=json.dumps(s,ensure_ascii=False)
            for q in ('как готовить пельмени','почему кефир белый?', 'курица или яйцо'):
                for calls in ([],[{'name':'check_answer','arguments':'{}'}],[{'name':'make_quiz','arguments':'{"topic":"LLM"}'}]):
                    name,args,route=resolve(q,s,{'calls':calls})
                    self.assertEqual(name,'explain_topic')
                    reply=REGISTRY[name](s,q,args.get('topic',''),None)
                    self.assertFalse(reply['sources'])
                    self.assertEqual(json.dumps(s,ensure_ascii=False),before)
            self.assertEqual(resolve('Мой ответ — часть слова',s,{'calls':[]})[0],'check_answer')

    def test_quiz_without_active_card(self):
        incorrect={'calls':[{'name':'check_answer','arguments':'{}'}]}
        name,_,route=resolve('Проверь меня по RAG, задай один вопрос',initial(),incorrect)
        self.assertEqual((name,route),('make_quiz','правило приложения'))
        card=make_quiz(initial(),'Дай тест из одного вопроса из банка по гибридному поиску в RAG','',None)['card']
        self.assertEqual(card['size'],1)

    def test_trust(self):
        response={'calls':[{'name':'bad_tool','arguments':'oops'}]}
        self.assertEqual(resolve('Найди слайды',initial(),response)[0],'search_materials')
        self.assertEqual(resolve('В',initial(),response)[0],'check_answer')
        self.assertEqual([only_letter(x) for x in ('А','Мой ответ Б.','C','3')],[0,1,2,2])



class DynamicTests(unittest.TestCase):
    def setUp(self):
        self.counter=0
        self.template=dict(skill='Выбор температуры',
            quote='При значении 0 выбирается наиболее вероятное продолжение',
            question='Нужно получить максимально предсказуемое продолжение. Какую температуру выбрать?',
            correct='Установить 0',wrong1='Задать 1',wrong2='Выбрать больше 1',
            explanation='Нулевая температура делает генерацию максимально предсказуемой.')
        self.data=initial()
        self.req='Сгенерируй тест из 2 новых вопросов по лекции 1, слайд 23'

    def generate(self,msgs,tools,limit,*,label,**options):
        request=json.loads(msgs[-1]['content'].removesuffix(' /no_think'))
        if label=='Создание вопроса':
            self.counter+=1
            self.assertIn(self.template['quote'],request['material'])
            row=self.template.copy()
            if self.counter>1:
                row['question']='Писатель просит разные идеи сюжета и допускает риск выдумок. Какая настройка ему подойдёт?'
                row.update(correct='Выбрать больше 1',wrong2='Установить 0',quote='возможны более разнообразные формулировки и неожиданные идеи')
            return {'text':json.dumps(row,ensure_ascii=False)}
        self.assertEqual(label,'Проверка по источнику')
        self.assertNotIn('correct',request)
        target='Установить 0' if self.counter==1 else 'Выбрать больше 1'
        return {'text':next(k for k,v in request['варианты'].items() if v==target)}

    def test_on_demand(self):
        card=make_quiz(self.data,self.req,'',self.generate)['card']
        self.assertEqual((self.counter,card['size'],card['number']),(1,2,1))
        self.assertTrue(card['generated'])
        self.assertTrue({'evidence','order','correct','note','id'}.isdisjoint(card))
        self.assertNotIn(self.template['quote'],json.dumps(card,ensure_ascii=False))
        self.assertNotIn(card['title'],[q['title'] for q in BANK.values()])
        self.assertNotIn('choices',self.data['queue'][0])
        copy=json.loads(json.dumps(self.data))
        marked=check_answer(copy,'Пропустить','',None)
        self.assertEqual(marked['grade']['evidence'],self.template['quote'])
        card2=make_quiz(copy,'Следующий вопрос','',self.generate)['card']
        self.assertEqual((self.counter,card2['number']),(2,2))
        self.assertNotEqual(card['title'],card2['title'])
        grade=check_answer(copy,'Выбрать больше 1','',None)['grade']
        self.assertTrue(grade['ok'])
        self.assertEqual(stats(copy)['missed'],[self.template['skill']])
        again=make_quiz(copy,'Повторить ошибки','',None)['card']
        self.assertEqual(again['title'],card['title'])
        self.assertTrue(again['repeated'])
        self.assertTrue(check_answer(copy,'Установить 0','',None)['grade']['ok'])
        self.assertEqual(stats(copy)['missed'],[])

    def test_replace(self):
        first=make_quiz(self.data,self.req,'',self.generate)['card']
        other=make_quiz(self.data,'Замени текущий вопрос','',self.generate)['card']
        self.assertNotEqual(first['token'],other['token'])
        self.assertNotEqual(first['title'],other['title'])
        self.assertEqual((other['number'],other['size'],stats(self.data)['total']),(1,2,0))

    def test_invalid_question_cannot_overwrite_an_active_test(self):
        make_quiz(self.data,self.req,'',self.generate)
        before=json.dumps(self.data)
        def broken(*args,**kwargs):return {'text':'{}'}
        self.assertTrue(make_quiz(self.data,self.req,'',broken)['retry'])
        self.assertEqual(before,json.dumps(self.data))
        self.assertFalse('card' in make_quiz(self.data,'Сгенерируй вопрос про пельмени','LLM',None))
        self.assertEqual(before,json.dumps(self.data))

    def test_validate(self):
        from question_generation import read_candidate
        doc=DOCS['L1P23']
        for tweak in [dict(quote='Цитата, которой в тексте нет'),dict(wrong1=self.template['correct']),dict(question='Почему?'),dict(question='Какая настройка diretamente влияет на результат?')]:
            self.assertIsNone(read_candidate(json.dumps(dict(self.template,**tweak)),doc,[]))
        self.assertIsNone(read_candidate(json.dumps(self.template),doc,[self.template['question']]))
        def mismatch(msgs,tools,limit,*,label,**kw):
            return {'text':json.dumps(self.template) if label=='Создание вопроса' else 'X'}
        self.assertNotIn('card',make_quiz(self.data,self.req,'',mismatch))
        self.assertEqual(self.data,initial())

    def test_scope_and_mixed(self):
        tasks=plan(self.data,'Сгенерируй смешанный тест из 8 вопросов по всем темам','',8)
        self.assertEqual(set(TOPICS),{x['topic'] for x in tasks})
        self.assertFalse(plan(self.data,'Сгенерируй вопрос по лекции 10','',1))
        self.assertFalse(plan(self.data,'Сгенерируй вопрос по лекции 04, страница 99','',1))
        self.assertEqual(plan(self.data,'Сгенерируй вопрос по 4-й лекции со слайда 15','',1)[0]['pool'],['L4P15'])

if __name__=='__main__':unittest.main()
