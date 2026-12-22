"""Пользовательский интерфейс на 127.0.0.1. Запуск через python app.py."""
import argparse
import logging
import os
import re
import threading
import webbrowser
from uuid import uuid4

import httpx
from flask import Flask, jsonify, request, send_from_directory, abort, Response
from waitress import serve

from agent import CourseAgent
from models import MODEL, LABEL, URL
from library import DOCS, TOPICS, DATA, SOURCES
from tools_course import BANK
from tools_course import BASE
from demo import read_demo


def create_app(agent):
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["127.0.0.1", "localhost"])

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        return response

    def session():
        sid = request.cookies.get("ibym_exam_session", "")
        return sid if re.fullmatch("[0-9a-f]{32}", sid) else uuid4().hex

    def result(data, sid):
        response = jsonify(data)
        response.set_cookie("ibym_exam_session", sid, httponly=True, samesite="Strict", max_age=86400*30)
        return response

    @app.get("/")
    def home():
        return send_from_directory(BASE, "index.html")

    @app.get("/api/history")
    def history():
        sid = session()
        ready = False
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                models = client.get(URL+"/models").json()["data"]
                ready = any(m["id"] == MODEL for m in models)
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        return result(dict(turns=agent.history(sid), ready=ready, model=LABEL, identifier=MODEL, topics=TOPICS, files=SOURCES, fragments=len(DATA), bank=len(BANK),
                           live=os.getenv("IBYM_LIVE_TRACING")=="1"), sid)

    @app.get("/api/slide/<key>")
    def slide(key):
        from cards import card
        d = DOCS.get(key)
        if not d:
            abort(404)
        return Response(card(d), mimetype="image/svg+xml")

    @app.get("/api/demo")
    def demo():
        return jsonify(read_demo(BASE))

    @app.post("/api/new")
    def new():
        if not request.is_json:
            return jsonify(error="Ожидается JSON"), 415
        return result({"turns":[]}, uuid4().hex)

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("question"), str):
            return jsonify(error="Введите вопрос."), 400
        sid = session()
        try:
            return result(agent.ask(data["question"], sid, data.get("token")), sid)
        except httpx.HTTPError:
            return jsonify(error="Модель недоступна. Проверьте IBYM_BASE_URL и IBYM_MODEL. Без модели можно посмотреть пример диалога."), 503
        except (RuntimeError, ValueError) as err:
            return jsonify(error=str(err)[:160]), 400
        except Exception:
            app.logger.exception("Ошибка при обработке запроса")
            return jsonify(error="Не удалось обработать запрос. Проверьте консоль сервера."), 500

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--port", type=int, default=8779)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    app = create_app(CourseAgent())
    url = f"http://127.0.0.1:{args.port}/"
    print(url, flush=True)
    if args.open:
        threading.Timer(1, webbrowser.open, args=[url]).start()
    serve(app, host=os.getenv("IBYM_BIND","127.0.0.1"), port=args.port, threads=4)
