# translearn_vestnik

Перевод русских научных статей на английский по параллельному корпусу
«Вестника МГУ. Серия 17. Почвоведение» (21 пара «оригинал → опубликованный
перевод»).

| что | где |
|---|---|
| Система: выравнивание, глоссарий, TM, бриф, карточки, линтер | [`translearn/`](translearn/README.md) |
| Руководство по научному английскому с подсчётами | [`translearn/docs/style_guide.md`](translearn/docs/style_guide.md) |
| Процедура перевода статьи | [`translearn/docs/protocol.md`](translearn/docs/protocol.md) |
| Сводный глоссарий (корпус + ручные правки) | [`translearn/data/master_glossary.tsv`](translearn/data/master_glossary.tsv) |
| Результаты по статьям, папки по авторам | [`translearn/out/`](translearn/out/INDEX.md) |
| Журнал проекта | [`diary.md`](diary.md) |
| Правила работы агента | [`agents.md`](agents.md) |

Быстрый старт описан в [`translearn/README.md`](translearn/README.md).
PDF-оригиналы и обрезки рисунков в репозиторий не входят: они
восстанавливаются командами `pdf2md.py` и `src/figures.py`.
