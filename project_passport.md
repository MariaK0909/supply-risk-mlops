# Паспорт проекта — Supply Risk Predictor

**Дисциплина:** «Жизненный цикл ML и LLM моделей»  
**Тема:** прогнозирование риска дефицита товарных запасов в FMCG и демонстрация жизненного цикла ML-модели.  
**Вариант В:** небольшая локальная ML-модель (scikit-learn).  
**Версия проекта:** учебный выпуск 1.0.  
**Репозиторий:** [MariaK0909/supply-risk-mlops](https://github.com/MariaK0909/supply-risk-mlops).  
**Проверяемое состояние кода и README:** commit [575e32d](https://github.com/MariaK0909/supply-risk-mlops/commit/575e32d) до добавления данного паспорта; исторический запуск Airflow — commit `21c7b16667262cd171ea2534cd4620c737dfc295`.  
**Дата фиксации результатов:** 20.12.2026.

## 1. Задача и пользователь

Пользователь — специалист Supply Planning / S&OP. По пяти числовым признакам (текущий запас, суточный спрос, объём запланированного поступления, срок до поступления, страховой запас) модель определяет риск неудовлетворённого спроса в горизонте 14 дней: 1 — STOCKOUT_RISK, 0 — NO_STOCKOUT_RISK. Результат предназначен для приоритизации проверки SKU планировщиком, а не для автоматического формирования заказов.

Все данные синтетические. Использование корпоративных данных, платных API, LLM, GPU или облачной инфраструктуры не требуется.

## 2. Версии, данные и происхождение модели

| Компонент | Версия / конфигурация |
|---|---|
| Окружение | Windows, Python 3.11.4; scikit-learn 1.9.1, MLflow 3.18.1, pytest 9.2.0; полный состав — [requirements.txt](requirements.txt) и [Windows lock](requirements-lock-windows.txt) |
| Контейнеры и оркестрация | Python 3.11.4-slim для API, Docker 29.10.1, Compose 5.8.1, Airflow 2.10.5 (Python 3.11) |
| Данные | [train_v1.csv](data/train_v1.csv), 2 000 строк, seed 42; стратифицированное разбиение 1 600 / 400 |
| Eval | [eval_v1.csv](eval/eval_v1.csv), версия v1: 10 обычных, 6 пограничных, 4 невалидных случая |
| baseline_v1 | Признаки v1: пять исходных полей, StandardScaler + LogisticRegression (max_iter=1000, random_state=42) |
| candidate_v2 | Признаки v2: исходные поля и производные признаки покрытия, разрыва покрытия, прогнозного остатка на 14 дней и покрытия поступлением; DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=42) |
| degraded_v3 | DummyClassifier, стратегия constant, всегда класс 0; намеренно ухудшенная модель для проверки блокировки |

Подготовка и обучение: [generate_data.py](pipeline/generate_data.py), [features.py](pipeline/features.py), [train.py](pipeline/train.py). Модель для автономного Docker-выпуска: [candidate_v2.joblib](models/candidate_v2.joblib).

К каждому MLflow run привязаны параметры, метрики, версии окружения, Git commit, версии/хеши данных и eval, версия признаков, артефакты оценки и обученная модель. Настройки публикации отражены в release-метаданных. Номера зарегистрированных версий относятся к конкретному экземпляру MLflow.

## 3. Оценка качества и Quality Gate

Главная метрика — F1 (баланс precision и recall); recall важен для уменьшения числа пропущенных дефицитов. На фиксированном eval метрики классификации рассчитаны на 16 валидных случаях; четыре невалидных проверяются отдельно.

| Модель | F1 на validation (400 строк) | Accuracy на eval | F1 на eval | Recall на eval | Invalid pass rate | Gate |
|---|---:|---:|---:|---:|---:|---|
| baseline_v1 | 0.8689 | 0.8750 | 0.8750 | 1.0000 | 1.0000 | PASS |
| candidate_v2 | 0.9694 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| degraded_v3 | — | 0.5625 | 0.0000 | 0.0000 | 1.0000 | FAIL |

Порог выпуска зафиксирован в [quality_gate.json](eval/quality_gate.json): F1 ≥ 0.80, recall ≥ 0.80, invalid_pass_rate ≥ 1.00, eval_version = v1. Порог является учебным минимальным критерием, а не валидированной коммерческой целью.

Два разобранных ошибочных случая baseline:

- **E03:** запас 1 800 шт., спрос 100 шт./день, поступление вне горизонта, покрытие 18 дней. Эталон 0; baseline = 1 (ложный риск), candidate = 0.
- **E12:** запас 1 500 шт., спрос 100 шт./день, поступление вне горизонта, покрытие 15 дней. Эталон 0; baseline = 1, candidate = 0.

В обоих примерах покрытие больше 14 дней. Candidate устраняет ошибки; при этом вклад алгоритма и новых признаков не разделён экспериментально. Degraded_v3 пропускает все 7 положительных случаев из 16 валидных, поэтому выпуск блокируется.

Подтверждения: [validation](artifacts/validation_metrics.csv), [baseline eval](artifacts/baseline_v1_eval_details.csv), [candidate eval](artifacts/candidate_v2_eval_details.csv), [gate candidate](artifacts/candidate_v2_gate_report.json), [gate degraded](artifacts/degraded_v3_gate_report.json).

## 4. MLflow, pipeline и Airflow

**Experiment:** Supply Risk Predictor. **Registered model:** SupplyRiskClassifier.

| Среда и выпуск | previous (baseline) | champion (candidate) | Run ID кандидата |
|---|---:|---:|---|
| Windows MLflow, оригинальный выпуск API (порт 5000) | 3 | 4 | `3b59893acdde443ba773d3f56ed376d8` |
| Docker MLflow, финальный повтор Airflow (порт 5001) | 3 | 4 | `5f28874ce09d4e289a9d9eaaa924dc24` |

Это два независимых реестра. Нумерация независима: совпадение номеров 3 и 4 не означает один выпуск или один run. Для Windows baseline run ID: `f0be8d84cef8433f964368737a0c7606`; для финального Airflow baseline run ID: `e507bc67212142069d9cca9ee36c3b1a`.

Связь модели с runs: [Windows release](artifacts/release.json), [Windows runs](artifacts/mlflow_runs.json), [Airflow release](artifacts/airflow_release_final.json), [Airflow runs](artifacts/airflow_mlflow_runs_final.json).

**Pipeline:** подготовка данных → обучение → eval → quality gate → MLflow Tracking → публикация в Registry. Локальный запуск: `python -m pipeline.run_pipeline --scenario normal`; негативный тест с `--scenario degraded` возвращает exit code 1 и не публикует модель.

**DAG:** [supply_risk_ml_pipeline](dags/supply_risk_dag.py), ручной запуск, один активный run, SequentialExecutor. Изолированная среда: [compose.airflow.yml](compose.airflow.yml), [Dockerfile.airflow](Dockerfile.airflow).

| Сценарий DAG | Выполнение | Состояние Registry после запуска |
|---|---|---|
| normal_v1 | Все шесть задач success | champion 2, previous 1 |
| degraded_v1 | prepare/train/evaluate success; validate failed; track/publish upstream_failed | champion 2, previous 1, всего 2 версии; release-файл не изменился |
| repeat_v1 | Все шесть задач success | champion 4, previous 3, всего 4 версии |

Подтверждения: [normal](artifacts/airflow_normal_success.png), [degraded](artifacts/airflow_degraded_blocked.png), [repeat](artifacts/airflow_repeat_success.png), [SHA-256 до/после блокировки](artifacts/airflow_release_hash_check.txt), [проверка Registry после блокировки](artifacts/airflow_registry_after_degraded.txt), [финальный Registry](artifacts/airflow_registry_final.png). Повтор создаёт новые связанные runs и зарегистрированные версии; рабочая папка изолирована от основного репозитория.

## 5. Сервис, контейнер, тесты и CI

- **FastAPI:** GET /health (готовность), GET /version (версия и run ID), POST /predict (класс, метка риска, версия модели, request_id). Некорректный ввод возвращает HTTP 422 без вызова модели. Swagger UI — /docs.
- **Docker:** образ `supply-risk-api:1.0`; автономный режим использует локальную модель и метаданные релиза. Smoke test (порт 8001) подтвердил /health, /version, /predict.
- **Тесты:** 18 пройдены (API, валидация ввода, правила Quality Gate). [Отчёт pytest](artifacts/pytest_report.xml) · [Docker smoke test](artifacts/docker_smoke_test.txt).
- **CI:** [GitHub Actions](.github/workflows/ci.yml), push / pull request в main или ручной запуск; установка и проверка зависимостей, pytest с проверками gate, JUnit, Docker build и smoke test. [Подтверждённый успешный запуск](https://github.com/MariaK0909/supply-risk-mlops/actions/runs/49134257114) · [Отчёт CI](artifacts/ci_summary.md). Публикации образа и автоматического деплоя нет; полный ML pipeline проверяется отдельно.

**Пример входа:** stock=300, daily_demand=100, inbound_qty=500, lead_time_days=10, safety_stock=300. Ожидаемый прогноз — 1 (STOCKOUT_RISK).

## 6. Мониторинг, реакция на сбой и rollback

Структурированные JSONL-логи включают timestamp, request_id, HTTP-статус, endpoint, latency, версию модели, run ID и прогноз при наличии. [Примеры запросов с версиями](artifacts/rollback_requests.jsonl).

| Показатель | Зафиксированный результат | Порог мониторинга |
|---|---:|---:|
| Все запросы / запросы прогноза | 13 / 5 | Минимум 30 запросов прогноза |
| Серверные ошибки | 0% | не более 1% |
| Невалидные запросы прогноза | 2 из 5 (40%) | не более 5% |
| Средняя latency успешного прогноза | 149.16 мс | — |
| P95 latency успешного прогноза | 368.59 мс | не более 500 мс |

[Отчёт мониторинга](artifacts/monitoring_report.json): WARNING из-за намеренно отправленных невалидных запросов и недостаточной выборки. Это операционные сигналы, не доказательство падения качества модели. При отклонении проверить источники входных данных, версию модели, ошибки и latency. После появления фактического исхода через 14 дней требуется связать его с прогнозом по внешнему соответствию request_id, SKU и периода, оценить F1/recall; при подтверждённом ухудшении сравнить запасную модель и принять решение об откате. Такая обратная связь пока не реализована.

**Фактически продемонстрированный rollback (Windows Registry):** 4 → 3 → 4. Зафиксировать champion → назначить ему версию previous → перезапустить API → проверить /health, /version, /predict → восстановить исходный champion → повторить проверку. На E03 версия 3 вернула 1, версия 4 после восстановления — 0. После каждого переключения сервис был работоспособен. [Отчёт отката](artifacts/rollback_report.md). В автономном Docker-режиме алиас не переключает упакованную модель: требуется соответствующий доверенный образ.

## 7. Ресурсы, безопасность и ограничения

- Нет платных API, подписок на модели или внешнего сервера; вычисления и хранение выполняются локально. Образ API ~1.39 ГБ на диске; контейнер ~276 МиБ RAM и 0.28% CPU при измерении. [Ресурсы Docker](artifacts/docker_resources.txt). Это точечные показатели, не нагрузочный тест.
- Вход — пять числовых полей с ограничениями типов и диапазонов. Пример риска: отрицательный запас возвращает 422. Реальных персональных/корпоративных данных нет; тела запросов не пишутся в структурированные логи. `.env` исключён из Git, [пример конфигурации](.env.example) не содержит действующих токенов. Порты опубликованы на localhost. Загружать только доверенные модельные артефакты.
- Eval мал и синтетический; F1 = 1.0 на нём не подтверждает промышленную надёжность. Модель упрощает реальную цепь поставок. Нет production-аутентификации, TLS, ограничений размера и частоты запросов, автоматического drift-мониторинга и сбора фактических меток. Airflow работает локально с SQLite и последовательными запусками.

## 8. Как проверить проект

Полные инструкции, команды запуска MLflow, Airflow и Docker, примеры API, откат и диагностика: [README.md](README.md).

После клонирования и подготовки окружения по README минимальные проверки (в корне проекта при активированной .venv):

```powershell
python -m pipeline.generate_data
python -m pipeline.train
python -m pipeline.evaluate
python -m pipeline.quality_gate --model candidate_v2
python -m pytest tests/ -v
```

Ожидается PASS и 18 успешных тестов. Для проверки блокировки выполнить degraded-сценарий из README; при использовании Airflow пройти normal → degraded → repeat и проверить неизменность Registry после отказа.

**Статус на 20.12.2026:** локальный pipeline, MLflow, API, Docker, CI, мониторинг, rollback и три сценария Airflow выполнены, подтверждения сохранены в репозитории. Финальная сквозная проверка из независимого чистого клона ещё не проведена; доступ преподавателя к репозиторию необходимо подтвердить перед сдачей.
