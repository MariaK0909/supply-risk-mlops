# Риск дефицита товара на 14 дней

На складе 300 штук, в день уходит 100. Следующие 500 штук придут только через 10 дней. Запаса хватит на три дня. Даже если ускорить поставку, на две недели всё равно не хватит 600 штук. Для этого примера `POST /predict` возвращает `STOCKOUT_RISK`.

**Supply Risk Predictor** отмечает товары, по которым в ближайшие 14 дней возможен дефицит. Планировщик проверяет эти позиции и решает, стоит ли менять объём или дату поставки. Сервис возвращает только класс риска. Величину дефицита в примере выше я рассчитала отдельно.

Я сравнила логистическую регрессию и дерево решений. На 400 отложенных наблюдениях значение F1 выросло с 0,8689 до 0,9694. На отдельном наборе из 16 примеров обе модели нашли все семь дефицитов, но логистическая регрессия дала ещё две ложные тревоги. Для сервиса я выбрала дерево.

[Паспорт проекта](project_passport.md) · [Запуск в Docker](#запуск-в-docker) · [Обучение и тесты](#обучение-и-тесты) · [Сравнение моделей](#сравнение-моделей) · [Проверка в Airflow](#проверка-в-airflow)

## Подготовка

Команды рассчитаны на Windows PowerShell. Нужны Git, Python 3.11 и Docker Desktop с Compose. Я запускала проект на ноутбуке с 16 ГБ памяти, из них 6 ГБ выделила Docker для Airflow и MLflow. Компоненты можно запускать по очереди.

Это вариант В задания — локальная модель scikit-learn. Данные синтетические. Для работы достаточно CPU, ключи API не нужны.

Обучение можно запустить из терминала или через Airflow. После проверки качества пайплайн публикует модель в MLflow. При старте FastAPI загружает её из реестра или из файла внутри Docker. Каждый запрос попадает в журнал, по которому строится отчёт о работе сервиса.

```powershell
git clone https://github.com/MariaK0909/supply-risk-mlops.git
Set-Location supply-risk-mlops
git rev-parse --short HEAD
```

Все команды ниже выполняются из корня этой копии. Для проверки готовой модели достаточно Docker. Для повторного обучения нужен Python. Если планируете сделать и то и другое, сначала соберите образ. При обучении и публикации обновляются файлы модели и отчётов.

## Запуск в Docker

В образ входят [модель](models/candidate_v2.joblib) и [сведения о выпуске](artifacts/release.json). Отдельно запускать MLflow не требуется.

```powershell
docker build -t supply-risk-api:1.0 .
docker run --rm -d --name supply-risk-check -p 127.0.0.1:8001:8000 supply-risk-api:1.0
docker logs supply-risk-check
```

Дождитесь строки `Application startup complete` в выводе `docker logs supply-risk-check`. Если журнал пока пуст, повторите команду через несколько секунд. При первом запуске запрос к API может прийти раньше, чем загрузится модель.

Проверьте три маршрута. Для контейнера оставьте порт `8001`, для локального FastAPI укажите `8000`.

```powershell
$api = 'http://127.0.0.1:8001'
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/version"
$body = @{
    stock = 300
    daily_demand = 100
    inbound_qty = 500
    lead_time_days = 10
    safety_stock = 300
} | ConvertTo-Json
Invoke-RestMethod -Uri "$api/predict" -Method Post -ContentType 'application/json' -Body $body
```

`GET /health` показывает готовность сервиса, `GET /version` — загруженную модель, её версию и идентификатор запуска MLflow. В ответе `POST /predict` для сохранённой модели есть четыре поля. В примере заменён идентификатор запроса.

```json
{
  "prediction": 1,
  "risk": "STOCKOUT_RISK",
  "model_version": "4",
  "request_id": "example-request-id"
}
```

Класс 0 означает `NO_STOCKOUT_RISK`. Версия в ответе должна совпасть с версией из `/version`. При отрицательном остатке сервис должен вернуть HTTP 422 с указанием поля `stock`. Схема также отклоняет пропущенные и лишние поля, нулевой спрос, количества свыше 1 000 000 и срок поставки вне диапазона 1–365 дней. Следующие команды используют уже созданный `$body`.

```powershell
$bad = $body | ConvertFrom-Json
$bad.stock = -100
$bad | ConvertTo-Json -Compress | curl.exe -i -H "Content-Type: application/json" --data-binary "@-" "$api/predict"
```

[Результат проверки API](artifacts/docker_smoke_test.txt) · [Замер ресурсов](artifacts/docker_resources.txt)

```powershell
docker stats supply-risk-check --no-stream
docker stop supply-risk-check
```

## Обучение и тесты

Создайте окружение один раз. Зависимости перечислены в [requirements.txt](requirements.txt). Состав исходного окружения Windows сохранён [отдельно](requirements-lock-windows.txt).

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

В каждом новом терминале для Python откройте корень проекта и выполните `.\.venv\Scripts\Activate.ps1`. Для следующих шагов серверы не нужны.

```powershell
python -m pipeline.generate_data
python -m pipeline.train
python -m pipeline.evaluate
python -m pipeline.quality_gate --model baseline_v1
python -m pipeline.quality_gate --model candidate_v2
python -m pytest tests/ -v
```

В чистой копии [коммита 6d38930](https://github.com/MariaK0909/supply-risk-mlops/commit/6d38930) обе модели прошли проверку, все 18 тестов завершились успешно. При повторном обучении на Windows с Python 3.11.4 метрики совпали с результатами в таблице ниже. [Отчёт исходного прогона pytest](artifacts/pytest_report.xml).

### Сравнение моделей

[Генератор](pipeline/generate_data.py) создаёт [2 000 строк](data/train_v1.csv) с учётом неопределённости спроса и поставки. Из них 895 с дефицитом и 1 105 без него. При стратифицированном разбиении с seed 42 для обучения остаётся 1 600 строк, для валидации — 400.

[Базовая модель](pipeline/train.py) использует остаток, среднесуточный спрос, размер и срок поставки, страховой запас. Для дерева я добавила [расчётные признаки](pipeline/features.py), в том числе запас в днях и остаток на конец горизонта. Идентификатор `sku_id` в модель не передаётся. Алгоритм и состав признаков изменились одновременно, поэтому отдельно оценить вклад каждого изменения по этому сравнению нельзя.

| Модель | [F1 на валидации](artifacts/validation_metrics.csv) | F1 на eval v1 | Recall на eval v1 | Решение |
|---|---:|---:|---:|---|
| [baseline_v1](artifacts/baseline_v1_eval_metrics.json) | 0,8689 | 0,875 | 1,00 | Допущена |
| [candidate_v2](artifacts/candidate_v2_eval_metrics.json) | 0,9694 | 1,00 | 1,00 | Выбрана для API |
| [degraded_v3](artifacts/degraded_v3_gate_report.json) | — | 0 | 0 | Выпуск заблокирован |

В [eval v1](eval/eval_v1.csv) входят 10 обычных ситуаций, 6 пограничных и 4 ошибочных запроса. F1 и recall считаются на первых 16. Для остальных четырёх проверяется отказ при некорректном вводе.

В случаях E03 и E12 спрос одинаковый, 100 штук в день. Поступлений в ближайшие две недели нет. В E03 запас покрывает 18 дней, в E12 — 15. В обоих случаях товара хватит на весь горизонт. [Базовая модель](artifacts/baseline_v1_eval_details.csv) предупредила о дефиците в обоих примерах, [дерево](artifacts/candidate_v2_eval_details.csv) вернуло 0.

[Проверка перед выпуском](eval/quality_gate.json) требует F1 и recall не ниже 0,80 и корректной обработки всех четырёх ошибочных запросов на версии v1. F1 учитывает и пропуски, и ложные тревоги. Отдельный порог recall допускает не более одного пропуска из семи дефицитов. Модель `degraded_v3` всегда выдаёт 0 и пропускает все семь. На ней я проверила, что пайплайн останавливается до публикации.

## MLflow и локальный API

В первом терминале запустите [MLflow](http://127.0.0.1:5000) и оставьте его открытым.

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Во втором терминале с активированным окружением повторите обучение и опубликуйте модели.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python -m pipeline.run_pipeline --scenario normal
```

Сначала пайплайн готовит CSV и обучает модели. Затем сравнивает прогнозы с эталонами, считает метрики по 16 корректным примерам и проверяет пороги. Если проверка пройдена, он сохраняет [запуски](artifacts/mlflow_runs.json) в эксперименте `Supply Risk Predictor` и записывает [версии выпуска](artifacts/release.json) в файл. В реестре `SupplyRiskClassifier` алиас `champion` указывает на дерево, `previous` — на базовую модель. При повторе номера версий и ID запусков могут измениться.

Проверьте, что неудачное обучение не заменяет уже опубликованную версию.

```powershell
$before = (Get-FileHash artifacts/release.json).Hash
python -m pipeline.run_pipeline --scenario degraded
$LASTEXITCODE
$before -eq (Get-FileHash artifacts/release.json).Hash
```

Ожидаются код завершения `1` и результат сравнения `True`. В реестре должны остаться прежние версии. Теперь запустите API во втором терминале.

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

С настройками из [.env.example](.env.example) сервис при старте загружает `champion` из локального MLflow. Откройте [Swagger UI](http://127.0.0.1:8000/docs) или в третьем терминале повторите [запросы](#запуск-в-docker) с портом 8000.

## Журнал запросов и откат

После запросов к локальному API выполните в терминале с активированным окружением следующие команды.

```powershell
Get-Content logs/requests.jsonl -Tail 10
python -m pipeline.monitoring
```

По `request_id` можно найти [запись](artifacts/rollback_requests.jsonl) со временем, маршрутом, HTTP-статусом, длительностью, версией модели, `run_id` и прогнозом, если он был. Тело запроса в журнал не попадает.

В [сохранённом отчёте](artifacts/monitoring_report.json) статус `WARNING` возник после двух намеренно ошибочных запросов из пяти. Сначала стоит проверить формат входных данных. Сигналы для разбора — более 5% некорректных входов, более 1% серверных ошибок или p95 времени ответа выше 500 мс. Для оценки требуется хотя бы 30 запросов прогноза.

Чтобы измерить качество через 14 дней, понадобится сопоставить `request_id` с товаром и периодом во внешней системе, затем проверить фактический дефицит. Автоматического сбора этих данных пока нет. Если F1 или recall устойчиво ниже 0,80, стоит сравнить текущую и резервную модели на одних данных.

<details>
<summary>Команды для отката и восстановления модели</summary>

Эти команды меняют алиас только в локальном MLflow на порту 5000. Остановите API через Ctrl+C, оставьте MLflow включённым. В том же терминале API сохраните номер текущей версии и посмотрите, на какую версию указывает `previous`.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
$original = python -c "from mlflow import MlflowClient; print(MlflowClient().get_model_version_by_alias('SupplyRiskClassifier','champion').version)"
$previous = python -c "from mlflow import MlflowClient; print(MlflowClient().get_model_version_by_alias('SupplyRiskClassifier','previous').version)"
"champion=$original  previous=$previous"
```

Запишите оба номера. Если они различаются и соответствуют выбранным моделям, переключите `champion` и перезапустите сервис.

```powershell
python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('SupplyRiskClassifier','champion','$previous')"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Из другого терминала проверьте все три маршрута на порту 8000. Остановите API через Ctrl+C и в том же окне, где сохранили `$original`, восстановите исходную модель.

```powershell
python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('SupplyRiskClassifier','champion','$original')"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Повторите проверку. В [исходном опыте](artifacts/rollback_report.md) версия менялась с 4 на 3 и обратно. На E03 базовая модель вернула 1, после восстановления дерево вернуло 0. Автономный контейнер читает файл из образа. Для его отката нужен образ с предыдущей моделью.

</details>

## Проверка в Airflow

[Airflow](http://127.0.0.1:8090) работает с [отдельным MLflow](http://127.0.0.1:5001) через адрес `http://mlflow:5000` внутри Compose. Реестр Windows на порту 5000 при этом не меняется.

[В DAG](dags/supply_risk_dag.py) шесть задач. После `prepare_data`, `train_models` и `evaluate_models` задача `validate_quality_gate` решает, будут ли запущены `track_experiments` и `publish_models`. Airflow 2.10.5 использует SQLite и SequentialExecutor. Одновременно выполняется один запуск.

<details>
<summary>Сборка, настройка и команды для трёх запусков</summary>

### Первый запуск

Запустите Docker Desktop. В корне проекта соберите образ и создайте отдельную рабочую копию для DAG. Команду `git clone` здесь выполняют только один раз. Сравните два хеша коммитов, они должны совпасть.

```powershell
docker build -f Dockerfile.airflow -t supply-risk-airflow:1.0 .
git clone --no-hardlinks . airflow_workspace/repo
git rev-parse HEAD
git -C airflow_workspace/repo rev-parse HEAD
docker compose -f compose.airflow.yml config --quiet
docker compose -f compose.airflow.yml up -d
docker compose -f compose.airflow.yml ps
```

После инициализации проверьте состояние сервисов. Ожидается `OK` от MLflow и `healthy` для базы метаданных и планировщика Airflow. Локальные данные для входа в Airflow есть в журнале запуска. Не публикуйте этот журнал.

```powershell
curl.exe --max-time 20 http://127.0.0.1:5001/health
curl.exe --max-time 20 http://127.0.0.1:8090/health
```

### Три запуска одного DAG

Для каждого сценария дождитесь завершения предыдущего. Последнюю команду каждого блока можно повторять, пока статусы задач меняются. Если ID уже заняты, задайте новые имена и используйте их в командах проверки.

**1. Обучение и публикация.** Проверьте импорт графа и зависимости задач.

```powershell
$dag = 'supply_risk_ml_pipeline'
docker compose -f compose.airflow.yml exec airflow airflow dags list-import-errors
docker compose -f compose.airflow.yml exec airflow airflow tasks list $dag --tree
docker compose -f compose.airflow.yml exec airflow airflow dags unpause $dag
docker compose -f compose.airflow.yml exec airflow airflow dags trigger $dag --run-id normal_v1
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run $dag normal_v1
```

**2. Блокировка.** После шести успешных задач запишите версии `champion` и `previous` в MLflow на порту 5001. Сохраните хеш файла выпуска в том же окне PowerShell. Пример экранирования ниже рассчитан на Windows PowerShell 5.1. В интерфейсе Airflow можно указать конфигурацию `{"scenario":"degraded"}` без обратных слешей.

```powershell
$release = 'airflow_workspace/repo/artifacts/release.json'
$hash = (Get-FileHash $release).Hash
docker compose -f compose.airflow.yml exec airflow airflow dags trigger $dag --run-id degraded_v1 --conf '{\"scenario\":\"degraded\"}'
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run $dag degraded_v1
```

**3. Повтор.** После отказа `validate_quality_gate` проверьте, что сравнение хешей даёт `True`, а версии в реестре прежние. Затем запустите обычный сценарий ещё раз.

```powershell
$hash -eq (Get-FileHash $release).Hash
docker compose -f compose.airflow.yml exec airflow airflow dags trigger $dag --run-id repeat_v1
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run $dag repeat_v1
```

Остановить сервисы и сохранить тома с данными можно командой `docker compose -f compose.airflow.yml down`.

</details>

Результаты для [коммита 21c7b16](https://github.com/MariaK0909/supply-risk-mlops/commit/21c7b16667262cd171ea2534cd4620c737dfc295) приведены ниже. При запуске в другом реестре номера могут отличаться.

| Запуск | Что произошло | champion / previous |
|---|---|---|
| [normal_v1](artifacts/airflow_normal_run.txt) | Все шесть задач выполнены | 2 / 1 |
| [degraded_v1](artifacts/airflow_degraded_run.txt) | Проверка вернула ошибку, две следующие задачи получили `upstream_failed` | 2 / 1 |
| [repeat_v1](artifacts/airflow_repeat_run.txt) | Все шесть задач выполнены, созданы две новые версии | 4 / 3 |

[Отчёт проверки](artifacts/airflow_degraded_gate_report.json) · [Хеш до и после отказа](artifacts/airflow_release_hash_check.txt) · [Реестр после отказа](artifacts/airflow_registry_after_degraded.txt) · [Реестр после повтора](artifacts/airflow_registry_final.png)

## Что проверяет GitHub Actions

[Workflow](.github/workflows/ci.yml) запускается при push в `main` и для pull request в эту ветку. Для ручного запуска откройте [Actions](https://github.com/MariaK0909/supply-risk-mlops/actions), выберите **Supply Risk Predictor CI** и нажмите **Run workflow**.

1. В задаче `test` GitHub Actions проверяет зависимости и запускает pytest. Затем шаг **Evaluate candidate_v2 and run quality gate** заново генерирует данные, обучает модели и считает метрики на eval v1. Если кандидат не проходит проверку, задача завершается с ошибкой и сборка Docker пропускается.
2. Задача `docker` получает отдельную копию того же коммита. В образ попадают модель и файл выпуска из Git. После запуска контейнера проверяются готовность API, пример прогноза, совпадение версий и наличие `request_id`.

[Сохранённый запуск](https://github.com/MariaK0909/supply-risk-mlops/actions/runs/49134257114) и [отчёт CI](artifacts/ci_summary.md) относятся к версии до добавления отдельного шага оценки. Результат проверки кандидата смотрите в журнале шага **Evaluate candidate_v2 and run quality gate** для нужного коммита.

## Если что-то не запускается

| Симптом | Что проверить |
|---|---|
| PowerShell блокирует Activate.ps1 | Из корня проекта вызывайте `.\.venv\Scripts\python.exe` вместо `python` и `.\.venv\Scripts\mlflow.exe` вместо `mlflow`. |
| API не видит модель | Для локального API проверьте порт 5000 и алиас `champion` после `normal`. Для Docker проверьте наличие модели и `release.json` в папке сборки. |
| Порт занят | Проверьте `docker ps` и уже запущенные локальные сервисы. Если поменяли порт хоста, поменяйте и адрес запроса. |
| Airflow недоступен или DAG остаётся в очереди | Проверьте `docker compose -f compose.airflow.yml logs --tail 60 airflow`, статус планировщика, паузу DAG и ошибки импорта. |
| DAG запускает старый код | Сверьте хеши двух копий. Перед обновлением проверьте `git -C airflow_workspace/repo status --short` и сохраните результаты прежних запусков. |

<details>
<summary>Ошибка SQLite при создании базы в Docker</summary>

Если при первой настройке SQLite не может создать базу из-за прав на тома, остановите Compose, выполните команды для томов этого проекта и снова запустите сервисы.

```powershell
docker compose -f compose.airflow.yml down
docker compose -f compose.airflow.yml run --rm --no-deps --user root --entrypoint /bin/bash mlflow -c "chown -R airflow:root /opt/airflow/mlflow-data"
docker compose -f compose.airflow.yml run --rm --no-deps --user root --entrypoint /bin/bash airflow -c "chown -R airflow:root /opt/airflow/data"
docker compose -f compose.airflow.yml up -d
```

</details>

## Ограничения

На входе у модели одно значение суточного спроса и одна ожидаемая поставка. Она не учитывает сезонность и график нескольких поступлений. По результатам на синтетических данных нельзя оценить точность на реальном ассортименте.

API рассчитан на локальную работу. Авторизации, TLS и ограничения частоты запросов нет. Используйте доверенные файлы модели. Локальные настройки храните в `.env`, для репозитория оставьте только шаблон без секретов.
