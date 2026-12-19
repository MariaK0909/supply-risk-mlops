# Supply Risk Predictor — MLOps


Сквозной учебный проект по жизненному циклу ML-модели для **прогнозирования риска дефицита товара в планировании поставок FMCG**.

Проект демонстрирует обучение, оценку, версионирование, выпуск, обслуживание, мониторинг и откат небольшой модели, работающей на CPU. Это не промышленная система управления запасами.

## 1. Бизнес-задача

**Пользователь:** специалист по Supply Planning / S&OP.

**Цель:** выделить SKU для проверки, если текущий запас, ожидаемый суточный спрос и запланированное поступление указывают на риск неудовлетворённого спроса в ближайшие 14 дней.

Результат бинарный: `1 = STOCKOUT_RISK` (риск дефицита), `0 = NO_STOCKOUT_RISK` (нет риска). Планировщик использует его для приоритизации анализа и решений по поставкам, а не как автоматическое указание к закупке.

**Вариант В по заданию курса:** небольшая классическая ML-модель (scikit-learn). Данные синтетические; не нужны корпоративные данные, платные API, LLM, GPU или облачный сервер.

## 2. Архитектура и технологии

```mermaid
flowchart LR
    A[Подготовка данных] --> B[Обучение baseline и candidate]
    B --> C[Оценка на eval v1]
    C --> D{Quality gate}
    D -->|PASS| E[MLflow Tracking]
    E --> F[Model Registry / champion]
    D -->|FAIL| X[Блокировка выпуска]
    F --> G[FastAPI]
    G --> H[Структурированные логи]
    H --> I[Отчёт мониторинга]
    J[GitHub Actions] --> K[Тесты и Docker smoke test]
```

Airflow управляет шестью задачами от подготовки данных до публикации. Git и GitHub хранят код, датасеты, конфигурации и небольшие подтверждающие артефакты. MLflow сохраняет эксперименты и зарегистрированные модели. FastAPI обслуживает прогнозы, Docker обеспечивает автономный образ сервиса. GitHub Actions автоматизирует тесты и проверку Docker-образа.

Используются **два независимых экземпляра MLflow**:

| Среда | URL MLflow | Назначение |
|---|---|---|
| Windows / CLI | http://127.0.0.1:5000 | Первые эксперименты, API в режиме Registry и демонстрация отката |
| Docker Compose / Airflow | http://127.0.0.1:5001 | Изолированные эксперименты и выпуски через оркестратор |

Внутри Compose Airflow обращается к `http://mlflow:5000`. У обоих реестров собственные идентификаторы и нумерация версий. В автономном API-образе используется сохранённая в репозитории локальная модель и её release-метаданные, а не реестр Airflow.

## 3. Данные, признаки и модели

Генератор [pipeline/generate_data.py](pipeline/generate_data.py) создаёт [data/train_v1.csv](data/train_v1.csv) (2 000 синтетических строк, seed 42; 895 положительных и 1 105 отрицательных меток). Симуляция учитывает неопределённость спроса и поступления. Положительная метка означает возникновение неудовлетворённого спроса в течение 14 дней. Стратифицированное разбиение 80/20 даёт 1 600 обучающих и 400 валидационных строк.

| Входной признак | Смысл |
|---|---|
| `stock` | Текущий запас, шт. |
| `daily_demand` | Ожидаемый суточный спрос, шт./день |
| `inbound_qty` | Запланированное поступление, шт. |
| `lead_time_days` | Срок до поступления, дни |
| `safety_stock` | Страховой запас, шт. |

`sku_id` — идентификатор синтетической строки; при прогнозировании не используется.

| Модель | Признаки | Алгоритм |
|---|---|---|
| baseline_v1 | v1: пять исходных признаков | StandardScaler + LogisticRegression (max_iter=1000, seed 42) |
| candidate_v2 | v2: исходные данные, покрытие запасом, разрыв покрытия, прогнозный остаток на 14 дней и покрытие поступлением | FunctionTransformer + DecisionTreeClassifier (max_depth=5, min_samples_leaf=15, seed 42) |
| degraded_v3 | Входы v1 | DummyClassifier, всегда предсказывает 0; только для проверки блокировки выпуска |

См. [features.py](pipeline/features.py) и [train.py](pipeline/train.py). В candidate изменены и алгоритм, и признаки, поэтому улучшение нельзя однозначно приписать только одному из них.

## 4. Оценка модели и условия выпуска

Фиксированный [eval/eval_v1.csv](eval/eval_v1.csv) содержит 20 случаев (10 обычных, 6 пограничных, 4 невалидных). У каждого есть ID, категория, вход и ожидаемый результат. Метрики классификации рассчитываются на 16 валидных случаях; корректность обработки невалидного ввода оценивается отдельно.

**Валидационная выборка (400 строк):**

| Модель | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| baseline_v1 | 0.8800 | 0.8503 | 0.8883 | 0.8689 |
| candidate_v2 | 0.9725 | 0.9667 | 0.9721 | 0.9694 |

**Фиксированный eval v1:**

| Модель | Accuracy | Precision | Recall | F1 | Invalid pass rate |
|---|---:|---:|---:|---:|---:|
| baseline_v1 | 0.8750 | 0.7778 | 1.0000 | 0.8750 | 1.0000 |
| candidate_v2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| degraded_v3 | 0.5625 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

Матрицы ошибок (строки — фактический класс, столбцы — прогноз, классы 0 и 1): baseline `[[7,2],[0,7]]`, candidate `[[9,0],[0,7]]`, degraded `[[9,0],[7,0]]`.

**Разбор ошибок:** обе ошибки baseline — ложноположительные прогнозы. E03: запас 1 800 шт., спрос 100 шт./день, нет поступления в течение горизонта, покрытие 18 дней. E12: запас 1 500 шт., спрос 100 шт./день, нет поступления в течение горизонта, покрытие 15 дней. В эталонных примерах запас покрывает 14 дней. Baseline ошибочно выдаёт риск, candidate правильно возвращает 0. Это демонстрирует практическую ценность признаков, учитывающих покрытие и горизонт.

Версионированный [quality_gate.json](eval/quality_gate.json) задаёт F1 ≥ 0.80 (главная метрика), recall ≥ 0.80, invalid pass rate = 1.00, eval v1. F1 учитывает баланс ложных тревог и пропущенных рисков, а минимальный recall ограничивает пропуск дефицита. Пороги — учебные критерии выпуска, не подтверждённые коммерческие цели сервиса. Обе основные модели проходят gate; degraded_v3 не проходит F1 и recall, поэтому публикация блокируется.

Подтверждения: [валидационные метрики](artifacts/validation_metrics.csv), [метрики baseline](artifacts/baseline_v1_eval_metrics.json), [метрики candidate](artifacts/candidate_v2_eval_metrics.json), [случаи baseline](artifacts/baseline_v1_eval_details.csv), [случаи candidate](artifacts/candidate_v2_eval_details.csv), [отчёт gate degraded](artifacts/degraded_v3_gate_report.json).

## 5. Локальная установка (Windows PowerShell)

Проверенная среда: Python 3.11.4, Git, Docker Desktop с Compose, ноутбук без GPU (~16 ГБ физической памяти). Для Airflow и MLflow Docker было выделено 6 ГБ RAM; компоненты также можно проверять последовательно. VS Code необязателен. Проект использует Python 3.11; в GitHub CI используется доступная патч-версия 3.11.

Все команды выполняются в корне репозитория, если не указано иное. Для закрытого репозитория предварительно получите доступ.

```powershell
git clone https://github.com/MariaK0909/supply-risk-mlops.git
cd supply-risk-mlops
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

Последняя команда — только для первого запуска; не перезаписывайте существующие настройки. В каждом новом терминале PowerShell перейдите в корень проекта и активируйте то же виртуальное окружение. В Linux/macOS после создания окружения используется `source .venv/bin/activate`. Большинство команд Python не зависит от ОС.

Зависимости описаны в [requirements.txt](requirements.txt); [requirements-lock-windows.txt](requirements-lock-windows.txt) фиксирует исходное окружение Windows. Не нужно скачивать внешние данные или модель: данные создаёт генератор, а модель — обучение. Небольшой доверенный артефакт выпущенной модели также сохранён в Git для сборки контейнера.

### 5.1. Обучение, оценка и тесты без серверов

```powershell
python -m pipeline.generate_data
python -m pipeline.train
python -m pipeline.evaluate
python -m pipeline.quality_gate --model baseline_v1
python -m pipeline.quality_gate --model candidate_v2
python -m pytest tests/ -v
```

Ожидается успешный gate для обеих моделей и прохождение всех 18 тестов. Метрики выше — зафиксированные результаты, а не гарантия идентичного поведения с плавающей запятой на любой платформе.

## 6. MLflow и CLI Pipeline

В **терминале 1** из активированного окружения в корне проекта запустите локальный MLflow и оставьте его работающим:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Интерфейс: http://127.0.0.1:5000.

В **терминале 2** активируйте окружение в том же корне и выполните:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m pipeline.run_pipeline --scenario normal
```

| Этап | Основной выход |
|---|---|
| Prepare | `data/train_v1.csv` |
| Train | Файлы моделей и метрики валидации |
| Evaluate | Метрики eval и результаты по случаям |
| Validate | Отчёты gate и код завершения |
| Track | MLflow runs, параметры, метрики, теги, артефакты и `artifacts/mlflow_runs.json` |
| Publish | Зарегистрированные модели, алиасы, `artifacts/release.json` |

Эксперименты сохраняются под именем **Supply Risk Predictor**, модель реестра — **SupplyRiskClassifier**. Runs фиксируют commit, версии и хеши данных/eval, версии окружения, алгоритм и параметры, версию признаков, метрики и отчёты. Модель candidate сохранена с артефактом и сигнатурой MLflow. Алиас `champion` указывает на выбранного кандидата, `previous` — на прошедший проверку baseline для отката.

Подтверждённый исходный выпуск Windows:

| Версия модели | Версия Registry | Run ID |
|---|---:|---|
| baseline_v1 | 3 (previous) | `f0be8d84cef8433f964368737a0c7606` |
| candidate_v2 | 4 (champion) | `3b59893acdde443ba773d3f56ed376d8` |

См. [метаданные выпуска](artifacts/release.json) и [метаданные runs](artifacts/mlflow_runs.json). При новом запуске номера версий и run ID могут отличаться. Release-файлы перегенерируются; при необходимости сохраните их перед экспериментом.

Негативный сценарий (ненулевой код завершения ожидаем):

```powershell
python -m pipeline.run_pipeline --scenario degraded
$LASTEXITCODE
```

Ожидается exit code 1, gate не пройден, шаги tracking/publish не выполняются, одобренный выпуск сохраняется. Повтор normal создаёт новые runs; повторная публикация одного и того же run не должна намеренно дублировать зарегистрированную версию.

## 7. Оркестрация Airflow

Изолированная Docker-среда использует Airflow 2.10.5 (Python 3.11), SequentialExecutor, SQLite, один активный запуск DAG, ручное расписание и не требует внешнего планировщика. ML-зависимости установлены в отдельном виртуальном окружении образа Airflow.

### 7.1. Сборка и запуск (PowerShell)

В корне проекта при работающем Docker Desktop:

```powershell
docker build -f Dockerfile.airflow -t supply-risk-airflow:1.0 .
# Только при первом запуске: клон в рабочую папку оркестратора
git clone --no-hardlinks . airflow_workspace/repo
git rev-parse HEAD
git -C airflow_workspace/repo rev-parse HEAD
docker compose -f compose.airflow.yml config --quiet
```

Commit должны совпасть. Рабочая копия исключена из Git и отделяет создаваемые DAG артефакты от основной папки. После изменения кода синхронизируйте её только при чистом состоянии (`git -C airflow_workspace/repo status --short`, затем `git -C airflow_workspace/repo pull --ff-only`). Если есть изменения от запусков, сохраните/заархивируйте рабочую копию и создайте новый клон, а не удаляйте артефакты принудительно.

При первоначальной настройке, если именованные volumes недоступны для записи пользователю airflow, инициализируйте права:

```powershell
docker compose -f compose.airflow.yml run --rm --no-deps --user root --entrypoint /bin/bash mlflow -c "chown -R airflow:root /opt/airflow/mlflow-data"
docker compose -f compose.airflow.yml run --rm --no-deps --user root --entrypoint /bin/bash airflow -c "chown -R airflow:root /opt/airflow/data"
```

```powershell
docker compose -f compose.airflow.yml up -d
docker compose -f compose.airflow.yml ps
curl.exe --max-time 20 http://127.0.0.1:5001/health
curl.exe --max-time 20 http://127.0.0.1:8090/health
```

Дождитесь инициализации. MLflow должен вернуть `OK`; Airflow — healthy для metadatabase и scheduler. Интерфейс Airflow: http://127.0.0.1:8090 (standalone генерирует локальные данные входа администратора, см. локальные логи запуска, не добавляйте их в Git). Интерфейс MLflow: http://127.0.0.1:5001.

### 7.2. Запуск трёх сценариев

```powershell
docker compose -f compose.airflow.yml exec airflow airflow dags list-import-errors
docker compose -f compose.airflow.yml exec airflow airflow tasks list supply_risk_ml_pipeline --tree
docker compose -f compose.airflow.yml exec airflow airflow dags unpause supply_risk_ml_pipeline
docker compose -f compose.airflow.yml exec airflow airflow dags trigger supply_risk_ml_pipeline --run-id normal_v1
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run supply_risk_ml_pipeline normal_v1
```

Дождитесь завершения (при необходимости повторите команду проверки состояний). Сохраните выпуск до запуска деградации:

```powershell
Copy-Item airflow_workspace/repo/artifacts/release.json airflow_workspace/release_before_degraded_check.json
docker compose -f compose.airflow.yml exec airflow airflow dags trigger supply_risk_ml_pipeline --run-id degraded_v1 --conf '{\"scenario\":\"degraded\"}'
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run supply_risk_ml_pipeline degraded_v1
```

Вариант экранирования JSON выше использовался в Windows PowerShell; для POSIX shell — `--conf '{"scenario":"degraded"}'`. Также можно выполнить запуск из UI с этой конфигурацией JSON. Дождитесь отказа gate.

```powershell
Get-FileHash -Path airflow_workspace/release_before_degraded_check.json,airflow_workspace/repo/artifacts/release.json
docker compose -f compose.airflow.yml exec airflow /opt/airflow/ml-venv/bin/python -c "from mlflow import MlflowClient; c=MlflowClient(); print('Champion:', c.get_model_version_by_alias('SupplyRiskClassifier','champion').version); print('Previous:', c.get_model_version_by_alias('SupplyRiskClassifier','previous').version)"
docker compose -f compose.airflow.yml exec airflow airflow dags trigger supply_risk_ml_pipeline --run-id repeat_v1
docker compose -f compose.airflow.yml exec airflow airflow tasks states-for-dag-run supply_risk_ml_pipeline repeat_v1
```

Если в базе уже есть эти запуски, используйте уникальные run ID. Команды воспроизводят логику, а сохранённые в Git файлы описывают фактические исторические запуски. При проверке лучше сохранять новые подтверждения под новыми именами.

### 7.3. Зафиксированные результаты

DAG: [supply_risk_ml_pipeline](dags/supply_risk_dag.py), шесть последовательных задач: prepare_data → train_models → evaluate_models → validate_quality_gate → track_experiments → publish_models.

| Run ID | Результат | Реестр после запуска |
|---|---|---|
| normal_v1 | Все 6 задач успешны | champion 2, previous 1 |
| degraded_v1 | Первые 3 успешны; gate failed; tracking и publish upstream_failed | без изменений: champion 2, previous 1, всего 2 версии |
| repeat_v1 | Все 6 задач успешно повторены | champion 4, previous 3, всего 4 версии |

SHA-256 файла выпуска до и после деградации совпадает; состояние реестра дополнительно проверено напрямую. При повторном запуске создан новый candidate с F1 = 1.0 на фиксированном eval. Run ID кандидата повторного запуска Airflow: `5f28874ce09d4e289a9d9eaaa924dc24`.

[Обычный запуск](artifacts/airflow_normal_run.txt) · [Блокировка](artifacts/airflow_degraded_run.txt) · [Повтор](artifacts/airflow_repeat_run.txt) · [Отчёт gate](artifacts/airflow_degraded_gate_report.json) · [Проверка хеша](artifacts/airflow_release_hash_check.txt) · [Реестр после блокировки](artifacts/airflow_registry_after_degraded.txt) · [Финальный выпуск](artifacts/airflow_release_final.json) · [Финальный реестр](artifacts/airflow_registry_final.png)

**Успешный DAG:**

![Шесть успешных задач](artifacts/airflow_normal_success.png)

**Блокировка деградации:**

![Quality gate не пройден, последующие задачи заблокированы](artifacts/airflow_degraded_blocked.png)

После проверки остановите сервисы командой `docker compose -f compose.airflow.yml down`. Не добавляйте `-v`, если не хотите намеренно удалить сохранённые базы и артефакты реестра.

## 8. Сервис FastAPI

После успешного локального выпуска через MLflow запустите в активированном окружении:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Конфигурация Registry в [.env.example](.env.example) по умолчанию использует локальный MLflow и алиас champion. Сервис загружает выбранную модель при запуске; в режиме локальной модели читает упакованный доверенный артефакт. Интерактивная OpenAPI-документация: http://127.0.0.1:8000/docs.

| Метод | Маршрут | Назначение |
|---|---|---|
| GET | /health | Готовность сервиса и статус загрузки модели |
| GET | /version | Версия сервиса, имя/версия/алиас модели и run ID |
| POST | /predict | Класс, метка риска, версия модели и request ID |

В отдельном терминале PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/version
$body = @{
    stock = 300
    daily_demand = 100
    inbound_qty = 500
    lead_time_days = 10
    safety_stock = 300
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Пример ответа (ID зависят от работающего выпуска):

```json
{
  "prediction": 1,
  "risk": "STOCKOUT_RISK",
  "model_version": "4",
  "request_id": "example-request-id"
}
```

Схема отклоняет неправильные типы, отсутствующие и лишние поля, отрицательные количества, нулевой спрос и выход за пределы допустимых значений (количества до 1 000 000; lead time 1–365 дней). Невалидный запрос возвращает HTTP 422 без вызова модели. Например, передайте stock = -100 в JSON выше.

## 9. Выпуск в Docker и автоматический CI

Автономный образ API содержит сохранённые в Git `models/candidate_v2.joblib` и `artifacts/release.json`. Для его работы не требуется запущенный MLflow.

```powershell
docker build -t supply-risk-api:1.0 .
docker run -d --name supply-risk-container -p 127.0.0.1:8001:8000 supply-risk-api:1.0
docker logs supply-risk-container
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8001/version
Invoke-RestMethod -Uri http://127.0.0.1:8001/predict -Method Post -ContentType "application/json" -Body $body
docker stats supply-risk-container --no-stream
docker stop supply-risk-container
```

Используйте `$body` из раздела 8 (в новом терминале задайте его повторно). Ожидаемый класс: 1. Если имя уже занято остановленным тестовым контейнером, удалите именно его командой `docker rm supply-risk-container` перед повтором. Пересоберите образ после намеренного обновления модели и соответствующих release-метаданных.

[Workflow GitHub Actions](.github/workflows/ci.yml) запускается при push и pull request в main; возможен ручной запуск из вкладки Actions. Workflow устанавливает и проверяет зависимости, выполняет pytest (включая тесты правил quality gate), загружает отчёт JUnit XML, затем собирает Docker-образ и выполняет smoke-test. Проверяются health, prediction, соответствие версии модели и наличие request ID. Публичное развёртывание или публикация образа в реестр не настроены: это CI, а не непрерывное развёртывание.

Подтверждения: [18 успешных локальных тестов](artifacts/pytest_report.xml), [Docker smoke test](artifacts/docker_smoke_test.txt), [отчёт CI](artifacts/ci_summary.md), [успешный запуск CI](https://github.com/MariaK0909/supply-risk-mlops/actions/runs/49134257114).

![Успешный CI](artifacts/ci_success.png)

## 10. Мониторинг, откат и безопасность

API записывает структурированные JSONL-логи запросов в `logs/requests.jsonl`: время UTC, request_id, метод, endpoint, HTTP-статус, latency, версию модели, run ID и прогноз при наличии. Исходные тела запросов не включаются в этот лог. После запросов к локальному API сформируйте отчёт:

```powershell
Get-Content logs/requests.jsonl -Tail 10
python -m pipeline.monitoring
```

[Сохранённый отчёт мониторинга](artifacts/monitoring_report.json): 13 запросов всего, 5 запросов прогноза, 3 успешных прогноза, 2 специально отправленных невалидных запроса (40%), 0 серверных ошибок; средняя latency успешного прогноза 149.16 мс, p95 368.59 мс. Статус WARNING связан с высокой долей невалидного ввода и малой выборкой. Пороги: серверные ошибки >1%, невалидные запросы >5%, p95 latency >500 мс, минимальная выборка 30 запросов прогноза.

Операционные предупреждения требуют анализа; высокая доля невалидного ввода сама по себе не доказывает деградацию модели. Следует проверить изменения входов, время ответа, ошибки и идентичность выпущенной модели. После появления фактических меток дефицита через 14 дней необходимо сопоставить их с прогнозами через внешнюю связь request ID — SKU/период (не реализовано) и рассчитать F1/recall. Если качество устойчиво ниже порогов gate, сравнить с запасной моделью и при необходимости выполнить откат.

### Rollback (исходная среда Windows, режим Registry)

Сначала сохраните текущие номера версий алиасов. Остановите локальный API через Ctrl+C. При работающем MLflow на порту 5000 из активированного окружения проекта:

```powershell
python -c "from mlflow import MlflowClient; c=MlflowClient(tracking_uri='http://127.0.0.1:5000'); print('Champion:', c.get_model_version_by_alias('SupplyRiskClassifier','champion').version); print('Previous:', c.get_model_version_by_alias('SupplyRiskClassifier','previous').version)"
python -c "from mlflow import MlflowClient; c=MlflowClient(tracking_uri='http://127.0.0.1:5000'); v=c.get_model_version_by_alias('SupplyRiskClassifier','previous').version; c.set_registered_model_alias('SupplyRiskClassifier','champion',v)"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

В отдельном терминале проверьте health, version и прогноз (раздел 8). Для восстановления исходного candidate снова остановите API, назначьте champion **предварительно сохранённую исходную версию** (4 в исторической демонстрации Windows), затем перезапустите:

```powershell
python -c "from mlflow import MlflowClient; MlflowClient(tracking_uri='http://127.0.0.1:5000').set_registered_model_alias('SupplyRiskClassifier','champion','4')"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

В новом реестре замените 4, если сохранённая версия другая. В фактической демонстрации выполнено переключение 4 → 3 → 4, сервис оставался работоспособным, а E03 давал 1 на baseline и 0 после восстановления candidate. [Отчёт отката](artifacts/rollback_report.md) · [Логи запросов](artifacts/rollback_requests.jsonl). Docker в local-режиме не отслеживает алиасы автоматически; нужен новый упакованный выпуск или предыдущий доверенный образ.

### Ресурсы и границы безопасности

Измерено для автономного контейнера: ~276 МиБ RAM и 0.28% CPU на момент измерения; размер образа ~1.39 ГБ на диске. Это точечное измерение, не нагрузочный тест. Вход — пять числовых полей. Нет платных вызовов модели/API; расходы связаны с локальными вычислениями и хранением. [Подтверждение ресурсов](artifacts/docker_resources.txt).

Реальные корпоративные данные и персональные данные не используются. Порты опубликованы на localhost; .env исключён из Git, .env.example не содержит действующих токенов. Тесты невалидного ввода подтверждают защиту схемы. Загружайте только доверенные joblib/MLflow-артефакты проекта. Промышленная аутентификация, авторизация, TLS, ограничения размера/частоты запросов, управление секретами и мониторинг drift/фактических меток оставлены за рамками учебного проекта.

## 11. Типичные сбои

| Симптом | Проверка / действие |
|---|---|
| Скрипт активации запрещён или не найден | Перейдите в корень проекта, используйте RemoteSigned в Scope Process и активируйте .venv в новом терминале. |
| MLflow connection refused | Запустите нужный сервер: Windows — 5000, UI Compose — 5001. |
| Airflow health reset / UI не готов | Дождитесь инициализации, проверьте `docker compose -f compose.airflow.yml logs --tail 60 airflow` и память Docker. |
| MLflow SQLite unable to open database | Проверьте права именованных volumes; выполните инициализацию из раздела 7.1 и перезапустите сервис. |
| Порт хоста недоступен | Проверьте другие сервисы; выбран 8090 вместо недоступного 8080. При смене порта обновите URL и соответствующие настройки. |
| DAG отсутствует или завис в queued | Обновите UI, проверьте ошибки импорта, снимите с паузы, проверьте scheduler и дождитесь смены статусов. |
| В Airflow нет Git | Пересоберите через Dockerfile.airflow; проверьте git --version внутри airflow и синхронизируйте рабочую копию. |
| Degraded gate failed | Ожидаемый негативный тест: проверьте блокировку последующих задач и сохранность реестра. |
| Docker при сборке не находит модель | Запускайте из корня; убедитесь в наличии сохранённого артефакта выпуска и release.json. |

## 12. Структура репозитория и ограничения

| Путь | Содержимое |
|---|---|
| `app/` | Сервис FastAPI и схема запроса |
| `pipeline/` | Данные, признаки, обучение, оценка, валидация, gate, tracking, publish, monitoring |
| `data/`, `eval/` | Версионированные синтетические данные и фиксированные eval/gate |
| `dags/`, `compose.airflow.yml`, `Dockerfile.airflow` | Среда оркестрации Airflow |
| `models/` | Небольшая доверенная модель candidate для автономного контейнера |
| `tests/`, `.github/workflows/ci.yml` | Тесты и CI |
| `artifacts/` | Метрики, метаданные выпусков, логи, отчёты и скриншоты |
| `Dockerfile`, `.env.example`, `requirements*.txt` | Сборка сервиса, конфигурация и зависимости |

Фиксированный eval намеренно небольшой и синтетический: идеальные метрики не доказывают надёжность на реальных данных. Упрощены условия поставок, множественные поступления, сезонность и бизнес-ограничения. Мониторинг пока не получает фактические метки и не определяет drift. Airflow намеренно работает с одним активным запуском, общей рабочей папкой и локальной SQLite; повтор создаёт новые runs MLflow, а не неизменяемое хранилище всех артефактов. Метаданные публикации привязаны к конкретной среде; номера версий в разных реестрах могут отличаться.

**Статус воспроизводимости:** локальный pipeline, три сценария Airflow (normal/degraded/repeat), локальный и Docker API, rollback и CI выполнены; доказательства сохранены в Git. Финальная сквозная проверка из независимого чистого клона по этой инструкции ещё предстоит. Исторические подтверждения Airflow получены на commit DAG `21c7b16667262cd171ea2534cd4620c737dfc295`. Полная фиксация окружения между ОС не гарантирована. Это учебная демонстрация, а не production-ready система.
