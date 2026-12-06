# Credit Scoring Project (PD Model)

Автоматизированный пайплайн разработки, тестирования и развертывания модели машинного обучения для предсказания вероятности дефолта (PD-модель) в кредитном скоринге.

## Описание проекта
Модель предсказывает вероятность дефолта клиента по кредитной карте в следующем месяце. В основе лежит датасет UCI "Default of Credit Card Clients Dataset".

Пайплайн включает в себя:
- Очистку данных и Feature Engineering (`src/features/build_features.py`).
- Валидацию данных с помощью Pandera (`src/data/validation.py`).
- Обучение и подбор гиперпараметров (Sklearn Pipeline, RandomizedSearchCV) с логированием в MLflow (`src/models/train.py`).
- Управление версиями данных и моделей (DVC).
- CI/CD (GitHub Actions, pytest, flake8, black).
- Развертывание API (FastAPI, Docker).
- Мониторинг дрифта (PSI).

## Структура проекта

    credit-scoring-project/
    ├── data/
    │   ├── raw/             # Исходные данные (DVC)
    │   └── processed/       # Подготовленные данные
    ├── models/              # Сохраненные модели (DVC)
    ├── notebooks/           # EDA
    ├── src/
    │   ├── api/             # FastAPI приложение (app.py)
    │   ├── data/            # Обработка и валидация (Pandera)
    │   ├── features/        # Feature Engineering
    │   ├── models/          # Обучение (train.py) и предсказание (predict.py)
    │   └── monitoring/      # Скрипт PSI (дрифт)
    ├── tests/               # Unit-тесты (pytest)
    ├── .github/workflows/   # GitHub Actions (ci-cd.yml)
    ├── Dockerfile           # Docker-образ
    ├── requirements.txt     # Зависимости
    └── dvc.yaml             # DVC pipeline

## Инструкция по запуску

### Вариант 1. Локальный запуск (в изолированном окружении)

1. Склонируйте репозиторий и перейдите в его корень:
```bash
git clone https://github.com/arolga-noo/credit-scoring-project.git
cd credit-scoring-project
```

2. Создайте и активируйте виртуальное окружение `venv`:
* Для Linux / macOS / Git Bash:
```bash
python3 -m venv venv
source venv/bin/activate
```
* Для Windows (PowerShell):
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Установите зависимости проекта:
```bash
pip install -r requirements.txt
```

4. Воспроизведите пайплайн (подготовка данных и обучение модели):
```bash
dvc repro
```

   *(Эта команда создаст файл models/model.pkl и обработанные данные)*

5. Запустите FastAPI веб-сервис:
```bash
uvicorn src.api.app:app --reload
```

   Приложение станет доступно по адресу: http://127.0.0.1:8000/docs

### Вариант 2. Запуск через Docker

1. Соберите Docker-образ:
```bash
docker build -t credit-api .
```

2. Запустите контейнер:
```bash
docker run -p 8000:8000 credit-api
```
   Приложение станет доступно по адресу: http://127.0.0.1:8000/docs

## Тестирование и CI

Для запуска тестов локально выполните:
```bash
pytest tests/ -v
```

*CI-пайплайн (GitHub Actions) автоматически запускает линтеры (flake8, black), тесты и валидацию данных (Pandera) при каждом пуше.*

## Результаты экспериментов (MLflow)

В ходе работы было проведено 3 эксперимента с разными алгоритмами:

| Модель | ROC-AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|
| LogisticRegression | 0.753 | 0.662 | 0.360 | 0.466 |
| RandomForest | 0.773 | 0.670 | 0.339 | 0.450 |
| GradientBoosting | 0.773 | 0.660 | 0.348 | 0.456 |

Лучшая модель: GradientBoosting (ROC-AUC = 0.7731).