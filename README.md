# Credit Scoring Project (PD Model)

Автоматизированный пайплайн разработки, тестирования и развертывания модели машинного обучения для предсказания вероятности дефолта (PD-модель) в кредитном скоринге.

## 📋 Описание проекта
Модель предсказывает вероятность дефолта клиента по кредитной карте в следующем месяце. В основе лежит датасет UCI "Default of Credit Card Clients Dataset".

Пайплайн включает в себя:
- Очистку данных и Feature Engineering ('src/features/build_features.py').
- Валидацию данных с помощью Pandera ('src/data/validation.py').
- Обучение и подбор гиперпараметров (Sklearn Pipeline, RandomizedSearchCV) с логированием в MLflow ('src/models/train.py').
- Управление версиями данных и моделей (DVC).
- CI/CD (GitHub Actions, pytest, flake8, black).
- Развертывание API (FastAPI, Docker).
- Мониторинг дрифта (PSI).

## 📁 Структура проекта
'`'text
credit-scoring-project/
├── data/
│   ├── raw/             # Исходные данные (версионируются DVC)
│   └── processed/       # Подготовленные данные
├── models/              # Сохраненные модели (версионируются DVC)
├── notebooks/           # EDA и эксперименты
├── src/
│   ├── api/             # FastAPI приложение (app.py)
│   ├── data/            # Скрипты для обработки (make_dataset.py) и валидации (validation.py)
│   ├── features/        # Feature Engineering (build_features.py)
│   ├── models/          # Скрипты для обучения (train.py), предсказания (predict.py) и пайплайна (pipeline.py)
│   └── monitoring/      # Скрипт расчета дрифта (PSI)
├── tests/               # Unit-тесты (pytest)
├── .github/workflows/   # GitHub Actions (ci-cd.yml)
├── Dockerfile           # Сборка Docker-образа
├── requirements.txt     # Зависимости
└── dvc.yaml             # DVC pipeline
'`'

## 🚀 Инструкция по запуску

### 1. Установка зависимостей
'`'bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
'`'

### 2. Воспроизведение пайплайна (DVC)
'`'bash
dvc repro
'`'
*Эта команда выполнит подготовку данных (стадия 'prepare'), обучение моделей и сохранит лучшую (стадия 'train').*

### 3. Запуск тестов (CI)
'`'bash
pytest tests/ -v
'`'

### 4. Просмотр экспериментов (MLflow)
'`'bash
mlflow ui
'`'
*Откройте http://127.0.0.1:5000 для просмотра метрик и ROC-кривых.*

### 5. Запуск API (FastAPI)
'`'bash
uvicorn src.api.app:app --reload
'`'
*Документация Swagger доступна по адресу: http://127.0.0.1:8000/docs*

### 6. Сборка и запуск Docker
'`'bash
docker build -t credit-api .
docker run -p 8000:8000 credit-api
'`'

## 📊 Результаты экспериментов (MLflow)
В ходе работы было проведено 3 эксперимента с разными алгоритмами:

| Модель | ROC-AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|
| LogisticRegression | 0.753 | 0.662 | 0.360 | 0.466 |
| RandomForest | 0.773 | 0.670 | 0.339 | 0.450 |
| GradientBoosting | **0.773** | 0.660 | 0.348 | 0.456 |

**Лучшая модель:** GradientBoosting (ROC-AUC = 0.7731).
