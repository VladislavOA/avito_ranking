# Ранжирование объявлений в поиске Авито

Решение ранжирует объявления внутри каждого `search_id`. Метка равна 0 при отсутствии действий, 1 при открытии карточки и 3 при контакте с продавцом. Лучший результат на Stepik — **0,30142841 NDCG@10** на 10 466 выдачах.

## Структура проекта

| Папка | Содержимое |
|---|---|
| `data/raw/`, `data/processed/` | Исходные CSV и подготовленные Parquet |
| `notebooks/` | Исследовательский анализ данных |
| `scripts/`, `scripts/experiments/` | Подготовка данных, обучение, валидация и упаковка |
| `experiments/` | Конфигурации, метрики и локальный кэш прогнозов |
| `submissions/` | Файлы для отправки и их метаданные |

## Эксперименты

| Обозначение | Базовый подход |
|---|---|
| B0 | Исходный `pctr` |
| B1 | LightGBM с `LambdaRank` |
| B2 | CatBoost с классификацией по трём классам `0/1/3` |
| B3 | Два бинарных CatBoost для вероятности любого действия и вероятности контакта |
| B4 | XGBoost с попарным ранжированием |
| B5 | CatBoostRanker с `QuerySoftMax` |

Проверили группы табличных признаков, TF-IDF, E5, MiniLM и BGE. Лучший одиночный вариант, B5 с MiniLM, E5-small и BGE, набрал **0,30062** по временным фолдам 2–4. В финале сравнили смеси рангов, смеси скоров, условные веса и стекинг. [Результаты финального сравнения](experiments/ensemble_study/confirmation.json) · [Оценки Stepik](experiments/ensemble_study/stepik_result.json)

## Финальная модель

Стекинг объединяет 12 сигналов — `pctr`, прогнозы моделей B2–B5 и отдельные скоры BGE, E5-small и дообученного MiniLM. Метамодель — CatBoostRanker с `QuerySoftMax`, глубиной 3 и 160 деревьями. Она обучается на прогнозах вне обучающих фолдов (OOF) за дни 2–4. На вход подаются ранги и стандартизованные скоры внутри выдачи, разброс рангов, признаки короткого запроса и наличия истории пользователя. Для прогноза на тесте базовые модели переобучаются на всём train. [Конфигурация победителя](submissions/ensemble-1-stack-1a2741f170a9/metadata.json)

## Запуск

Понадобятся Python 3.12 и NVIDIA GPU с CUDA. Решение проверено на RTX 4060 Laptop с 8 ГБ VRAM. При первом запуске скачиваются веса энкодеров с Hugging Face.

1. Положите `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` из задания в `data/raw/`.
2. Выполните из корня проекта в PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m scripts.reproduce_submission
   ```

Команда готовит данные, рассчитывает недостающие признаки и OOF-прогнозы, обучает модели и сохраняет `submission.csv` с колонками `search_id,item_id,score` и пакет `submission-top10.txt` в `submissions/ensemble-1-reproduced/`. Готовый кэш переиспользуется. Используйте `--name` для новой папки вывода. Для Stepik нужен `submission-top10.txt`. [Код обучения](scripts/reproduce_submission.py) · [Код формирования прогнозов](scripts/generate_submission.py) · [Код упаковки](scripts/pack_submission.py) · [Готовый пакет победителя](submissions/ensemble-1-stack-1a2741f170a9/submission-top10.txt)
