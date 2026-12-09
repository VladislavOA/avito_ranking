# Ранжирование объявлений в поиске

## Структура проекта

- `data/raw/` — исходные CSV и шаблон ответа.
- `data/processed/` — train и test после обработки из EDA. Числовые значения вне допустимого диапазона заменяются пропусками с сохранением исходного столбца в `*_raw`. Флаги `query_available` и `title_available` показывают, остался ли непустой текст после удаления маркера `[скрыто]`. Исходные запросы и заголовки сохраняются.
- `notebooks/` — исследовательский анализ данных.
- `scripts/` — подготовка данных, валидация и упаковка. Скрипты экспериментов находятся в `scripts/experiments/`.
- `experiments/` — локальные метрики, OOF-прогнозы и кэш признаков.
- `submissions/` — прогнозы и упакованные ответы.

Команды из корня проекта в активном виртуальном окружении:

```bash
python scripts/prepare_parquet.py
python scripts/validation.py
```


## Эксперименты

Скрипты лежат в `scripts/experiments/`. Запускайте их как модули из корня проекта.

```powershell
.\.venv\Scripts\python.exe -m scripts.experiments.run_pctr_baselines
.\.venv\Scripts\python.exe -m scripts.experiments.run_text_ablations
.\.venv\Scripts\python.exe -m scripts.experiments.run_feature_ablations prepare
.\.venv\Scripts\python.exe -m scripts.experiments.run_feature_ablations b1_lambdarank
.\.venv\Scripts\python.exe -m scripts.experiments.run_feature_ablations b2_multiclass
.\.venv\Scripts\python.exe -m scripts.experiments.run_feature_ablations b3_two_binary
.\.venv\Scripts\python.exe -m scripts.experiments.report_feature_ablations
```

Базовые исследования сохраняются в `experiments/pctr_baselines/` и `experiments/text_ablations/`.
Абляции сохраняются по схеме `experiments/feature_ablations/<модель>/<набор признаков>/`.
Например, прогнозы B1 со словами запроса на третьем дне лежат в
`b1_lambdarank/lexical/oof_day_3.parquet`, рядом с `metrics_day_3.json`.
Готовые фолды пропускаются при повторном запуске с той же конфигурацией.
Сводки `metrics_by_day.csv` и `metrics_summary.csv` лежат в корне исследования.

### Попарный XGBoost и нейросетевые признаки

```powershell
.\.venv\Scripts\python.exe -m scripts.experiments.run_b4_feature_ablations
.\.venv\Scripts\python.exe -m scripts.experiments.prepare_neural_features e5
.\.venv\Scripts\python.exe -m scripts.experiments.prepare_neural_features minilm
.\.venv\Scripts\python.exe -m scripts.experiments.run_neural_feature_ablations b1_lambdarank
.\.venv\Scripts\python.exe -m scripts.experiments.run_neural_feature_ablations b2_multiclass
.\.venv\Scripts\python.exe -m scripts.experiments.run_neural_feature_ablations b3_two_binary
.\.venv\Scripts\python.exe -m scripts.experiments.run_neural_feature_ablations b4_xgboost_pairwise
.\.venv\Scripts\python.exe -m scripts.experiments.run_neural_feature_ablations summary
```

Абляции B4 сохраняются в `experiments/b4_feature_ablations/`. Сравнения лучшего набора каждой модели с E5 и MiniLM сохраняются в `experiments/neural_feature_ablations/`. У обоих исследований есть метрики по дням, итоговая сводка и прогнозы по парам. Для нейросетевого расчёта нужны PyTorch с CUDA и Transformers. После загрузки весов можно запускать его с `HF_HUB_OFFLINE=1`.

Абляция истории `item_id` на дне 4 использует сохранённые прогнозы B2 + MiniLM
и B3 + E5 как контроль. Сводки и новые прогнозы сохраняются в
`experiments/item_history_ablations/`.

```powershell
.\.venv\Scripts\python.exe -m scripts.experiments.run_item_history_ablations
```


Каждая строка — один показ объявления. Объявления из одной выдачи имеют общий `search_id`.

- `train.csv.gz` содержит признаки и метку `target`. В `test.csv.gz` есть те же признаки.
- `search_id`, `item_id` — идентификаторы выдачи и объявления. `day` — день показа относительно начала периода.
- `query` — поисковый запрос, `title` — заголовок объявления на момент показа. У отдельных показов текст может быть пропущен. Маркер `[скрыто]` обозначает удалённый фрагмент с контактной информацией или похожей записью.
- `category` — код категории выдачи, `location_id` — код локации объявления. `price` — цена объявления, `item_age_days` — его возраст в днях.
- `pctr` — скор открытия карточки.
- `user_known` обозначает наличие идентификатора покупателя в исходных данных, `user_history_present` — наличие истории просмотров. История охватывает семь полных дней перед днём показа. Для test учитываются только просмотры, совершённые до начала тестового периода.
- `user_views_7d`, `user_item_views_7d`, `user_logcat_views_7d` — количество просмотров всего, этого объявления и объявлений его логической категории.
- `user_logcat_view_share_7d` — доля просмотров в логической категории. `user_item_hours_since_view` и `user_logcat_hours_since_view` — часы с последнего соответствующего просмотра.
- `user_logcat_median_view_price_7d` — медианная цена среди просмотров в логической категории. `price_vs_user_logcat_median_7d` — натуральный логарифм отношения текущей цены к этой медиане.

`target` — вес действия в течение 24 часов после показа. Значение 0 означает отсутствие открытия и контакта, 1 — открытие карточки без контакта, 3 — контакт, в том числе если карточку также открыли.

## Как отправить решение

Готовые отправки хранятся в `submissions/<имя версии>/`. Генератор
записывает `submission.csv`, `submission-top10.txt` и `metadata.json`.
В метаданных сохраняется SHA-256 упакованного текста. Для новой версии
укажите новое имя папки.

Чтобы обучить лучшую B2 на всём train и подготовить её отправку:

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_submission --model b2_all_groups_tfidf --name b2-all-groups-tfidf-v1
```

Вариант B2 с MiniLM добавляет готовый нейросетевой скор из train и рассчитывает
его для test с теми же весами. Для запуска нужен кэш признаков из эксперимента.

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_submission --model b2_all_groups_tfidf_minilm --name b2-all-groups-tfidf-minilm-v1
```

Чтобы собрать отправку из готовых прогнозов в CSV или Parquet:

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_submission --scores path/to/predictions.parquet --name my-model-v1
```

Для проверки на Stepik используйте текст из `submission-top10.txt`.

### Ручная упаковка

1. Скопируйте `sample_submission.csv` и запишите в `score` свой прогноз для каждой пары `search_id,item_id` из теста. Для каждой пары требуется одно конечное число. Чем выше скор, тем выше объявление в выдаче.
2. Установите `numpy` и `pandas`. Упакуйте прогнозы командой ниже.
3. Передайте текст из `submission-top10.txt` в шаг проверки решений.

```bash
python scripts/pack_submission.py submissions/submission.csv --candidates data/raw/test.csv.gz --output submissions/submission-top10.txt
```

Метрика — средний NDCG@10 по выдачам с действием. Вклад объявления на позиции i равен `target / log₂(i + 1)`, позиции отсчитываются от единицы. В каждой выдаче сумму вкладов делят на сумму при идеальном порядке. При равном прогнозе выше оказывается объявление с лексикографически меньшим `item_id`.
