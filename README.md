# Digital Twin Credit Risk PoC

## 1. Назначение проекта

Проект реализует демонстрационный proof-of-concept цифрового двойника кредитного риска банковского сектора.

Цель проекта — показать, как результат PD-модели может быть встроен в downstream-контур расчёта:

```text
PD клиента
→ synthetic-ссудный портфель
→ proxy-резервы / RWA / надбавки
→ капитал и знаменатель
→ proxy-Н1.*
→ сценарный анализ
```

Проект не рассчитывает фактические нормативы реальных банков. Он воспроизводит экономическую структуру передачи кредитного риска в достаточность капитала на synthetic/proxy-данных.

Реальной частью проекта является обучение и калибровка PD-модели на BKI-like датасете. Ссудный слой, банковские профили и нормативные компоненты формируются синтетически для демонстрации расчётной архитектуры.

---

## 2. Ключевая идея

В классической постановке PD-модель отвечает только на вопрос:

> Насколько рискован клиент?

В данном PoC этот результат используется шире. Calibrated PD становится риск-якорем, вокруг которого формируется synthetic-ссуда. Далее ссуда переводится в расчётные показатели: EAD, proxy-категорию качества, резерв, RWA, надбавки и влияние на proxy-Н1.*.

Проект проверяет архитектурную связку:

```text
клиентский риск
→ параметры synthetic-ссуды
→ резерв и RWA
→ капитал и знаменатель
→ proxy-норматив достаточности капитала
```

---

## 3. Статус компонентов

| Компонент | Статус в PoC | Комментарий |
|---|---|---|
| BKI-like данные | реальные входные данные | используются для обучения PD-модели |
| PD-модель | реальная ML-модель | LightGBM + isotonic calibration |
| PD-витрина | модельный результат | используется как вход downstream pipeline |
| Ссудный слой | synthetic | имитирует структуру 0409303-like витрины |
| Банковские профили | synthetic | задают разные типы банков |
| Резервы | proxy | rule-based расчёт, не полный 590-П |
| RWA и Н1.* | proxy | приближённая экономическая структура, не полный 220-И |
| Сценарии | экспертные | задаются через CSV-конфигурации |
| Результаты | демонстрационные | не являются оценкой реальных банков |

---

## 4. Архитектура pipeline

Текущий pipeline состоит из следующих этапов:

```text
1. Загрузка BKI-like данных
2. Feature engineering
3. Обучение и калибровка PD-модели
4. Формирование PD-витрины
5. Формирование synthetic 0409303-like слоя
6. Расчёт synthetic-ссуд
7. Банковская агрегация
8. Расчёт стартового proxy-Н1.*
9. Сценарный пересчёт
10. Reporting и quality checks
```

Укрупнённо:

```text
BKI-like данные
→ PD клиента
→ synthetic-ссудный портфель
→ proxy-резервы / RWA / капитал
→ proxy-Н1.* и сценарии
```

---

## 5. Структура проекта

Ожидаемая структура проекта:

```text
project/
│
├── data/
│   ├── train_data_0.pq
│   ├── train_data_1.pq
│   ├── train_data_2.pq
│   ├── test_data_0.pq
│   ├── test_data_1.pq
│   └── train_target.csv
│
├── synthetic_config/
│   ├── bank_profiles.csv
│   ├── bank_sector_mix.csv
│   ├── product_mix_by_sector.csv
│   ├── loan_purpose_mapping.csv
│   ├── product_amount_params.csv
│   ├── collateral_mix_by_product.csv
│   ├── collateral_params.csv
│   ├── reserve_rates.csv
│   ├── risk_weights.csv
│   ├── risk_addons.csv
│   ├── scenario_global_params.csv
│   ├── scenario_sector_multipliers.csv
│   └── source_mapping.csv
│
├── model_artifacts/
│   ├── pd_model.pkl
│   ├── calibrated_model.pkl
│   ├── feature_columns.json
│   ├── 01_pd_output.csv
│   ├── model_metrics.csv
│   └── calibration_table.csv
│
├── synthetic_output/
│   ├── 04_borrowers_0409303_like.csv
│   ├── 05_contracts_0409303_like.csv
│   ├── 06_collateral_0409303_like.csv
│   ├── 07_debt_0409303_like.csv
│   ├── 08_interest_claims_0409303_like.csv
│   ├── 09_commitments_0409303_like.csv
│   ├── 10_debt_service_0409303_like.csv
│   ├── 12_base_n1_components.csv
│   ├── 20_n1_0_results_for_coursework_updated.csv
│   ├── 21_reserve_capital_impact_for_coursework_updated.csv
│   ├── 27_transport_scenario_explanation.csv
│   ├── 28_proxy_n1_all_normatives_results.csv
│   └── 00_quality_checks.csv
│
├── src/
│   ├── features.py
│   ├── model.py
│   ├── synthetic_config.py
│   ├── synthetic_0409303.py
│   ├── calculation_layer.py
│   ├── bank_aggregation.py
│   ├── scenarios.py
│   ├── reporting.py
│   └── validation.py
│
├── train_model.py
├── run_pipeline.py
└── README.md
```

Фактическая структура может отличаться по названиям файлов, но логика проекта остаётся такой же: отдельно модельный контур, отдельно downstream pipeline.

---

## 6. Установка окружения

Рекомендуется использовать отдельное виртуальное окружение.

```bash
python -m venv .venv
```

Активация на Windows:

```bash
.venv\Scripts\activate
```

Активация на macOS/Linux:

```bash
source .venv/bin/activate
```

Установка зависимостей:

```bash
pip install -r requirements.txt
```

Минимально необходимые библиотеки:

```text
pandas
numpy
scikit-learn
lightgbm
pyarrow
joblib
```

---

## 7. Входные данные

### 7.1. BKI-like данные

Для обучения PD-модели используются parquet-файлы кредитной истории:

```text
data/train_data_0.pq
data/train_data_1.pq
data/train_data_2.pq
```

Также используется target-файл:

```text
data/train_target.csv
```

Ожидаемые поля:

| Поле | Назначение |
|---|---|
| `id` | идентификатор клиента |
| `rn` | порядковый номер записи в кредитной истории |
| категориальные признаки | признаки кредитной истории |
| `flag` / `target_default` | целевая переменная дефолта |

BKI-like датасет используется только для обучения PD-модели. Он не содержит реальных ссуд, обеспечения, резервов и банковского капитала.

---

## 8. Запуск проекта

### 8.1. Шаг 1. Обучение PD-модели

```bash
python train_model.py
```

На этом этапе выполняется:

```text
BKI-like данные
→ feature engineering
→ LightGBM
→ isotonic calibration
→ PD-витрина
```

Основной результат:

```text
model_artifacts/01_pd_output.csv
```

Ключевые поля PD-витрины:

| Поле | Назначение |
|---|---|
| `client_id` | идентификатор клиента |
| `pd_raw` | некалиброванная вероятность дефолта |
| `pd_calibrated` | калиброванная вероятность дефолта |
| `target_default` | фактический target |
| `risk_bucket` | риск-бакет клиента |
| `risk_segment` | риск-сегмент клиента |

После обучения модель не нужно переобучать при каждом запуске downstream pipeline.

### 8.2. Шаг 2. Запуск downstream pipeline

```bash
python run_pipeline.py
```

На этом этапе используется уже готовая PD-витрина.

Pipeline выполняет:

```text
PD-витрина
→ synthetic 0409303-like слой
→ расчёт synthetic-ссуд
→ банковская агрегация
→ proxy-Н1.*
→ сценарный анализ
→ итоговые таблицы
```

---

## 9. Feature engineering

Исходные BKI-like данные содержат несколько записей на одного клиента. Поэтому перед обучением модели данные агрегируются до клиентского уровня.

Используются два типа признаков:

| Блок признаков | Логика |
|---|---|
| Долевые one-hot признаки | доля значений категориальных признаков в истории клиента |
| Признаки последней записи | последнее наблюдаемое состояние клиента |

Схема:

```text
категориальная кредитная история
→ one-hot encoding
→ агрегация по client_id
→ client-level feature table
```

---

## 10. PD-модель

Для оценки вероятности дефолта используется LightGBM binary classifier.

После обучения выполняется isotonic calibration.

Причина калибровки:

```text
для downstream-расчёта нужна не только сортировка клиентов по риску,
но и численно пригодная вероятность дефолта.
```

В downstream pipeline используется:

```text
pd_calibrated
```

а не `pd_raw`.

---

## 11. Synthetic 0409303-like слой

Synthetic 0409303-like слой создаётся из-за отсутствия реальных loan-level данных.

Он имитирует основные бизнес-объекты ссудной витрины:

| Объект | Роль |
|---|---|
| Заёмщик | связывает клиента с банком, сектором и размером компании |
| Договор | задаёт вид кредита, сумму, срок, ставку |
| Обеспечение | задаёт тип залога и принимаемую стоимость |
| Задолженность | формирует срочную и просроченную часть долга |
| Качество ссуды | связывает риск клиента с резервом и risk weight |
| Условные обязательства | добавляют внебалансовую часть риска |
| Качество обслуживания долга | отражает платёжное поведение synthetic-заёмщика |

Ключевой принцип:

```text
synthetic-ссуды не создаются полностью случайно;
они строятся вокруг pd_calibrated, target_default, risk_bucket и risk_segment.
```

Более рискованные клиенты чаще получают:

```text
более высокую вероятность просрочки;
более слабую proxy-категорию качества;
более высокую резервную нагрузку;
более высокий risk weight.
```

---

## 12. Вид кредита и продуктовая логика

Вид кредита является важным бизнес-механизмом.

Он влияет на:

```text
сумму договора;
срок договора;
назначение кредита;
тип обеспечения;
условные обязательства;
EAD;
резерв;
RWA.
```

Пример логики:

```text
лизинг / инвестиционный кредит
→ более длинный срок
→ более крупная сумма
→ материальное обеспечение
→ иной профиль EAD и LGD

оборотный кредит
→ другая структура срока и покрытия
→ другая нагрузка на RWA и резервы
```

---

## 13. Обеспечение

Блок обеспечения формирует:

```text
collateral_kind
collateral_value_rub
accepted_collateral_value_principal
accepted_collateral_value_interest
accepted_collateral_value_commitments
```

Бизнесовая логика:

```text
тип кредита
→ тип обеспечения
→ стоимость обеспечения
→ haircut
→ принимаемая стоимость обеспечения
```

Принимаемая стоимость обеспечения используется дальше для:

```text
расчёта резерва с учётом обеспечения;
расчёта collateral coverage;
расчёта LGD proxy;
transport shock.
```

---

## 14. Расчёт synthetic-ссуд

На уровне synthetic-ссуды рассчитываются показатели, необходимые для банковской агрегации.

Ключевые показатели:

| Показатель | Назначение |
|---|---|
| `EAD_proxy` | задолженность под риском |
| `quality_category` | proxy-категория качества |
| `actual_reserve` | synthetic-фактически сформированный резерв |
| `risk_weight_proxy` | proxy-risk weight |
| `rwa_credit` | RWA по балансовым требованиям |
| `rwa_commitment` | RWA по условным обязательствам |
| `risk_addon_amount` | proxy-надбавка к риску |
| `lgd_proxy` | вспомогательная оценка потерь при дефолте |
| `el_model` | expected loss как аналитический показатель |

EAD считается как:

```text
EAD_proxy = principal_current + principal_overdue
```

Основная цепочка расчёта:

```text
PD / просрочка / проблемные признаки
→ proxy-категория качества
→ reserve rate / risk weight / addon rate
→ резерв / RWA / надбавки
```

Expected loss считается как:

```text
EL_model = PD × LGD_proxy × EAD_proxy
```

Но `EL_model` не является прямым входом proxy-Н1.*. Он используется как аналитический показатель кредитного риска.

---

## 15. Банковские профили

В PoC используются пять synthetic-профилей банков:

| Банк | Смысл |
|---|---|
| `Bank_1_Conservative` | консервативный банк с высоким запасом капитала |
| `Bank_2_TransportHeavy` | банк с концентрацией в транспортном секторе |
| `Bank_3_Corporate` | корпоративный банк |
| `Bank_4_RetailRisk` | банк с более рискованным портфелем |
| `Bank_5_WeakCapital` | банк со слабым стартовым капиталом |

Банковский профиль задаёт:

```text
размер активов;
структуру портфеля;
долю транспортного сектора;
стартовый proxy-Н1.0;
структуру капитала;
операционный риск;
рыночный риск.
```

---

## 16. Банковская агрегация

После расчёта synthetic-ссуд показатели агрегируются на уровень банка.

Агрегируются:

```text
EAD;
резервы;
RWA по ссудам;
RWA по условным обязательствам;
risk addons;
transport EAD;
problem EAD.
```

После агрегации формируются компоненты proxy-знаменателя Н1.*.

---

## 17. Proxy-Н1.*

В PoC proxy-норматив рассчитывается как:

```text
Н1_proxy = Capital_proxy / Denominator_proxy × 100
```

Капитал K0 калибруется от заданного стартового уровня proxy-Н1.0:

```text
K0_before = denominator_0 × target_N1_0_before / 100
```

Знаменатель не задаётся одним произвольным числом. Он собирается из агрегированных компонент:

```text
RWA по корпоративным требованиям;
RWA по МСП;
RWA по условным обязательствам;
прочие активы;
risk addons;
операционный риск;
рыночный риск;
problem assets component.
```

Важно:

```text
PoC не является полным нормативным расчётом по 220-И.
Он воспроизводит экономическую структуру передачи кредитного риска в Н1.*.
```

---

## 18. Сценарный слой

Сценарный слой пересчитывает состояние synthetic-портфеля при стрессовых условиях.

Доступные сценарии:

| Сценарий | Смысл |
|---|---|
| `base` | базовый расчёт без стрессового ухудшения |
| `moderate_macro` | умеренный макроэкономический стресс |
| `transport_shock` | отраслевой стресс транспортного сектора |
| `severe_macro` | сильный макроэкономический стресс |

В макросценариях ухудшаются PD и LGD.

В `transport_shock` дополнительно ухудшаются параметры транспортных synthetic-ссуд:

```text
overdue_share;
debt_service_quality;
accepted_collateral_value;
quality_category;
reserve;
RWA;
risk addons.
```

Сценарный эффект проходит через два канала:

```text
1. Резервно-капитальный канал:
   рост сценарного резерва
   → additional reserve
   → снижение капитала

2. Канал знаменателя:
   рост RWA и risk addons
   → рост denominator
```

Итог:

```text
капитал снижается
+
знаменатель растёт
→ proxy-Н1.* ухудшается
```

---

## 19. Основные выходные таблицы

### 19.1. PD output

```text
model_artifacts/01_pd_output.csv
```

Содержит calibrated PD и риск-сегменты клиентов.

### 19.2. Base N1 components

```text
synthetic_output/12_base_n1_components.csv
```

Содержит стартовое bank-level состояние:

```text
EAD;
резервы;
RWA;
denominator;
K0/K1/K2;
N1_0_before;
N1_1_before;
N1_2_before.
```

### 19.3. N1.0 results

```text
synthetic_output/20_n1_0_results_for_coursework_updated.csv
```

Содержит итоговый proxy-Н1.0 по банкам и сценариям.

Ключевые поля:

```text
bank_id
bank_label
bank_profile
N1_0_before
N1_0_base
N1_0_moderate_macro
N1_0_transport_shock
N1_0_severe_macro
min_n1_0_in_stress
violates_minimum_n1_0
```

### 19.4. Reserve and capital impact

```text
synthetic_output/21_reserve_capital_impact_for_coursework_updated.csv
```

Содержит влияние сценариев на резервы и капитал.

Ключевые поля:

```text
bank_id
scenario_name
actual_reserve_base
reserve_scenario_with_collateral
additional_reserve
capital_reduction
K0_total_capital_before
K0_total_capital_after
N1_0_before
N1_0_after
```

### 19.5. Transport scenario explanation

```text
synthetic_output/27_transport_scenario_explanation.csv
```

Используется для объяснения транспортного сценария.

### 19.6. All normatives results

```text
synthetic_output/28_proxy_n1_all_normatives_results.csv
```

Содержит результаты по proxy-Н1.0, proxy-Н1.1 и proxy-Н1.2.

### 19.7. Quality checks

```text
synthetic_output/00_quality_checks.csv
```

Содержит проверки корректности pipeline.

---

## 20. Quality checks

Pipeline проверяет:

| Проверка | Смысл |
|---|---|
| PD output columns | есть нужные поля PD-витрины |
| No missing calibrated PD | нет пропусков в `pd_calibrated` |
| PD range | PD находится в диапазоне [0; 1] |
| Compact N1 columns | есть ключевые поля proxy-Н1.0 |
| All scenarios present | рассчитаны все сценарии |
| Source mapping available | есть mapping источников и статусов полей |
| Severe not softer than moderate | severe-сценарий не мягче moderate |

Пример успешного результата:

```text
PD output columns, OK
No missing calibrated PD, OK
PD range, OK
Compact N1 columns, OK
All scenarios present, OK
Source mapping available, OK
Severe not softer than moderate, OK
```

---

## 21. Интерпретация результатов

Главный результат PoC — не точное значение Н1.* конкретного банка, а демонстрация механизма:

```text
ухудшение качества synthetic-ссуд
→ рост резервов
→ снижение капитала
→ рост RWA и risk addons
→ рост знаменателя
→ снижение proxy-Н1.*
```

Результаты показывают разные типы уязвимости:

| Банк | Основная уязвимость |
|---|---|
| `Bank_1_Conservative` | сохраняет запас капитала |
| `Bank_2_TransportHeavy` | чувствителен к транспортному шоку |
| `Bank_3_Corporate` | умеренно чувствителен к стрессу |
| `Bank_4_RetailRisk` | уязвим в severe macro |
| `Bank_5_WeakCapital` | уязвим уже в moderate macro |

---

## 22. Source-driven подход

Проект реализован в source-driven логике.

Это означает, что содержательные предположения вынесены из кода в CSV-конфигурации:

```text
банковские профили;
секторная структура портфеля;
продуктовый микс;
параметры обеспечения;
ставки резервирования;
risk weights;
risk addons;
сценарные параметры.
```

Код выполняет роль расчётного движка, применяющего эти предположения к данным.

Преимущества:

```text
бизнес-логика прозрачна;
параметры можно менять без переписывания кода;
сценарии можно запускать повторно без переобучения модели;
происхождение полей фиксируется через source_mapping.
```

---

## 23. Ограничения

Проект имеет демонстрационный характер.

Основные ограничения:

1. PD-модель является client-level, а не loan-level.
2. Ссудный слой synthetic, а не реальная витрина `loan_id × report_date`.
3. Резервы рассчитываются proxy-логикой, а не полноценной методологией 590-П.
4. Proxy-Н1.* не является полным расчётом по 220-И.
5. Сценарии задаются экспертно, а не эконометрически.
6. Управленческие действия банка не моделируются.
7. Synthetic-банки не соответствуют реальным кредитным организациям.
8. Результаты нельзя использовать как оценку фактической устойчивости реальных банков.

---

## 24. Переход к промышленной системе

Для перехода от PoC к промышленной системе необходимо заменить synthetic/proxy-компоненты реальными данными и валидированными моделями.

Ключевые направления развития:

| Компонент | Что нужно сделать |
|---|---|
| Данные | перейти к реальной ссудной витрине `loan_id × report_date` |
| Модель риска | перейти от client-level PD к loan-level PD/LGD/EAD |
| Резервы | реализовать полный расчёт по нормативной методологии |
| RWA и Н1.* | реализовать полноценный нормативный модуль |
| Сценарии | связать стресс-параметры с макро- и отраслевыми данными |
| Реакция банка | добавить докапитализацию, изменение выдач, продажу активов |
| Governance | добавить контроль версий данных, моделей, конфигов и сценариев |

---

## 25. Быстрый порядок работы

Полный запуск проекта:

```bash
# 1. Активировать окружение
.venv\Scripts\activate

# 2. Обучить модель
python train_model.py

# 3. Запустить downstream pipeline
python run_pipeline.py

# 4. Проверить quality checks
# открыть synthetic_output/00_quality_checks.csv

# 5. Использовать итоговые таблицы для курсовой
# synthetic_output/20_n1_0_results_for_coursework_updated.csv
# synthetic_output/21_reserve_capital_impact_for_coursework_updated.csv
# synthetic_output/28_proxy_n1_all_normatives_results.csv
```

---

## 26. Главные файлы для курсовой

Для текста курсовой наиболее важны:

```text
model_artifacts/model_metrics.csv
synthetic_output/00_quality_checks.csv
synthetic_output/20_n1_0_results_for_coursework_updated.csv
synthetic_output/21_reserve_capital_impact_for_coursework_updated.csv
synthetic_output/27_transport_scenario_explanation.csv
synthetic_output/28_proxy_n1_all_normatives_results.csv
synthetic_config/source_mapping.csv
```

---

## 27. Краткое резюме

Этот проект демонстрирует архитектуру цифрового двойника кредитного риска.

Он показывает, как:

```text
calibrated PD
→ synthetic-ссуда
→ proxy-резерв
→ RWA
→ капитал и denominator
→ proxy-Н1.*
→ стресс-сценарий
```

Проект не является промышленной банковской системой и не рассчитывает реальные нормативы. Его ценность состоит в том, что он формализует и реализует воспроизводимую цепочку передачи кредитного риска от уровня клиента к уровню банковской устойчивости.
