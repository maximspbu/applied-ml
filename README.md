# Прикладные задачи машинного обучения

Домашние задания по курсу. Каждое задание лежит в своей папке и сдаётся отдельной веткой с pull request в `main`.

| # | Задание | Папка | Ветка |
|---|---|---|---|
| 1 | Дообучение предобученных моделей | [`hw1_finetuning`](https://github.com/maximspbu/applied-ml/tree/hw1_finetuning/hw1_finetuning) | `hw1_finetuning` |
| 2 | Агрегация асессорских оценок | [`hw2_crowd_aggregation`](https://github.com/maximspbu/applied-ml/tree/hw2_crowd_aggregation/hw2_crowd_aggregation) | `hw2_crowd_aggregation` |
| 3 | Квантизация векторов | [`hw3_quantization`](https://github.com/maximspbu/applied-ml/tree/hw3_quantization/hw3_quantization) | `hw3_quantization` |
| 4 | Разметка датасета с помощью LLM | [`hw4_llm_labeling`](https://github.com/maximspbu/applied-ml/tree/hw4_llm_labeling/hw4_llm_labeling) | `hw4_llm_labeling` |

Ссылки ведут в ветку соответствующего задания на GitHub. Локально выполните `git switch <ветка>`.

## ДЗ #1. Дообучение предобученных моделей

**Условие.** Найти датасет и согласовать его. Обучить минимум две разные архитектуры, используя:

- итеративную аугментацию;
- итеративную разморозку слоёв с адаптивным learning rate;
- псевдоразметку.

**Решение** — [`hw1_finetuning/hw1_finetuning.ipynb`](https://github.com/maximspbu/applied-ml/blob/hw1_finetuning/hw1_finetuning/hw1_finetuning.ipynb).

- Датасет: [EuroSAT RGB](https://github.com/phelber/EuroSAT) — 27 000 спутниковых снимков 64×64, 10 классов. В эксперименте часть обучающих снимков считается неразмеченной для проверки псевдоразметки.
- Архитектуры (`timm`): свёрточная ConvNeXt V2 Atto и трансформер ViT-Tiny/16.
- Итеративная разморозка: 5 групп слоёв размораживаются от головы к входу, у каждой группы свой lr (layer-wise decay), внутри этапа — warmup и снижение lr на плато.
- Итеративная аугментация: жадный подбор аугментаций по валидации и расписание, усиливающее аугментации от этапа к этапу.
- Псевдоразметка: несколько раундов, в каждом в обучение добавляются самые уверенные предсказания по неразмеченному пулу (квота на класс), ученик обучается заново.
- Сравнение с полным дообучением всех слоёв с подобранным lr. В расширенном протоколе сравнение повторяется с несколькими seed.

## ДЗ #2. Агрегация асессорских оценок

**Условие.** Сгенерировать или найти датасет асессорских оценок. Посчитать по нему статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid-Skene, замерить качество, сделать выводы.

**Решение** — [`hw2_crowd_aggregation/hw2_crowd_aggregation.ipynb`](https://github.com/maximspbu/applied-ml/blob/hw2_crowd_aggregation/hw2_crowd_aggregation/hw2_crowd_aggregation.ipynb).

- Генератор краудсорсингового проекта (оценка релевантности 1–5): типы исполнителей с матрицами ошибок, сложность заданий с коррелированными ошибками, лог-нормальная активность, динамическое перекрытие, контрольные задания.
- Статистики синтетики сравниваются с реальным датасетом [Toloka Relevance-5](https://github.com/Toloka/crowd-kit) (1,1 млн оценок).
- Методы реализованы с нуля в пакете `crowd`: MV, WMV с весами по согласию и по контрольным заданиям, Dawid-Skene (EM с априорным распределением Дирихле), Dawid-Skene с контрольными заданиями. Реализация DS сверена с `crowd-kit` в тестах.
- Качество на синтетике (несколько симуляций) и на Relevance-5, эксперименты с перекрытием, долей спамеров и числом оценок на исполнителя.

## ДЗ #3. Квантизация векторов

Взять случайные векторы, эмбеддинги текстов с выраженными тематическими группами и случайные центры кластеров с шумом. Для каждого набора применить Product, Additive и Tree Quantization. Сравнить ошибки восстановления и сделать выводы.

Решение в [`hw3_quantization/hw3_quantization.ipynb`](https://github.com/maximspbu/applied-ml/blob/hw3_quantization/hw3_quantization/hw3_quantization.ipynb). Материалы [Product Quantization](https://inria.hal.science/inria-00514462), [Additive Quantization](https://openaccess.thecvf.com/content_cvpr_2014/papers/Babenko_Additive_Quantization_for_2014_CVPR_paper.pdf) и [Tree Quantization](https://openaccess.thecvf.com/content_cvpr_2015/papers/Babenko_Tree_Quantization_for_2015_CVPR_paper.pdf).

## ДЗ #4. Разметка датасета с помощью LLM

Выбрать задачу разметки и собрать небольшой вручную размеченный бенчмарк. Сравнить влияние английского запроса, обвязок вроде Ponytail, времени суток и нагрузки на сервер, выбора модели по цене и качеству и автотюнинга GEPA. Для каждого варианта измерить качество, время и токены. За дополнительные подходы предусмотрены бонусные баллы.

Решение и инструкция запуска в [`hw4_llm_labeling/README.md`](https://github.com/maximspbu/applied-ml/blob/hw4_llm_labeling/hw4_llm_labeling/README.md).

## Запуск

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Данные скачиваются в `data/` при первом запуске ноутбука и в git не попадают. Ноутбуки запускаются из папок заданий.

Тесты запускаются из папки задания:

```bash
(cd hw2_crowd_aggregation && python -m pytest)
(cd hw1_finetuning && python -m pytest)
```

Стиль кода (настройки в `ruff.toml`):

```bash
ruff check . && ruff format --check .
```

В ДЗ #1 ноутбук по умолчанию запускает компактный эксперимент. `HW1_FULL=1` включает расширенный протокол для GPU, а `HW1_SMOKE_TEST=1` — короткую проверку кода. У ДЗ #3 и #4 свои списки зависимостей в папках заданий.

## Лицензия

[MIT](LICENSE)
