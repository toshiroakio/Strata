# V100: оценка архитектурных идей JetBrains-Hardware/Strata

Дата проверки: 2026-12-22  
Исходная точка ветки: `42ead96c338ba41565c5e4e6aca5a086f3aa94d7`  
Режим: анализ интерфейсов и архитектуры; CUDA-ядра upstream не переносились.  
Референс: [JetBrains-Hardware/Strata](https://github.com/JetBrains-Hardware/Strata), прежде всего [docs/DETAILS.md](https://github.com/JetBrains-Hardware/Strata/blob/main/docs/DETAILS.md), [engine/src/q4lite/q4_attn.cu](https://github.com/JetBrains-Hardware/Strata/blob/main/engine/src/q4lite/q4_attn.cu) и [engine/src/q4lite/q4_radix_arena.hpp](https://github.com/JetBrains-Hardware/Strata/blob/main/engine/src/q4lite/q4_radix_arena.hpp).

## Краткий вывод

Самые перспективные для стенда 4×V100 темы — не перенос новых ядер, а аккуратное использование уже имеющихся слоёв RAM/SSD и перекрытие миграции экспертов с вычислением. При этом async D2H и значительная часть KV-механики уже есть в форке; их надо сначала измерить и проверить границы, а не дублировать. Полная GPU-резидентность PLE FP8 и полные RAM shadow-копии не выглядят хорошим первым шагом при дефиците host RAM.

| Идея | Что найдено в upstream | Покрытие форком | Оценка для 4×V100 |
|---|---|---|---|
| KVQ / KV quantization | Форматы KV плюс бюджетный выбор и CoW radix pages; отдельный тип/публичный формат с именем `KVQ` в просмотренных исходниках не подтверждён | Основные форматы и radix arena уже есть; shared pool поддерживает более узкий набор | Средний потенциал как интеграция существующих форматов; новый codec не обоснован |
| Resident FP8 | FP8 в PLE и KV; PLE в описанном пути читается с SSD напрямую, а не целиком держится в VRAM | PLE FP8 packer/reader и KV FP8-путь есть | Частичная hot-residency может помочь, полная резидентность 51.2 GB таблицы — не первый кандидат |
| RAM shadow pools | Резидентные RAM-эксперты и host/SSD-tier, но отдельного универсального «shadow pool» контракта не обнаружено | Elastic RAM arena, SSD ring и BW LRU уже реализуют близкие механизмы | Высокий потенциал только для небольшого ограниченного hot set; полный дубликат усугубит RAM-дефицит |
| Async D2H | Перекрытие копирования с вычислением через отдельный stream/events | В `q4_elastic.cu` уже есть многошаговый async demote/promote state machine; MTP D2H местами синхронен | Высокая ценность там, где ещё есть host wait; повторная реализация elastic-пути не нужна |
| DFlash2 Q4_0 selector / adaptation | Q4_0-кодбуки selector экономят память; upstream DETAILS описывает уменьшение примерно на 174 MiB при сохранении drafts/text | У форка есть packer/convert-selector; матрица V100 описана, но указанный runner не найден | Никакого рейтинга без кириллической матрицы фичи 10 |

## 1. KVQ codec / quantized KV

### Что делает идея

В проверенных исходниках JetBrains-Hardware/Strata не удалось подтвердить отдельный тип или самостоятельный публичный интерфейс с именем `KVQ`. Ближайшая фактическая реализация — набор форматов KV в `q4_attn.cu` и управление размером/страницами в `q4_radix_arena.hpp`:

- форматы attention KV включают FP16, INT8, FP8, K8V4, Q4_0 и Seal4/Seal2 (с учётом того, какие варианты собраны);
- Q4_0 использует вращение K/V перед 4-битным кодированием; K8V4 оставляет K в INT8, а V хранит в rotated Q4_0;
- radix arena группирует KV в 64-token macro-pages (16 QSA-страниц по 4 token), использует refcount и FNV-1a-хеш префикса для CoW-разделения одинаковых prompt-prefix между слотами;
- в fast-режиме arena может понижать формат по бюджету памяти (FP16 → INT8 → Q4_0), не повышая точность автоматически.

Это следует рассматривать как quantized KV + paged/CoW allocator, а не как доказательство существования ещё одного независимого «KVQ» codec.

### Покрытие форком

- `engine/src/q4lite/q4_attn.cu` уже разбирает `fp16`, `int8`, `fp8`, `k8v4`, `q4_0`, `seal4`, `seal2`; размер пула и append/dispatched kernels зависят от выбранного формата.
- `engine/src/q4lite/q4_radix_arena.hpp` в форке и в просмотренном JetBrains-Hardware/Strata имеет одинаковый blob SHA `fb9c03dc294fde74954f502d764842f166185402`: radix pages, CoW-prefix cache и budget-based format selection уже присутствуют в форке.
- `engine/src/core/shared_kv_pool.cpp` реализует разделяемый arena/page-table и prefix CoW, но явные ветви раскладки в нём уже: hybrid, Q4, INT8 и FP16 fallback. Это не полное зеркальное покрытие всех форматов q4lite: отдельная раскладка FP8/Seal в shared pool не обнаружена.
- `engine/src/core/layer.cpp` связывает формат KV, размер state и host-backed/lazy режимы; новая отдельная система KV-страниц поверх этого пока не нужна.

### Вывод для 4×V100

Потенциальный выигрыш — вместимость контекста и/или числа слотов за счёт Q4/K8V4 и повторного использования одинаковых префиксов, а не увеличение сырой пропускной способности GPU. Но radix allocator уже есть, а перенос точных kernel-путей с более новых архитектур не нужен и не допускается. На V100 следует отдельно проверить качество форматов и реальную выгоду при конкретных head_dim/context; значения с других GPU нельзя считать доказательством для sm_70.

**Решение:** не добавлять второй codec/allocator. Возможный узкий follow-up после замеров — проверить недостающее форматное покрытие shared-KV pool, не меняя defaults.

## 2. Resident FP8

### Что делает идея и что именно здесь «resident»

В upstream есть как минимум два разных FP8 направления, которые нельзя смешивать:

1. **PLE FP8 E4M3.** Packer хранит исходные байты таблицы Qwen в GGUF-тензоре типа I8 с метаданными `strata.ple.format=f8_e4m3` и scale. Таблица из 320,001,536 строк по 160 байт занимает 51.2 GB.
2. **KV FP8.** Attention KV может использовать `kKvFp8`; это отдельная от PLE таблицы кодировка.

В upstream DETAILS PLE описан как SSD-backed/direct-I/O путь: таблица читается unbuffered с накопителя; это не подтверждает полную GPU-резидентность всей таблицы. Документ также приводит измерения качества PLE FP8 относительно BF16 (средняя ошибка строки около 2.64%, mean KL около 0.0128 в указанной upstream-выборке); эти числа не являются тестом на V100.

### Покрытие форком

- `terminal/tools/ple_fp8_pack.py` уже упаковывает PLE FP8 E4M3 без декодирования/округления исходных байтов.
- `engine/src/ngram/ple_reader.cpp` и `ple_reader.hpp` имеют переменный `row_bytes` (включая 160-байтовую FP8-строку), unbuffered read, row cache и worker/read pipeline.
- `engine/src/q4lite/q4_attn.cu` уже содержит `kKvFp8` и проверяет `kKvFp8Built`; это KV FP8, а не доказательство резидентного PLE.
- Отдельного пути, который целиком копирует 51.2 GB PLE в VRAM и распределяет его по четырём GPU, в просмотренных файлах не обнаружено.

### Вывод для 4×V100

Полная PLE-резидентность — плохой старт: 51.2 GB не помещаются на один V100, а распределение по четырём устройствам потребовало бы отдельного шардинга/маршрутизации lookup и съело бы значительную часть VRAM под модель/KV. Суммарная память четырёх карт не эквивалентна единому локальному пулу. При дефиците RAM не следует также материализовывать всю FP8-таблицу в host RAM.

Более разумная гипотеза — небольшой bounded hot-row cache или частичный VRAM-cache наиболее часто используемых PLE-строк поверх существующего reader. Но сначала нужно измерить cache hit-rate и stalls на конкретной таблице; новая система сейчас не оправдана.

**Решение:** считать FP8 упаковку/чтение уже покрытыми; полную «resident FP8» не реализовывать. Частичный hot tier оставить гипотезой для отдельного измерительного шага.

## 3. RAM shadow pools

### Что делает идея

Под «shadow pool» здесь разумно понимать host-side копии/слоты для экспертных весов, чтобы вытесненный из VRAM эксперт оставался доступным из RAM и мог быть загружен обратно без чтения SSD. Это не то же самое, что временный pinned bounce buffer: shadow pool должен сохранять действующую копию или backing slot между окнами вычисления.

### Покрытие форком

- `engine/src/q4lite/q4_elastic.cu` уже имеет host RAM arena для непоместившихся в VRAM экспертов и отдельный SSD tier/ring для тех, кому не хватило RAM.
- В том же файле async swap-path использует staging buffer и пары A/B; D2H вытесняемого эксперта предшествует H2D продвижения горячего эксперта.
- `engine/src/q4lite/q4_lru_bw.cu` поддерживает bounded LRU-слоты для host-tier экспертов, обновляет effective slab pointers, а при превышении размера LRU не ломает запрос — переполнение идёт прямым host read.
- `engine/src/mgpu/placement.cpp` уже распределяет экспертов по GPU/RAM/SSD и ведёт единый `ram_left` от `host_ram_budget` на весь план, а не независимый полный бюджет для каждой карты.

### Вывод для 4×V100

Это одна из наиболее полезных архитектурных тем, потому что она позволяет удерживать горячие веса в host RAM и избегать повторных SSD-чтений. Но «скопировать все VRAM-эксперты в RAM» при текущем дефиците памяти нельзя считать безопасной стратегией: дубликаты ухудшат конкуренцию с pinned KV, conversation cache и ОС.

Полезен только bounded pool: общий host-RAM budget для четырёх GPU, небольшой pinned staging ring на карту, лимит in-flight bytes, fallback на существующий SSD tier. Не резервировать по полному shadow-копированию на каждую карту.

**Решение:** не создавать новый независимый RAM pool; исследовать и, если нужно, настраивать общий budget/eviction и наблюдаемость уже имеющихся elastic/LRU tiers.

## 4. Async D2H

### Что делает идея

Вытесняемый эксперт копируется из VRAM в host memory через отдельный CUDA stream. Пока D2H/H2D передача выполняется, compute stream может закончить независимую работу. Без закреплённого host buffer `cudaMemcpyAsync` может фактически превратиться в синхронное копирование через внутренний bounce buffer, поэтому жизненный цикл staging memory и events является частью контракта.

### Покрытие форком

- `engine/src/q4lite/q4_elastic.cu` уже содержит async state machine `Idle → UsageInFlight → DemoteCopy → PromoteCopy → FinalizeA`, отдельный `promo_stream`, CUDA events и список ограниченных swap-pairs (до 8). Demote делает `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, promo_stream)`; promote — обратный H2D. Публикация новых expert pointers происходит после подтверждения нужного event.
- В коде предусмотрен quiet/drain fallback, который завершает незаконченные swaps до освобождения/переиспользования состояний.
- `engine/src/q4lite/q4_mtp.cu` также использует async D2H для argmax/report, но затем синхронизирует stream перед чтением host результата. Это корректно, однако почти не перекрывает именно host-consumption latency.
- Следовательно, в elastic expert path идея уже реализована; в MTP и соседних host-visible результатах остаются отдельные точки, где D2H заканчивается немедленным sync.

### Вывод для 4×V100

Потенциал высокий там, где profile показывает паузы на перемещении экспертов между RAM и VRAM. Но сначала нужен профиль: если узкое место — пропускная способность host RAM/PCIe или конкуренция за pinned pages, добавление новых потоков ухудшит ситуацию. Для 4 GPU важны лимиты суммарных bytes in flight и отсутствие гонок за host backing slot.

**Решение:** не переносить внешний код и не переписывать elastic state machine. Кандидат на будущий узкий follow-up — измерить MTP/report D2H sync и отдельно оценить стоимость передачи без изменения defaults.

## 5. DFlash2 Q4_0 selector / adaptation

Upstream DETAILS описывает DFlash2 selector: две selector codebook-таблицы могут быть сохранены как Q4_0; в документе указано уменьшение graphics memory примерно на 174 MiB при тех же drafts и тексте. Это уменьшение веса selector, а не ускорение CUDA-ядра само по себе. Для adaptive confidence/acceptance нужны отдельные quality/latency сравнения; нельзя считать рост draft acceptance достаточным критерием корректности.

В форке уже есть `terminal/tools/dflash2_pack.py` с `--q4_0-selector` и `--convert-selector`; converter меняет BF16 selector codebooks на Q4_0, оставляя остальной pack прежним. Это значит, что упаковочный механизм частично покрыт.

**Ограничение проверки:** в закреплённом base SHA `42ead96c...` файл `bench/v100/dflash2_ru_matrix_run.py` не найден (также не найден одноимённый runner в `terminal/tools/`). Найдена только методическая запись `docs/research/V100_DFLASH2_RU_MATRIX.md`: в ней прямо указано, что V100 inference-run не выполнялся, а community reference — Tesla P40 sm_61, не Volta sm_70. Поэтому здесь не сравниваются DFlash2 arms, не оцениваются selector/adaptation quality и не приводятся показатели скорости. После появления runner фичи 10 использовать только его исходную кириллическую матрицу; неподдерживаемые cells помечать unsupported, а не приближать другим путём.

## Приоритеты и что не сделано

1. **Первым** изучать bounded RAM/SSD tier и измерения stalls на реальном стенде: это лучше всего соответствует RAM-дефициту и уже встроено в архитектуру форка.
2. **Вторым** измерить места, где async D2H заканчивается немедленным sync; elastic async state machine не дублировать.
3. KVQ/radix и FP8 packing считать преимущественно покрытыми; искать только конкретные пробелы в shared-KV layout.
4. DFlash2 выводы отложить до runner фичи 10.

Не выполнялись CUDA/host benchmarks, не собирались kernels, не проверялись accuracy/throughput на V100, не изменялись production dispatch или defaults. Ядерные реализации JetBrains для sm_80/86/89/90 не переносились.

## Ссылки на проверенные участки

- Upstream [DETAILS.md](https://github.com/JetBrains-Hardware/Strata/blob/main/docs/DETAILS.md), [q4_attn.cu](https://github.com/JetBrains-Hardware/Strata/blob/main/engine/src/q4lite/q4_attn.cu), [q4_radix_arena.hpp](https://github.com/JetBrains-Hardware/Strata/blob/main/engine/src/q4lite/q4_radix_arena.hpp).
- Fork at base SHA: [shared_kv_pool.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/core/shared_kv_pool.cpp), [layer.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/core/layer.cpp), [q4_radix_arena.hpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_radix_arena.hpp), [q4_attn.cu](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_attn.cu), [PLE FP8 packer](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/terminal/tools/ple_fp8_pack.py), [DFlash2 packer](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/terminal/tools/dflash2_pack.py), [V100 DFlash2 matrix notes](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/docs/research/V100_DFLASH2_RU_MATRIX.md).
