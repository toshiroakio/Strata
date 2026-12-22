# V100: концепты Hardin22 / Strata-DualGPU

Дата проверки: 2026-12-22  
Исходная точка ветки: `42ead96c338ba41565c5e4e6aca5a086f3aa94d7`  
Режим: архитектурная оценка и методика проверки; код донора не переносился, стендовые замеры не выполнялись.  
Референс: [Hardin22/Strata-DualGPU](https://github.com/Hardin22/Strata-DualGPU), в частности [README](https://github.com/Hardin22/Strata-DualGPU/blob/main/README.md) и [docs/DUAL_GPU.md](https://github.com/Hardin22/Strata-DualGPU/blob/main/docs/DUAL_GPU.md).

## Вывод

Главная идея донора — не «дублировать все веса в RAM», а обеспечить согласованный RAM backing для экспертов каждого GPU-stage и перемещать между RAM и VRAM только ограниченный набор горячих/холодных экспертов. Асинхронная миграция разбивается на стадии и выполняется между вычислительными окнами; указатели на экспертов публикуются только после завершения копирования и подтверждения, что старый слот больше не используется.

В форке уже существуют почти все необходимые строительные блоки: RAM/SSD expert tiers и async demote/promote в `q4_elastic.cu`, дополнительные bounded LRU-слоты в `q4_lru_bw.cu`, глобальный RAM budget в `mgpu/placement.cpp`, выбор P2P versus host-staged в `transport_choice.cpp`, link discovery в `pcie_link.cpp` и NCCL collectives в `tp/nccl_session.cpp`. Поэтому предпочтителен не перенос 0.1.38, а проверка межкомпонентного контракта и лимитов памяти.

## 1. Что именно показал донор — и чего эти результаты не доказывают

README донора явно указывает базу Strata 0.1.38. Описанная проверенная система — одна Windows-машина с RTX 5080 16 GB и RTX 4060 Ti 16 GB, PCIe 4.0 x4 для второй карты, 32 GB RAM и моделью Swift 1.5 IQ2_XS при контексте 256K. Это существенно отличается от 4×V100 SXM2 и не является измерением для Volta.

В `docs/DUAL_GPU.md` описаны три релевантных механизма:

1. **Resident RAM на layer split.** Каждая stage исключает собственный VRAM expert cache из host-копии; оставшиеся эксперты копируются в RAM в порядке горячести до исчерпания общего бюджета. То, что не влезло, должно оставаться в SSD-tier, а не приводить к неконтролируемой аллокации.
2. **Асинхронная адаптация.** У донора блокирующая версия adaptive swaps синхронизировала stream для возврата вытесняемых весов в RAM и затем загружала новые из pageable RAM. В `--adapt-async 1` работа разделена на четыре шага на job thread и продвигается между окнами. Слот VRAM переписывается после того, как прежний эксперт больше не запланирован для GPU; RAM-слот — после того, как новый эксперт уже стал резидентным.
3. **Сокращение межстадийных ожиданий.** GPU-stage передают готовность через флаг в mapped pinned memory; обе graph-последовательности запускаются, не ожидая host sync между ними. Отдельно описан pipeline соседних decode windows с MTP teacher-forced chain и восстановлением состояния при отклонении предположения.

В README и `docs/DUAL_GPU.md` приведены результаты только на указанном desktop setup. Упомянутые там размеры RAM-копии, времена swap-round, меж-GPU latency и speedup нельзя переносить на V100 SXM2: отличаются GPU, топология, CUDA/driver, PCIe/NVLink и host RAM. Ни один такой показатель в этом отчёте не используется как прогноз для целевого стенда.

## 2. Как это уже устроено в форке

### `q4_mtp.cu / q4_mtp.hpp`

MTP — потребитель результатов вычислений и speculative draft/verify, а не общий менеджер host backing экспертов. В `q4_mtp.cu` есть D2H для argmax и report buffers с последующим `cudaStreamSynchronize` перед чтением результата CPU. Это корректный lifetime barrier, но синхронная точка может ограничивать перекрытие host work с GPU work.

Что заимствовать из донора: правило «не ждать завершения всего swap в критическом окне» и продвижение подготовительных задач между окнами. Не следует помещать владение RAM expert slots внутрь MTP: MTP не является владельцем слоёв и экспертных адресов. Любое дальнейшее перекрытие MTP D2H требует отдельного анализа буфера результата, event/lifetime и места, где host действительно должен прочитать report.

### `q4_mtp_bw.cu`

Файл содержит BW/q4 пути для MTP shortlist и подготовку Q4 представления/ID map. Это оптимизация head/shortlist, а не RAM tier для MoE experts. Встраивать туда общий RAM expert allocator было бы смешением уровней ответственности. Возможная связь с миграцией только косвенная: MTP и target должны видеть согласованное состояние экспертов/указателей при speculative execution и rollback.

### `q4_elastic.cu` — основной интеграционный узел

Это ближайший аналог donor `--adapt-async`:

- Elastic tier уже содержит host RAM arena для экспертов и SSD tier с ring-слотами для хвоста, не поместившегося в RAM.
- В async-пути есть отдельный `promo_stream`, CUDA events и state machine `Idle → UsageInFlight → DemoteCopy → PromoteCopy → FinalizeA`.
- Список активных пар ограничен `kMaxAsyncSwaps`; D2H выгружает эксперт из VRAM в staging buffer, затем H2D загружает горячий эксперт из RAM в VRAM. Effective pointers обновляются после completion event.
- `drain_async` нужен как безопасный путь завершения/ошибки перед teardown или принудительной синхронизацией.
- Async путь opt-in через существующий switch; defaults менять для этого исследования не требуется.

Ключевое правило донора о владении слотами уже отражено в таком state machine: нельзя переиспользовать VRAM slot до завершения вычисления, которое могло читать старый эксперт; нельзя отдавать RAM slot до завершения D2H, иначе backing bytes будут перезаписаны раньше, чем станут доступны.

**Вывод:** не создавать параллельный async manager и не переносить donor thread/state machine. Сначала проверить, что текущий elastic state machine одинаково безопасен при нескольких GPU-stage и при общей host-memory pressure.

### `q4_lru_bw.cu`

Это дополнительный bounded LRU в GPU memory для host-tier экспертов. Он синхронизирует residency map, назначает слоты для уникальных host misses, обновляет effective slab pointers и формирует copy list. Когда уникальных host misses больше доступных LRU slots, предусмотрен fallback на базовый host pointer/прямое чтение.

Эта структура дополняет backing в `q4_elastic`, но не заменяет его: LRU slots — ещё один GPU cache, а исходные веса должны иметь валидное host/SSD backing. Для 4×V100 важно не воспринимать один LRU pool как четыре независимые копии RAM и не разрешать дополнительному cache расходовать память, уже зарезервированную под backing, pinned KV и conversation cache.

### Conversation spill и session files

Conversation spill — отдельный механизм хранения состояния диалога, а не expert RAM pool:

- runtime conversation cache может парковать часть состояния в RAM и при вытеснении передавать её в SSD spill tier;
- `--conversation-spill-persist` сохраняет SSD tier между перезапусками (opt-in);
- `--conversation-cache-min-free-mib` задаёт RAM floor; в документации его default — 2560 MiB;
- `--memory-limit-mib` и memory guard учитывают доступную память, cgroup limits и явный cap;
- session files через `--slot-save-path` — отдельная операция сохранения/восстановления, не live backing для чтения экспертов на каждом decode шаге.

Отсюда требование интеграции: экспертам нельзя выдавать весь `MemAvailable`. Резерв для conversation cache/floor, pinned KV, host staging, runtime и ОС должен быть учтён до вычисления `host_ram_budget`. Иначе увеличение resident-expert set может просто превратить успешный разговорный cache в постоянный SSD spill или привести к отказу pinned allocation.

## 3. Мульти-GPU: placement, transport и NCCL

### `engine/src/mgpu/placement.cpp`

Planner уже выбирает размещение expert blobs по GPU, host RAM и SSD. Для RAM используется один остаток `ram_left = host_ram_budget` на весь план: если эксперт не помещается на GPU, он расходует общий RAM остаток; после его исчерпания эксперт помечается как SSD-tier.

Это хорошая основа для 4 GPU: бюджет должен оставаться общим на процесс/модель, а не умножаться на количество карт. При layer split надо вычесть из общего RAM budget все фиксированные host allocations и резервы, а затем передать allocator/planner только остаток. Иначе независимые бюджеты по stage могут суммарно превысить физическую память.

### `engine/src/mgpu/transport_choice.cpp`

Текущий selector различает `P2PNvlink`, прямой P2P и host-staged. P2P должен быть разрешён runtime и пройти data test. NVLink path после успешного data test признаётся допустимым; для non-NVLink P2P selector дополнительно сравнивает его с host-staged по throughput и latency. При отсутствии доказанного P2P выбирается host-staged; если doorbell transport не реализован для данного режима, он не должен выбираться только по желанию конфигурации.

Это важно для данного стенда: наличие NVLink у V100 SXM2 не означает, что каждая пара устройств обязательно видна приложению как рабочий NVLink peer path; нужно проверить фактическую топологию и data test по каждой паре. Пользовательское ограничение про «плохое место под PCIe P2P» следует трактовать как причину не предполагать peer access для PCIe-пути. Не следует обходить selector принудительным P2P.

### `engine/src/mgpu/pcie_link.cpp`

Link discovery считывает PCIe speed/generation/width через sysfs/NVML (в зависимости от ОС и доступности NVML). Это описание PCIe link, но само по себе оно не доказывает ни успешный CUDA peer access, ни корректность peer data path, ни его преимущество по latency/bandwidth. Эти вопросы остаются за runtime capability/data test и транспортными измерениями.

### `engine/src/tp/nccl_session.cpp`

NCCL session уже содержит send/receive, gather, exchange, all-reduce/broadcast и проверку асинхронного статуса communicator с timeout/abort. Это слой обмена GPU↔GPU для tensor parallel; он не является механизмом VRAM↔RAM и не должен подменять экспертный host backing. Для четырёх GPU NCCL collectives и перенос экспертов нужно профилировать отдельно: у них разные направления, буферы и критические пути.

## 4. Предлагаемый контракт интеграции без изменения defaults

Новый универсальный pool необязателен. Если профилирование покажет проблему, разумнее зафиксировать контракт поверх текущего elastic/mgpu кода:

1. **Один RAM budget.** На входе вычислять лимит экспертного backing из фактически доступной памяти с учётом cgroup/process cap и существующего conversation-cache floor. Бюджет общий для всех GPU-stage. Не включать в него pinned KV, scratch и staging buffers.
2. **Три уровня источника.** VRAM resident slot → RAM backing slot → SSD/file tier. Для каждого expert ID должен существовать один авторитетный backing owner; LRU/VRAM caches — только копии.
3. **Ограниченный pinned staging.** Отдельный небольшой ring для D2H/H2D с верхним пределом in-flight bytes, учитываемым в том же RAM budget. Не пытаться pin-ить весь RAM tier: CUDA pinned allocation конкурирует с host-backed KV и может завершиться отказом.
4. **Событийное владение.** Вытеснение: сначала дождаться, что compute stream больше не использует старый GPU slot, затем завершить D2H и только после event пометить RAM backing валидным. Продвижение: загрузить hot expert в свободный/безопасно вытесненный VRAM slot, дождаться H2D event, затем атомарно обновить device/host pointer tables. Не менять pointer table до завершения последнего читателя.
5. **Backpressure и fallback.** Если staging ring заполнен или RAM floor достигнут, не создавать неограниченные задачи. Оставить expert на SSD/file tier или отложить promotion; текущая корректная синхронная ветка должна оставаться fallback при ошибке async path.
6. **Раздельная телеметрия.** По каждой карте и всему процессу регистрировать resident bytes, RAM backing bytes, SSD bytes/reads, pinned bytes, swaps, bytes D2H/H2D, queue depth, wait time, promotion/demotion latency, fallback count и memory pressure. Это диагностика, не изменение качества/dispatch.

Это архитектурное описание интерфейса и инвариантов, а не готовый прототип: код и production defaults в рамках этого шага не менялись.

## 5. Методика реального замера для 4×V100 SXM2

Стенд не измерялся в этой работе. Следующий план предназначен для владельца железа и должен выполняться на конкретной конфигурации с зафиксированными версиями/профилем.

### A. Топология и транспорт

- Записать GPU UUID, PCI bus ID, модель/SXM2, driver, CUDA runtime/toolkit, NCCL version, power limit и clocks.
- Сохранить `nvidia-smi topo -m` и NVLink status/counter output; проверить каждую пару устройств, а не выводить топологию из числа карт.
- Для каждой пары отдельно проверить CUDA peer capability, включение peer access и data-integrity test. Записать выбранный `mgpu::transport_choice` и причину выбора.
- Измерить отдельно D2H и H2D для pinned buffers и host-staged transfer, а также P2P для пар, где runtime его разрешил. Использовать размеры, соответствующие реальным `body_bytes` экспертов, и несколько диапазонов размеров; запускать один transfer и конкурирующие transfers на всех четырёх GPU.
- Для NVLink peer path записать фактическое направление/пару и измеренную полосу; для PCIe P2P не считать пропускную способность доступной до успешного data test. Если P2P хуже или не подтверждён, оставить host-staged.

### B. Async-copy и overlap

- Сопоставить blocking control (текущая синхронная ветка) с async elastic path на одном и том же expert trace, модели и профиле residency. Очерёдность вариантов чередовать; не запускать независимые engine processes на тех же GPU.
- CUDA events ставить на D2H, H2D, pointer-publication и compute windows. Собирать timeline так, чтобы различать реальное перекрытие с compute и просто перенос ожидания в другой stream.
- Проверить время от запроса promotion до безопасной готовности указателя, долю swaps, завершившихся до следующего окна, и число случаев, когда compute всё же ждал миграцию.
- Повторить одиночную миграцию, несколько одновременных миграций и худший рабочий сценарий с четырьмя GPU; отдельно включить искусственное давление на host RAM и SSD-tier fallback.
- Запустить длинный stress workload с адаптивными swaps и speculative rollback, сравнить ответы/состояние KV и проверить отсутствие stale pointer, порчи expert bytes, use-after-free и ошибок event ordering.

### C. RAM budget и разговорный cache

- До старта записать MemAvailable, cgroup `memory.max`/`memory.high`, process cap, RSS, pinned-host allocations и доступную VRAM по каждой карте.
- Зафиксировать conversation-cache floor и все host-backed KV allocations; отдать expert backing только остаток общего budget.
- Проверить режимы: обычная RAM доступность; RAM под давлением; достигнут floor; отказ pinned allocation; заполнение SSD tier; восстановление памяти после завершения сессии.
- Убедиться, что отказ/давление приводит к корректному переходу на SSD/синхронный fallback, а не к частично опубликованной таблице экспертов.

### D. Сравнение и критерии принятия

Сохранять source/build/model hashes, все аргументы/env, точный trace и нагрузку. Для каждого варианта — повторные парные прогоны, медиана и p95 decode latency/tok/s, per-window GPU idle/wait, D2H/H2D bandwidth, swap wait, host RSS/MemAvailable/pinned bytes, SSD reads, OOM/fallback/error counters и проверка идентичности/качества результата.

Кандидат принимается только при доказанном уменьшении критического ожидания на целевой V100-системе без роста ошибок, memory pressure, SSD thrash или изменения качества. Числа из desktop README/DUAL_GPU не использовать как порог и не сравнивать напрямую с результатами V100.

## 6. Решение и ограничения этой работы

- **Не переносить код** из Strata 0.1.38: сравнивать только идеи/инварианты.
- Не добавлять второй RAM pool поверх `q4_elastic`; сначала проверить текущую async state machine и общий budget.
- Не включать async swaps или pipeline новыми defaults; существующие switches остаются как есть.
- Не считать NVLink доступным для любой пары до topology + runtime data test; не обходить плохой PCIe P2P forced path.
- Не использовать conversation spill как неограниченный резерв RAM для экспертов.
- Не выполнены сборка, host/device тесты, CUDA профилирование, V100 замеры, нагрузочный stress/rollback тест и проверки NCCL на целевом стенде. Не заявляется выигрыш в tok/s или latency для 4×V100.
- Не выполнен optional code prototype: в текущем дереве уже имеются основные соответствующие интерфейсы; отдельная реализация до измерения риска дублирует владение памятью.

## Ссылки на проверенные участки

**Донор (0.1.38):**
- [README.md](https://github.com/Hardin22/Strata-DualGPU/blob/main/README.md)
- [docs/DUAL_GPU.md](https://github.com/Hardin22/Strata-DualGPU/blob/main/docs/DUAL_GPU.md)

**Форк на закреплённом base SHA:**
- [q4_mtp.cu](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_mtp.cu), [q4_mtp.hpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_mtp.hpp), [q4_mtp_bw.cu](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_mtp_bw.cu)
- [q4_elastic.cu](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_elastic.cu), [q4_lru_bw.cu](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/q4lite/q4_lru_bw.cu)
- [placement.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/mgpu/placement.cpp), [transport_choice.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/mgpu/transport_choice.cpp), [pcie_link.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/mgpu/pcie_link.cpp), [nccl_session.cpp](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/engine/src/tp/nccl_session.cpp)
- [DETAILS.md — memory/conversation/session behavior](https://github.com/toshiroakio/Strata/blob/42ead96c338ba41565c5e4e6aca5a086f3aa94d7/docs/DETAILS.md)
