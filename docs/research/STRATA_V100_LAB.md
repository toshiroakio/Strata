# Strata V100 lab — разведка и план backport

Срез: 2026-12-20. Цель: production alt-srv, 4× Tesla V100-SXM2-32GB (sm_70), CUDA 12, 62.6 GiB RAM, NVMe; текущий рабочий стек из задания: q4_lite engine 0.1.84 / Control 0.1.85, Qwen4-35B-A3B UD-Q4_K_XL, layer-split на 4 GPU.

## Результат в двух словах

1. **Главный практически применимый кандидат — lwYeo/Strata commit [b763bb3](https://github.com/lwYeo/Strata/commit/b763bb380e78e4f1fdbe283b45142ac66a826479).** Он изменяет именно слой SSD spill для layer-split: пишет отдельный session-файл на каждую stage, добавляет формат индекса SPM3 и flush всех припаркованных разговоров на QUIT. Автор указывает базу 0.1.84 и 110 тестовых проверок spill без ошибок. Подробный patch приложен рядом. Это кандидат на backport в ваш engine 0.1.84, но не считается проверенным на вашей конфигурации до сборки и теста на V100.
2. **Upstream issue [#6355](https://github.com/Niko1221/Strata/issues/6355) остаётся открытым.** Это не просто недостающая телеметрия: upstream описывает архитектурное ограничение — spill/session files не обрабатывают stage_images. Комментарий к issue уточняет, что eviction на практике вызывается RAM admission floor, даже когда byte budget SSD/RAM tier ещё не заполнен. Значит, проверка «достигнут ли лимит conversation-cache-mib» не достаточна для воспроизведения.
3. **Свежие sm_70 коммиты 19.12 найдены, но это не патч для q4_lite/Qwen4.** Они находятся в `engine/src/nemochonk/ncx` (NemoChonk NCX), а не в q4_lite Qwen4 path. Два изменения добавляют compile guards/stubs для CUDA 12 пакета, который также компилирует sm_61; это не новая BF16-возможность V100 и не доказанное ускорение вашего production движка.
4. **Не делал слепой cherry-pick в актуальную ветку Strata.** Ветка `strata-v100-lab` создана от вашего `main`, который уже основан на upstream commit `1503ce9` (19.12). Ваш production binary 0.1.84 — отдельный старый компонент; переносить патч в современный source tree без проверки версии/геометрии было бы неверно.

## Состояние репозитория и артефактов

- Рабочая ветка: [strata-v100-lab](https://github.com/toshiroakio/Strata/tree/strata-v100-lab).
- Базовый `main`: commit [92a03b2](https://github.com/toshiroakio/Strata/commit/92a03b2fd022145ca6fe55fd92480606caa45b9f), его parent — upstream HEAD [1503ce9](https://github.com/Niko1221/Strata/commit/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2).
- `patches/lwyeo-layer-split-spill-b763bb3.patch` — patch-кандидат с первоисточника, не применён к текущей main-ветке.
- В чужие репозитории и upstream ничего не записывал. Production alt-srv не трогал, процессы не перезапускал, сборки и бенчмарки на сервере не запускал.

## Приоритетные проблемы и решения

### P1. SSD spill не работает на layer-split

**Симптом из аудита:** spill-флаги включены, но каталог пуст и логов SSD tier нет; при eviction длинные разговоры теряются, затем повторный prefill 287K токенов стоит ориентировочно 54–119 секунд.

**Upstream:** [#6355](https://github.com/Niko1221/Strata/issues/6355) — открыт, заголовок прямо описывает ограничение single-serve. В issue говорится, что RAM parked conversations хранят stage images, а SSD spill и session save/restore не умеют их сериализовать. Комментарий от 24.11 приводит случаи с 2–4 GiB snapshot и подчёркивает: admission отказ из-за физического RAM floor вызывает eviction, даже если лимит cache bytes ещё не достигнут. На его тестовой машине 137K-token conversation cold prefill занимал около 58 секунд против 225 ms RAM restore; это чужой замер, не прогноз скорости на V100.

**Лучший patch-кандидат:** [lwYeo/Strata b763bb3](https://github.com/lwYeo/Strata/commit/b763bb380e78e4f1fdbe283b45142ac66a826479), ветка `development`. Commit изменяет 4 файла (+183/−50):
- `conversation_spill.hpp`: stage-файлы `conv-N.session`, `conv-N.sK.session`; подсчёт частей и байтов; SPM3 index; валидация всех stage-файлов при adoption; очистка частично записанных entries.
- `generate.cpp`: снимает `stages.empty()` gates при открытии/записи/чтении spill; допускает stage_images; при persistent QUIT отправляет текущий и все RAM-parked conversations в background writer и ждёт завершения.
- `server.py`: увеличивает ожидание graceful QUIT до 300 секунд, когда включён `--conversation-spill-persist`.
- `conversation_spill_test.cpp`: тесты round-trip, persistent reopen/adoption, отсутствующего stage-файла и смены fingerprint.

Авторский отчёт указывает 110 проверок `conversation_spill_test`, 0 failures; на 2× CMP 50HX сохранение 3 разговоров (42K/42K/166K) заняло 9.2 s, восстановление после рестарта 2.7/3.1/8.9 s против cold 20.4/20.8/64.7 s. Это не V100-бенч и не независимая проверка.

**Переносимость:** высокая для логики spill, потому что патч заявлен поверх 0.1.84 и касается общего session/spill слоя, а не CUDA kernels. Риск средний: интеграция с вашим конкретным q4_lite source snapshot, структура SavedConversation/stage_images и поведение graceful shutdown требуют сборки/тестов. Отдельно проверить, что service действительно посылает QUIT и не убивает engine через SIGKILL до окончания flush.

**План backport:** взять патч из файла рядом; применить к точному исходному дереву engine 0.1.84, разрешить конфликты только после сравнения контекста; собрать CUDA 12 с `sm_70` и существующими архитектурами проекта; прогнать unit-тесты spill; затем staging A/B: один stage и 4-stage layer split, RAM admission отказ, eviction по slots, рестарт/adoption, QUIT/TERM, повреждённый/отсутствующий stage-файл, несколько fingerprint. Не включать `--conversation-spill-persist` в production до прохождения этих тестов.

**Риски:** дополнительные файлы на диск (по одному на stage); частичный write должен полностью удаляться; flush на QUIT может длиться долго (server timeout 300 s); игнорирование SIGINT/SIGTERM/SIGHUP при persistent mode меняет shutdown semantics. Patch не освобождает RAM до завершения записи и не решает дефицит памяти в момент, когда все snapshots одновременно удерживаются writer-ом.

### P2. RAM pressure / PLE

- У вас около 10 GiB MemAvailable, ~20 GiB system swap, PLE ~10.7 GiB pinned. Экономия RAM важна не меньше скорости.
- [kinoyu-ai/Strata-CacheKV-kinoyu](https://github.com/kinoyu-ai/Strata-CacheKV-kinoyu): основной проект содержит SSD conversation cache и PLE/Ngram cache. Но его отдельная ветка [split-v100-experimental](https://github.com/kinoyu-ai/Strata-CacheKV-kinoyu/tree/split-v100-experimental) в README/docs прямо говорит, что **Split disk KV spill не реализован**; этот экспериментальный engine — отдельный binary, MTP-only, без DFlash2, parallel=1, а его тесты — 2×V100 16GB, CUDA 12.9. Не использовать эту ветку как готовый фикс P1.
- Полезная идея kinoyu split-ветки — direct PLE row reads / bounded row cache / несколько disk roots и fixed expert placement, чтобы не держать целиком PLE table в RAM. Но конкретная экспериментальная реализация заточена под Qwen3.8-Flash-Next и отдельный split engine; переносимость в q4_lite — средняя/низкая без перепроектирования и бенчмарка.
- Не уменьшать `--conversation-cache-mib` до нуля: по аудиту это выключает парковку целиком. Сокращение slots уменьшит RAM-пик, но увеличит cold-prefill; это эксплуатационный trade-off, не исправление spill.

### P3. V100 / Qwen4 / MTP и кириллица

- Upstream [QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/QWEN4_35B.md) содержит реальный рецепт Qwen4 q4_lite на 3×V100-PCIE-16GB, CUDA 12.6, engine 0.1.73; документированы layer split и замеры. Это полезный исходный контрольный сценарий, но не тот же стек: 3×16GB, другой engine version и другой конфиг, чем ваши 4×32GB SXM2 / 0.1.84.
- [aktalascloud/strata-legacy-gpu](https://github.com/aktalascloud/strata-legacy-gpu/tree/desktop): ветка desktop указывает engine 0.1.85 и содержит HybridSpec, Qwen4 Loop T2 DFlash2 и набор кириллических DFlash2 прогонов. Это самый интересный источник для вашей проблемы низкого acceptance на русском. Переносимость средняя: target GPU в описании — Pascal P40, а не Volta; переносить только общий алгоритм/параметры, не CUDA kernels без sm_70 проверки. Требуется повторить полные русские prompts с одинаковым sampling, сравнить acceptance, latency и качество ответов.
- [jmnargi/Strata-V100](https://github.com/jmnargi/Strata-V100): ценные Volta-specific идеи — BF16 storage → FP16 TC compute (V100 поддерживает FP16 TC, но не BF16 TC), io_uring/O_DIRECT PLE reads, QSA scoring live blocks, K-quant MMQ. Однако проект сильно отстаёт по базовой версии (engine 0.1.45.x по исходному инвентарю); не cherry-pick целиком. Извлекать изолированные алгоритмы/ядра с microbench и проверкой точности.
- Upstream [#9937](https://github.com/Niko1221/Strata/pull/9937) — это sm_75/Turing patch для q4_lite fused K-quant prefill и GDN TC; PR открыт. Он исправляет недостающие `d.kqd/occ_kqd5/occ_kqd6` instances на sm_75. Это не доказательство, что тот же patch применим к sm_70: нужны отдельные geometry/occupancy checks и CUDA 12 sm_70 bench. Текущие upstream NCX commits нельзя путать с этим PR.

### P4. Новые upstream изменения по V100 / sm_70

19.12 upstream добавил:
- [ac7b696](https://github.com/Niko1221/Strata/commit/ac7b696db915129314ada863db813180e869bf44): compile-time stubs для FP16 WMMA grouped experts ниже sm_70, потому что CUDA 12 package также собирает sm_61.
- [641b427](https://github.com/Niko1221/Strata/commit/641b4275bff80178804d7911fc7ec3cbe656418b): compile-time guard вокруг BF16 WMMA kernel body ниже sm_70.
- Оба изменения относятся к `engine/src/nemochonk/ncx` / NemoChonk NCX. Это исправления сборки для Pascal target в fatbinary, а не новая BF16 поддержка V100 и не переносимый q4_lite performance patch.
- Текущий fork main уже включает upstream HEAD 1503ce9 и эти коммиты в истории. Повторный cherry-pick не нужен.

### P5. Остальные форки — отбор по железу и версии

| Источник | Что представляет интерес | Оценка для alt-srv |
|---|---|---|
| [bahooo22/Strata-3060Ti](https://github.com/bahooo22/Strata-3060Ti) | KV type policy, BlockPool/GlobalPolicy, disk-backed expert LRU, ScorerIndexer, q36 per-layer arena | Средняя для policy/архитектуры; низкая для CUDA kernels, замеры 3060 Ti 8GB/Windows, sm_70 не подтверждён |
| [gzsiang/TuringStrata](https://github.com/gzsiang/TuringStrata) | backport #9937, kqd fused prefill и GDN TC для sm_75 | Низкая для прямого sm_70 backport; высокая ценность как контрольный diff и A/B методология |
| [alesha-pro/Strata](https://github.com/alesha-pro/Strata) | int8 KV, GDN FP32 guardrail, multi-GPU DFlash2 layer split, slot-aware routing | Средняя для не-kernel логики и quality guardrails; ядра sm_86-gated. Не понижать GDN recurrent state до FP16/BF16 без PPL/quality suite |
| [JetBrains-Hardware/Strata](https://github.com/JetBrains-Hardware/Strata) | KVQ codec, resident FP8, RAM shadow pools, async D2H, DFlash2 q4_0-selq4/adaptation | Низкая/средняя: интересны архитектура и интерфейсы; CUDA kernels в основном sm_80/86/89/90, sm_70 не покрыт |
| [eelgaev/Strata-AC922](https://github.com/eelgaev/Strata-AC922) | публичный 4×V100 reference, старый 0.1.41 / POWER9 | Только исторические benchmark ориентиры; не переносить код без ревизии |
| [Hardin22/Strata-DualGPU](https://github.com/Hardin22/Strata-DualGPU) | RAM expert backing, async VRAM↔RAM, multi-GPU MTP pipeline | Концептуально полезен; старая база 0.1.38, прямой перенос низкой переносимости |

Исключённые в исходном задании проекты (SYCL-only, ROCm-only, несовместимые CC, Intel/AMD-only) не рассматривались как кандидаты для патчей.

## Проверка связанных upstream tickets

- [#6355](https://github.com/Niko1221/Strata/issues/6355) — OPEN, основной layer-split disk spill blocker.
- [#8360](https://github.com/Niko1221/Strata/issues/8360) — OPEN, общий запрос SSD spill/persistence; пример Qwen4 на split RTX 5060 Ti + RTX 3090.
- [#9992](https://github.com/Niko1221/Strata/pull/9992) — OPEN PR: restore after restart / flush parked conversations on QUIT; проблема first-use VRAM stream и persist-on-quit. Проверить пересечения с lwYeo patch перед backport.
- [#9937](https://github.com/Niko1221/Strata/pull/9937) — OPEN PR, Turing sm_75 q4_lite fused KQD + GDN TC.
- [#8378](https://github.com/Niko1221/Strata/issues/8378) — OPEN, Japanese/Traditional Chinese logit-bias guard; не относится к вашим приоритетным проблемам и текущему русскому output.
- [#10217](https://github.com/Niko1221/Strata/issues/10217) — OPEN, VRAM usage regression on RX 6800. В исходном задании он описан как «длинный K/V», но фактический заголовок/body issue — VRAM regression; это не подтверждённая K/V проблема.

## Рекомендуемый порядок работ

1. **Backport и staging-тест lwYeo b763bb3** на точном engine 0.1.84; сначала тесты файлов/индексов, потом layer-split и QUIT persistence. Только после этого решать, включать ли spill в production.
2. **PLE RAM relief**: отдельно прототипировать bounded row cache + direct/O_DIRECT reads, не подменяя ими основной SSD spill. Замерять RSS, major faults, prefill, CPU load и p95 latency на 4×V100.
3. **DFlash2 Cyrillic sweep**: взять конфиги и методику из legacy-gpu, повторить на реальном русском наборе; мерить accepted drafts, decode tok/s, output quality и stability на q4_lite 0.1.84. Не менять production sampling до A/B.

## Что не было сделано / критерии допуска

- Нет доступа к локальному файловому дереву engine 0.1.84 или к alt-srv из GitHub connector, поэтому фактическая сборка, запуск unit tests и V100 benchmarks здесь не выполнялись.
- Не менялись production профили, systemd, параметры кэша, service и живые процессы.
- Не cherry-pick-нуты NCX sm_70 commits: они уже присутствуют в текущем upstream-derived main и относятся к другой model path.
- Patch рядом — **кандидат**, а не объявление готового production fix. Требуются compile/test на CUDA 12 sm_70 и точном q4_lite 0.1.84 source snapshot.


## Update 2026-12-20 — layer-split SSD spill port committed to the lab branch

The candidate change from `lwYeo/Strata` commit `b763bb380e78e4f1fdbe283b45142ac66a826479` was applied to the current source in `strata-v100-lab`. The patch's 21 original hunks matched the fork's current files exactly (11 in `conversation_spill.hpp`, 1 in its host test, 7 in `generate.cpp`, 2 in `terminal/serve/server.py`); this was a clean source-level application, not a claim that the old upstream commit itself is based on engine 0.1.84.

Implemented in the branch:
- Layer-split conversations are written as one session file per stage and reconstructed in stage order; partial stage-file writes are removed on failure.
- Persistent metadata uses a new `SPM3` marker for split entries, retaining `SPM1` and `SPM2` parsing for existing one-stage and loop-key entries. Restart adoption checks that every stage file exists and the aggregate size matches.
- Layer-split spill admission and SSD restore are no longer disabled by the `stages.empty()` gates.
- With `--conversation-spill-persist`, QUIT parks the active conversation and evicts RAM-parked conversations through the background writer before exit; the server's QUIT wait is extended to 300 seconds. Signal handling is adjusted so the engine can complete this save path.
- Added a host-only round-trip / persistence / restart-recovery test block and an explicit guard/test rejecting more than 64 stage files (the persistent index's supported bound).

Commits on `strata-v100-lab`:
- `ced24a1a1fe728f044f8c4c7d1eba8e64769c39e` — `generate.cpp`
- `9aed74dc60875235680f8fde1bbe3871b26e08ff` — `conversation_spill.hpp`
- `76b9ae2ee83a0cd03d3055e3766e36293fa7e213` — `conversation_spill_test.cpp`
- `7230e35b34c8d447b7fef1156b66a98c2433d3c0` — `server.py`
- `82fb6ff0b7b59186125e8a2b69df83b87dec3b01` — stage-count guard
- `10d5435a4db130aa548808c76675165246c7f449` — stage-count regression test

Source verification: the fork's pre-change `generate.cpp` explicitly gated SSD spill on `stages.empty()` and rejected images with `stage_images`; both gates are removed in the committed version. The existing `engine/CMakeLists.txt` already defines `conversation_spill_test` as a CTest target linked with Threads.

**Not yet verified:** no CUDA 12 / sm_70 build, CTest run, multi-GPU layer-split execution, QUIT/restart integration test, or V100 benchmark was run in this environment. GitHub returned no push workflow runs for the last source commit. The branch is experimental and has not been merged or deployed. Exact release provenance for the installed engine package (0.1.84) still needs to be pinned to its build commit before calling this a version-exact backport.



## Update 2026-12-20 — host tests, parallel CI, PLE and DFlash2 work

### Verified host checks

The host-only GitHub Actions workflow was corrected to compile as C++20 (the engine's CMake configuration sets `CMAKE_CXX_STANDARD 20`). It is now split into independent jobs so the spill and service/Python checks run in parallel.

- Run [#3](https://github.com/toshiroakio/Strata/actions/runs/50658458235): all three jobs passed.
- Run [#5](https://github.com/toshiroakio/Strata/actions/runs/50658771976): all five jobs passed, including the CMake CPU-only target and the first PLE helper test.
- Run [#8](https://github.com/toshiroakio/Strata/actions/runs/50658996449): all five jobs passed after correcting the PLE budget arithmetic.
- Run [#9](https://github.com/toshiroakio/Strata/actions/runs/50658999524): all five jobs passed on the updated helper and tests.
- Standard spill test: **178 checks, 0 failed**.
- `STRATA_WITH_LOOP` spill test: **181 checks, 0 failed**; this run exercises SPM1, SPM2 and SPM3 paths, including the SPM2 backward-compatibility case.
- Server shutdown policy: **3 Python tests passed**.
- The C++ test covers stage-file round-trip, persistent SPM3 index/restart adoption, missing stage recovery, partial publish failure cleanup, and a writer-drain/QUIT sequence.
- The standalone CMake CPU-only build configures, builds `conversation_spill_test`, and passes CTest (1/1). The PLE helper suite passes 5/5 tests, with exact integer arithmetic aligned to the row cache's 8-way set allocation.

The C++ QUIT test exercises the expected flush sequence around `BackgroundWriter::wait_idle()`; it does not start the full generate engine or send an actual server QUIT request. CUDA/generate.cpp integration is not covered by this host-only run.

### PLE work

Added `bench/v100/ple_cache_rows.py` and `bench/v100/test_ple_cache_rows.py`, plus [V100_PLE_RAM_RELIEF.md](V100_PLE_RAM_RELIEF.md). Inspection showed the current branch already has direct 4 KiB PLE reads and a bounded 8-way row cache; the safe prototype is a budget-to-row-capacity helper and a reproducible A/B plan, not a second reader or a production code path. Defaults remain unchanged.

### DFlash2 work

Added [V100_DFLASH2_RU_MATRIX.md](V100_DFLASH2_RU_MATRIX.md), grounded in the pinned community P40 benchmark runner and its HybridSpec JSON. It defines V100 control/treatment cells, Russian numeric/prose/code quality gates, latency/acceptance metrics and provenance fields. The P40 sm_61 data is explicitly treated as a methodology reference, not V100 evidence.

### Version and execution boundary

The current branch source's `engine/CMakeLists.txt` reports engine **0.1.85**; the installed target discussed in the initial audit was **0.1.84**. Do not call builds or benchmarks from this branch exact 0.1.84 results. The exact 0.1.84 source/build still needs to be pinned and tested separately.

The expanded parallel workflow now has five independent jobs: standard spill host test, Loop-format compatibility, CMake host target, server shutdown Python tests, and PLE capacity helper tests. The latest full run (#9) passed all five. No CUDA toolkit/V100 device or staging model files were available here, so no sm_70 build or DFlash2/PLE GPU benchmark is claimed. No production config/defaults, server, process, or `main` branch was changed; all commits remain on `strata-v100-lab`.
