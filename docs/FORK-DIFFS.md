# FORK-DIFFS — отличия форка от апстрима / differences of the fork from upstream

**Что это / What this is:** консолидированный список всех изменений форка `toshiroakio/Strata` (ветка `main`)
относительно апстрима `Niko1221/Strata`. Составлен только по данным git (сообщения коммитов, диффы, дерево);
никаких замеров или утверждений, не видимых в git, нет.
A consolidated list of every change in the fork `toshiroakio/Strata` (branch `main`) relative to upstream
`Niko1221/Strata`. Built solely from git data (commit messages, diffs, tree); no measurements or claims
that are not visible in git.

**Пересборка / Rebuild:** эта версия (2026-12-23) заменяет документ из коммита `f55a6f988`, который описывал
состояние **до** слияния апстрима 0.2.38. Ниже зафиксировано состояние на `cd869f7c8` (после мержа `d3df0fe1a`)
плюс вчерашние фиксы; коммит пересборки добавляет `patches/sm70-dense-i8-link-8047ec0b.patch`, а правка
`paths-ignore` воркфлоу (`patches/**`) идёт отдельным коммитом (числа диффа — на момент `cd869f7c8`).
This version (2026-12-23) replaces the document from commit `f55a6f988`, which described the state **before**
the upstream 0.2.38 merge. Below is the state at `cd869f7c8` (after merge `d3df0fe1a`) plus yesterday's fixes;
the rebuild commit adds `patches/sm70-dense-i8-link-8047ec0b.patch`; the `paths-ignore` workflow edit
(`patches/**`) is a separate commit (diff numbers are as of `cd869f7c8`).

| поле / field | значение / value |
|---|---|
| Форк / Fork | `toshiroakio/Strata`, `origin/main` = `cd869f7c8` (2026-12-23 04:36 +0300) |
| Апстрим / Upstream | `Niko1221/Strata`, `upstream/main` = `715c2c3b1` (= тег `v0.2.40`) |
| Merge-base | `dcdffb052` — 2026-12-22 09:53:44 +0100 — «README: add Meta Muse-Glimmer 1.5 30B and Maxsun sponsor across all 8 languages» — апстрим-вершина, влитая мержем `d3df0fe1a` |
| Опережаем / Ahead | **63** коммита (61 без слияний + 2 merge-коммита `9c53241c0`, `d3df0fe1a`) / commits (61 non-merge + 2 merge commits) |
| Отстаём / Behind | **85** коммитов (серия 0.2.39 — 84 + `v0.2.40` — 1; не слито, см. ниже) / commits (0.2.39 series — 84 + `v0.2.40` — 1; not merged, see below) |
| Разница файлов / File delta | `git diff upstream/main...origin/main`: 82 файла, +3911 / −1112; игнорируя окончания строк — +3011 / −212 (мерж `d3df0fe1a` нормализовал CRLF→LF в `engine/src/nemochonk/sycl/ncsy/`, содержательно там только строки версий) / files; ignoring line endings the delta is much smaller (see note in §6) |
| Дата создания / Generated | 2026-12-23 (MSK) |
| Актуальность / Freshness | `git fetch upstream --prune` + `git ls-remote` выполнены 2026-12-23; апстрим с момента мержа ушёл `dcdffb052` → `715c2c3b1` (`v0.2.39`, `v0.2.40`). Данные свежи на момент создания. / fetch succeeded; upstream moved since the merge; data fresh as of generation |
| Способ / Method | см. футер (команды git) / see footer (git commands) |

Существующего канонического списка изменений форка в репозитории **нет** (нет `CHANGELOG*`, нет `notes/`).
Ближайшее, что есть: заметка о форке в `README.md` (коммит `92a03b2fd`), исследовательские заметки
`docs/research/` и этот документ.
No canonical fork-changes doc exists in the repo (no `CHANGELOG*`, no `notes/`). Closest existing items:
the README fork notice (`92a03b2fd`), the `docs/research/` notes, and this document.

---

## Отличия от апстрима

### 1. Движок: SSD spill для layer-split (C++, бэкпорт lwYeo/Strata b763bb3)

**Что:** разговоры при layer-split (модель разрезана по слоям между GPU — production-стенд форка: 4× Tesla
V100-SXM2-32GB, см. `docs/research/STRATA_V100_LAB.md`) сохраняются на SSD-тир кеша разговоров: один
session-файл на каждую stage (`conv-N.session`, `conv-N.sK.session`), формат индекса SPM3 (счётчик файлов
после магического числа; SPM2 — loop_key-индекс, SPM1 — простой), счёт частей и байтов, валидация всех
stage-файлов при adoption, очистка частично записанных записей, не более 64 stage (лимит формата индекса).
При `--conversation-spill-persist` команда QUIT сначала записывает на диск текущий и все припаркованные
в RAM разговоры.

**Зачем:** в апстриме это открытая проблема — issue #6355: spill/session-файлы не умеют сериализовать
`stage_images`, поэтому при выгрузке из RAM длинные разговоры при layer-split теряются, и повторный
prefill стоит десятки секунд. Кандидат найден в исследованиях V100 (`docs/research/STRATA_V100_LAB.md`):
коммит [lwYeo/Strata b763bb3](https://github.com/lwYeo/Strata/commit/b763bb380e78e4f1fdbe283b45142ac66a826479)
(заявлена база 0.1.84). Форк приложил патч-файл и перенёс логику в своё дерево.

**Ключевые коммиты:**
- `b8945f716` patch: preserve layer-split conversations in SSD spill — файл патча `patches/lwyeo-layer-split-spill-b763bb3.patch`
- `ced24a1a1` Implement layer-split SSD conversation spill — `engine/src/program/generate.cpp` (сняты gate'ы `stages.empty()`, flush при QUIT)
- `9aed74dc6` Implement layer-split SSD conversation spill — `engine/include/strata/core/conversation_spill.hpp` (+76/−40: stage-файлы, SPM3)
- `76b9ae2ee` Implement layer-split SSD conversation spill — `engine/src/core/conversation_spill_test.cpp`
- `7230e35b3` Implement layer-split SSD conversation spill — `terminal/serve/server.py` (ожидание QUIT 300 c при `--conversation-spill-persist`)
- `82fb6ff0b` Bound SSD spill stage count to index format limit — не более 64 stage
- Тесты: `10d5435a4` (лимит числа stage), `f2db5cec7` (инъекция ошибок записи сессии), `478b741b2` (откат split spill и легаси-индексы SPM), `a29cbf2ed` (дренаж writer'а и рестарт при QUIT)

**Слияние 0.2.38 сохранило это как суперсет:** в `d3df0fe1a` `conversation_spill.hpp` разрешён как
форк-layer-split/SPM3 + апстрим-peer-spill/ram_short, а QUIT-persist в `generate.cpp` совмещает форк-evict-all
с апстрим-spill_live/spill_persist_one (см. сообщение мерж-коммита).

**Ключевые файлы:** `engine/include/strata/core/conversation_spill.hpp`, `engine/src/program/generate.cpp`,
`engine/src/core/conversation_spill_test.cpp`, `patches/lwyeo-layer-split-spill-b763bb3.patch`.

### 2. Терминал: serve / control / web

- **Метрики q4_lite на SSD-тире (`49614a041`)** — `ConvCacheLog` в `terminal/serve/server.py` разбирает
  строки SSD-тера движка q4_lite («SSD tier in …», «spilled N tokens …», «read N tokens back …»,
  «kept across restarts …», «no SSD tier», «saved for the next start …») в те же поля `disk_*`, что и
  дисковый слой Inkling. Тест: `terminal/serve/test_conv_cache_q4_log.py` (новый).
  *Зачем:* раньше состояние SSD-тера q4_lite не попадало в метрики кеша разговоров.
- **Бюджет RAM кеша разговоров, split-GGUF (`d9e9af009`)** — `model_mib()` в
  `terminal/strata_control/conversation_cache_size.py` суммирует **все** части split GGUF
  (`…-00001-of-00006.gguf`), а не только первый файл. *Зачем:* бюджет вычитал размер модели до загрузки;
  первый part (несколько МБ метаданных) занижает модель — движок читает все части, бюджет был завышен.
  **Примечание:** сам флаг `--conversation-cache-mib` — функция апстрима (есть в обоих деревьях);
  отличие форка — только учёт всех частей.
- **Политика завершения (`62ded511f`, `d0fb26d4d`, `1671c2e7f`)** — вынесен чистый хелпер
  `terminal/serve/shutdown_policy.py` (`conversation_spill_quit_wait`): 300 c ожидания QUIT при
  `--conversation-spill-persist`, иначе дефолт; `server.py` использует его; тест
  `terminal/serve/test_shutdown_policy.py` (новый). *Зачем:* раньше логика была инлайн в `server.py`
  и недосягаема для тестов. *Примечание:* `62ded511f` подключает импорт `shutdown_policy` в `server.py`
  раньше, чем сам файл создан в `d0fb26d4d` — дерево на `62ded511f` неимпортируемо; описан нетто-эффект
  всей тройки коммитов.
- **Карточка Workers в Monitor (`f358b1c2c`)** — `terminal/serve/web/workers-card.js` + `.css` (новые),
  подключены из `index.html` (строки 11 и 354). По одной строке на каждый batch-слот движка
  (`live.slots` из `/metrics`), только когда в конфиге задан `parallel: N`; tok/s на слот — оконная
  скорость (окно 10 c), а не затухающее среднее. *Зачем:* локальный UI-патч для issue #2857 — апстримский
  PR #2858 закрыт как «not planned» (см. заголовок файла). Сервер читает `serve/web/*` с диска на каждый
  запрос, поэтому нужен только refresh браузера, без перезапуска службы.

### 3. CI / релизы / упаковка

- **Рабочий процесс сборки форк-движка (`6fb5add57`, `e95a40dd6`, `987bb9386`, `9c2835a17`, `42ead96c3`, `154b2ae6a`)** —
  `.github/workflows/fork-engine-build.yml`: пуш в `main` + ручной запуск; контейнер
  `nvidia/cuda:12.9.1-devel-ubuntu22.04`, форма `q4_lite`, архитектуры `60;61;70` (только под V100-стенд),
  ccache, сборка в venv (cmake/ninja из `terminal/requirements-build.txt`, не системные). Позже:
  `e95a40dd6` — venv cmake в PATH и дефолты q4_lite при пуше; `987bb9386` — `$PWD` вместо
  `github.workspace` для venv в контейнерных джобах; `42ead96c3` — восстановление execute-бит перед
  паковкой (artifact extraction их теряет, `elf_check` пакует отказом); `154b2ae6a` — `paths-ignore`
  (`docs/**`, `**.md`) и concurrency-группа на ref (`fork-engine-build-${{ github.ref }}`).
  Пересборка этого документа добавляет в `paths-ignore` ещё и `patches/**` (патч-файлы инертны).
- **Подписанный feed-релиз с каждого пуша (`9c2835a17`)** — в том же workflow джоба `release`:
  скачивает артефакты engine+terminal, пишет ключ подписи из секрета `STRATA_FEED_KEY`, пересобирает
  публичную половину, считает монотонный номер feed (последний опубликованный + 1, пол 100001), выполняет
  `feed_tool sign-package / pack-engine / pack-control / build-feed`, проверяет feed офлайн, создаёт ОДИН
  полный (не draft) релиз с архивами + `install-manifest.txt` + `.sig` + `strata-feed.json` (feed
  последним) и публикует. Каждый релиз заново несёт все архивы, названные feed (клиенты читают
  `.../releases/latest/download`).
- **Ключ форк-feed (`7f2805e28`)** — в `terminal/strata_control/update_keys.json` второй доверенный
  Ed25519-ключ форка (`key_id 69cfdb5e5a783733`) рядом с апстримским (`5d1bc23abbeffd0d` остаётся первым,
  чтобы существующие подписанные апстримом движки продолжали проверяться); `app_minisign_public` не тронут.
  `terminal/tests/terminal/test_release_keys.py` ожидает набор из двух ключей и проверяет каждый
  `key_id`. (В документ намеренно включены только идентификаторы ключей, не значения.)
- **Host-проверки V100 (`ce8dafc44`, `e06977250`, `7b857ad68`, `96c62cba6`, `0040b3c48`, `5ccb8f2f8`)** —
  `.github/workflows/strata-v100-host.yml`: host-only тесты spill/shutdown/PLE-хелпера; компиляция
  spill-тестов как C++20; параллельные джобы; проверка spill-теста через CMake-таргет движка; пути
  триггера покрывают spill-интеграционные файлы. ВНИМАНИЕ: триггер — пуш в ветку `strata-v100-lab`
  (не в `main`), с фильтром по путям, плюс `workflow_dispatch`.

### 4. Версии (вариант C)

История пинов: `5326cc118` — 0.1.86 (первый релиз форка); `88a761a24` — единое число 0.1.89 после
слияния с v0.2.36 (дерево было несогласованным: апстрим-хотфикс 0.1.88 без релиза); `e911cbb40` — схема
«база Niko + наша подверсия»: 0.1.88.1. Мерж `d3df0fe1a` сохранил эту схему (**вариант C**): продукт
0.2.38 (как у апстрима), движок **0.1.90.1** (база Niko 0.1.90 + первая подверсия форка), metal
0.1.90.1-metal, ncsy 0.1.90.1. Суффиксы невозможны: парсер feed требует число-only, пакует до четырёх
компонент, поэтому 0.1.90.1 = (0,1,90,1) строго больше 0.1.90 = (0,1,90,0).

`c74795960` (2026-12-23) дотянул манифест релиза: в `docs/data/release.json` `control_version` и
`engine_version` 0.1.90 → 0.1.90.1 (на момент мержа файл остался «в апстрим-виде»), регенерирован
`docs/CAPABILITIES.md`, закрыты унаследованные пробелы bench-index (`docs/bench-results/README.md`) и
settings-register (`terminal/data/settings-register.json`, +66 строк getenv-записей). Это постоянный
патч: апстрим-манифест заморожен на апстрим-версиях, форк-версия X.Y.Z.W от него отходит.
`MIN_RUNTIME` 0.1.81 в воркфлоу — порог рантайма, не номер релиза.

**Наблюдение:** апстрим ушёл вперёд — 0.2.39 (движок 0.1.91, `0e462ef1a`) и 0.2.40 (control 0.1.92,
`715c2c3b1`); пин форка 0.1.90.1 уже числом **ниже** апстримских. При следующем слиянии пины придётся
снова согласовывать по варианту C (база 0.1.91/0.1.92 + подверсия форка). Замечание старого документа
про серию 0.2.37 закрыто: все 6 её коммитов вошли в форк через `d3df0fe1a` (проверено: каждый —
ancestor `dcdffb052`).

### 5. Документация

- **Заметка о форке (`92a03b2fd`)** — в начало `README.md` добавлен блок «This is a fork» со ссылкой на
  `Niko1221/Strata` и упоминанием, что оригинал и MIT-лицензия принадлежат Niko1221.
- **Замена путей Niko1221/Strata → toshiroakio/Strata (`4cd15a33a`)** — 32 файла: clone-URL, установочные
  однострочники, ссылки на релизы и загрузки, ссылки на issues/advisories, бейдж загрузки; `README.md`,
  `AGENTS.md`, актуальные `docs/*.md`, семь `docs/lang/README.*.md`, `.github/CONTRIBUTING.md`,
  `SECURITY.md`, шаблоны issue-форм; пины `terminal/tests/terminal/test_net_install_sh.py` следуют за
  доками. **Сохранено как атрибуция, не как пути:** заметка о форке в README, MIT-копирайт (LICENSE не
  тронут), `github.com/sponsors/Niko1221` и бейдж лицензии, нумерованные ссылки на апстрим (pull/NNN,
  issues/NNN, SHA) в DETAILS/AMD_HIP/MULTI_GPU/архивных страницах, адрес подписанного feed в UPDATES.md/
  SAFETY.md (в коде `DEFAULT_FEED` — `terminal/strata_cli/update_cmd.py` — по-прежнему указывает на
  Niko1221: код намеренно не менялся, форк доставляет «копией+пином»). Nota bene: у форка отключены
  issues (проверено API 2026-12-23), поэтому заменённые ссылки на issues ведут на отключённую страницу.
- **Русский README (`c6a0e7247`)** — новый `docs/lang/README.ru.md` и ссылка «Русский» в языковой панели
  `README.md` и всех остальных `docs/lang/README.*.md`.
- **Исследования V100 (`docs/research/`, заметки, часть на русском):**
  - `e7234cefd` + `737eb323b` + `c2ddb0ff1` + `ade2143fc` — `STRATA_V100_LAB.md`: разведка и план
    бэкпорта для стенда 4× Tesla V100-SXM2-32GB (sm_70, CUDA 12); кандидат b763bb3; описание реализации
    spill-лаборатории; результаты host-валидации и параллельной CI-валидации.
  - `69179ebab` — `V100_DFLASH2_RU_MATRIX.md`: матрица приёмки русскоязычных возможностей DFlash2 на
    V100; статус: методика восстановлена по комьюнити-источникам, инференс на V100 не запускался.
  - `b990ed859` + `b6f1fd80c` + `7f9485dc8` — `V100_PLE_RAM_RELIEF.md`: эксперимент «ограниченный RAM /
    direct-I/O» для PLE; хост-хелпер ёмкости закоммичен, GPU/SSD-замеры не выполнялись.
- **Этот документ (`f55a6f988`, пересобран 2026-12-23)** — `docs/FORK-DIFFS.md`, двуязычный.

### 6. Фиксы после слияния 0.2.38 (2026-12-22..23)

После мерж-коммита `d3df0fe1a` в форк-ветку легли:

- **`8047ec0b2`** (2026-12-23 04:02) — линк-фикс двух undefined-reference сломов, пришедших с апстримом:
  CUDA-гард W8A8 в `dense_i8_tc.cu` + SYCL `slot_capacity` в `expert_cache.cpp`. Закреплён как
  `patches/sm70-dense-i8-link-8047ec0b.patch` — подробности в §7.
- **`c74795960`** (2026-12-23 01:47) — Docs-тай: `docs/data/release.json` 0.1.90 → 0.1.90.1
  (control/engine), регенерация `docs/CAPABILITIES.md`, пробелы bench-index и settings-register
  (подробнее в §4).
- **Батч из 9 py-фиксов** (2026-12-23 04:29..04:36, вершина батча — текущий `cd869f7c8`): два
  содержательных + семь тестовых, все — следствие 0.2.38 (семейство Muse-Glimmer и его переезды):
  - `bcc5b9ad2` glimmer: `is_glimmer_model_path` в `terminal/serve/glimmer_kind.py` читает Windows-путь
    на любой ОС;
  - `55af722a8` intel: гейт Arc-карт в `terminal/strata_control/intel_app.py` считает Windows SYCL-движок
    Glimmer; Mac маршрут не видит;
  - тесты: `df76c2dee` (Mac model list: шесть сборок Muse-Glimmer), `c6f537692` (окно Mac-диспетчера
    снова достаёт до Control-пути), `1c9f2e91b` (ленивый setup-импорт апдейтера — single-pass обновление),
    `1082ffcc0` (три новых spawn-сайта, принёсших мерж), `aa0cb5122` (`--effort medium` — уровень
    Glimmer, который принимает launch-парсер), `d09c7cbf7` (перенесённая секция про картинки — правило
    ридера 23 GB), `cd869f7c8` (правило размещения Glimmer в V100 menu-тесте).
- **CI:** `154b2ae6a` (paths-ignore + concurrency, см. §3) и `42ead96c3` (execute-биты, см. §3; первый
  родитель мерж-коммита).

**Замечание про окончания строк:** мерж `d3df0fe1a` при разрешении конфликтов нормализовал
`engine/src/nemochonk/sycl/ncsy/CMakeLists.txt` и `ncsy_main.cpp` из CRLF в LF (902 строки «изменены»
в диффе мерж-коммита против первого родителя). Содержательно в этих файлах расходится с апстримом только
строка версии (`NCSY_VERSION 0.1.85` → `0.1.90.1`). Поэтому «сырой» трёхточечный дифф (+3911/−1112)
завышен; с `--ignore-cr-at-eol` — +3011/−212.

### 7. Патч `patches/sm70-dense-i8-link-8047ec0b.patch`

**Что:** `git format-patch -1 8047ec0b2b4142bf832a88a19d6b3939a6f2332d` — линк-фикс после слияния 0.2.38,
закреплённый отдельным файлом (та же конвенция, что и `patches/lwyeo-layer-split-spill-b763bb3.patch`:
патч-файлы лежат в корне `patches/`). 2 файла, +4/−2:
`engine/src/kernels/cuda/dense_i8_tc.cu` и `engine/sycl/src/core/expert_cache.cpp`.

**Что чинит (два undefined-reference слом-лина, пришедших с `dcdffb052`):**

1. **CUDA (q4_lite, ARCHS 60;61;70).** W8A8 repack-ядра (`repack_q8_0_to_row_w8a8_kernel`,
   `repack_q6_k_to_row_w8a8_kernel`) определены внутри
   `#if !defined(__HIPCC__) && STRATA_DENSE_I8_SM80` (dense_i8_tc.cu:6755), а макрос
   `STRATA_DENSE_I8_SM80` равен 1 только при `__CUDA_ARCH__ >= 750` (макрос :65-69). На device-проходах
   sm_60/61/70 определения исчезают, тогда как host-лончеры в `dense_i8_tc_w8a8_prepare` (:7085, :7087)
   ссылаются на ядра безусловно → финальный линк падает. Фикс: снять арх-гард с блока определений по
   уже существующему в дереве паттерну (`dense_q8_0_tc_prefill_sm80_kernel` :1622-1629: ядро определяется
   всегда, тело само-гейтнуто). Поведение рантайма на sm_70 не меняется: лончеры сохраняют свои
   `STRATA_DENSE_I8_SM80`-гарды, `dense_i8_tc_w8a8_prepare` отказывает при
   `ComputeCapabilityMajor < 8` (:7058), W8A8-путь дополнительно требует `STRATA_VERIFY_W8A8=1`.
2. **SYCL (дефолтная геометрия).** `ExpertCache::slot_capacity` объявлен безусловно
   (`expert_cache.hpp:204`) и безусловно определён в CUDA-ядре (`engine/src/core/expert_cache.cpp:838`),
   но SYCL-определение сидел внутри `#if defined(STRATA_HAVE_Q4S)`
   (`engine/sycl/src/core/expert_cache.cpp:1031`), а borrow-tracking быстрый путь
   (`engine/sycl/src/program/generate.cpp:12877`) вызывает его вне любого Q4S-блока → undefined
   reference. Фикс: определение перенесено выше гарда; оно читает только `slots_` и header-inline
   `slot_room()` (`expert_cache.hpp:259`) — всегда доступные.

Изменений алгоритмов нет; только build-совместимость.

**Почему апстрим досылает сломанный гард.** Поддерживаемый CUDA-пол апстрима — sm_75: заголовок
`engine/CMakeLists.txt` говорит, что ядрам нужны sm_80+ (tf32 mma, bf16), а
`engine/cmake/backends/cuda.cmake` отказывает конфигуциям ниже 75 без `STRATA_EXPERIMENTAL_SM60`,
у которого help-текст прямо пишет «upstream does not support it». Внутри поддерживаемого диапазона
макрос `STRATA_DENSE_I8_SM80` равен 1 на всех device-проходах, поэтому узкий гард там ничего не ломает;
дефолтный список архитектур апстрим-пака cuda12 — `60;61;70;75;80;86;120;89`, т.е. в него входят и проходы
75+, где определения эмитируются и линк проходит (`tools/packaging/build_cuda_linux.sh`).
Форк же в CI собирает **только** 60;61;70 под V100-стенд (`fork-engine-build.yml`: `ARCHS '60;61;70'`;
`build_cuda_linux.sh`: `sm60=ON` → `-DSTRATA_EXPERIMENTAL_SM60`) — единственная конфигурация, где
гейтнутые определения исчезают вовсе, а host-ссылки остаются.

**Риск возврата при будущих мержах.** Апстрим починил оба слома сам, в серии 0.2.39 (ещё не слито):
`5b8c2188c` снял те же гарды `STRATA_DENSE_I8_SM80` — все три места в `dense_i8_tc.cu` (патч форка снял
только блок определений; два host-гарда на :7052/:7112 остались), и `8a7e41e47` перенёс `slot_capacity`
выше Q4S-гарда (то же разрешение). При слиянии 0.2.39/0.2.40 ожидайте конфликты ровно в этих двух
файлах; корректное разрешение — **взять апстрим-версию** (патч форка становится избыточным, а оставшиеся
host-гарды апстрим снимет тоже). Если мерж молча потеряет апстрим-фикс, линк движка на sm_60/61/70
сломается снова — это ловит CI-нога движка `fork-engine-build.yml`.

**Как пере-применять:**

```sh
git am patches/sm70-dense-i8-link-8047ec0b.patch    # либо: git apply patches/sm70-dense-i8-link-8047ec0b.patch
```

- Если в дереве уже есть апстрим-фиксы `5b8c2188c` / `8a7e41e47`: хунки уже применены — `git am`
  скажет «previously applied» или даст пустой/конфликтующий патч; в этом случае патч **не** применять,
  проверить гарды (ниже) и идти дальше.
- Ожидаемые конфликты при наложении на 0.2.38-дерево: почти нет (патч создавался против него); при
  наложении на дерево с уже изменёнными строками :6755/:1031 — конфликты в двух хунках.
- Проверка (без локальных C++-сборок — правило проекта):
  - `grep -c '!defined(__HIPCC__) && STRATA_DENSE_I8_SM80' engine/src/kernels/cuda/dense_i8_tc.cu`:
    3 — база `dcdffb052` (слом), 2 — после патча форка (остались два host-гарда), 0 — после полного
    апстрим-фикса `5b8c2188c`;
  - `slot_capacity` в `engine/sycl/src/core/expert_cache.cpp` — вне `#if defined(STRATA_HAVE_Q4S)`;
  - настоящая проверка — зелёная линк-нога движка в CI (`fork-engine-build.yml`, ARCHS 60;61;70).

### 8. V100-исследовательские ветки (не в `main`)

Помимо `main`, на `origin` 14 веток; `docs/research/` (3 заметки, §5) — опубликованная часть этих
исследований. Состояние на `cd869f7c8` (ahead = коммитов, которых нет в `main`):

| ветка | ahead | последний коммит | тема |
|---|---|---|---|
| `strata-v100-lab` | 0 (влито) | `ade2143fc` 2026-12-20 | V100-лаборатория; триггер `strata-v100-host.yml` |
| `fix/sm70-dense-i8-link` | 0 (влито) | `8047ec0b2` 2026-12-23 | линк-фикс = §7 |
| `exp/v100-ple-rowcache-ab` | 43 | `1aa03bca0` 2026-12-22 | PLE row-cache A/B + телеметрия |
| `exp/v100-ple-io-uring` | 28 | `ccf552064` 2026-12-22 | opt-in io_uring PLE backend (в `main` не входил) |
| `test/v100-spill-staging` | 17 | `f40a5fbf0` 2026-12-22 | staging spill-тестов, CUDA cleanroom |
| `exp/v100-dflash2-ru-matrix` | 11 | `f2c265e19` 2026-12-22 | DFlash2 RU-матрица: тесты приёмки |
| `exp/v100-bahooo-policy-eval` | 3 | `9f09bbbc0` 2026-12-22 | политика bahooo: оценка |
| `exp/v100-alesha-nonkernel-eval` | 2 | `08c61ec8f` 2026-12-22 | Alesha non-kernel: провенанс |
| `chore/v100-pin-engine-0184` | 2 | `77d6121d5` 2026-12-22 | пин прода-движка 0.1.88.1 в доках |
| `exp/v100-qsa-live-blocks` | 2 | `dbccb93de` 2026-12-22 | QSA live blocks: воспроизводимость армов |
| `exp/v100-qwen4-control-baseline` | 1 | `057e59562` 2026-12-22 | контрольный базлайн Qwen4 4×V100 |
| `exp/v100-kqd-gdntc-sm70-study` | 1 | `4488ad382` 2026-12-22 | пределы портируемости KQD/GDN TC на sm_70 |
| `exp/v100-jb-arch-ideas` | 1 | `187ead321` 2026-12-22 | идеи архитектуры JetBrains для V100 |
| `exp/v100-hardin22-concepts` | 1 | `95c8bda5f` 2026-12-22 | концепты Hardin22 dual-GPU для V100 |

Ветки также могут отставать от `main` (после мержа 0.2.38 все они ниже); числа ahead — только «своих»
коммитов. Research-ветки — черновики идей; в `main` попадает только проверенное.

### 9. Прочее

- **Калькулятор PLE row-cache (`d04d68520`, `b4e92e65a`, `c3b3f7a3a`, `8870b077f`, `dc4cd6ad8`, `85228ea58`)** —
  `bench/v100/ple_cache_rows.py` + тесты: перевод бюджета RAM (64/128/256/512 МиБ) в число
  `--ple-row-cache` строк; оценка включает payload кеша, uint32-ключ строки на слот и один байт
  замещения на 8-way-набор; исключает накладные расходы аллокатора. Ёмкость выравнивается по размеру
  полного 8-way-набора, точная целочисленная арифметика, округление до полного набора. Связан с
  `V100_PLE_RAM_RELIEF.md`.
- **Merge-коммит `9c53241c0`** (2026-12-21 10:45 +0300) — влил `upstream/main` на `69332f62e`
  (серия 0.2.36; 154 файла, +26599/−3200 против первого родителя). Конфликты в 10 файлах версий
  разрешены чисто (combined-diff пуст).
- **Merge-коммит `d3df0fe1a`** (2026-12-22 23:09 +0300) — влил `upstream/main` на `dcdffb052`
  (36 коммитов апстрима, включая `v0.2.38` = `91eb3c22e` + 2 поста-теговых). Вариант C сохранён (§4),
  `update_keys.json` — оба ключа, форк-файлы (воркфлоу, Workers Card, `docs/research/`, этот документ) —
  без изменений; 15 файлов версий/спилл-конфликтов разрешены (сообщение мерж-коммита).
- **Мерж сделал `dcdffb052` базой** — всё, что апстрим имел на этот момент, уже в форке; трёхточечная
  диффа (`upstream/main...origin/main`) = ровно изменения форка (числа — в шапке).

### Апстрим впереди форка (85 коммитов, серии 0.2.39 + 0.2.40 — не слито)

`dcdffb052..v0.2.39` (`4258c7b21`) — 84 коммита; `v0.2.39..715c2c3b1` (`v0.2.40` = текущий
`upstream/main`) — 1 коммит. Полный список: `git log --oneline main..upstream/main`. Форк-релевантные:

| коммит | тема |
|---|---|
| `0e462ef1a` | Release: Strata 0.2.39 / движок 0.1.91 |
| `715c2c3b1` | Strata 0.2.40 / Control 0.1.92 (= `upstream/main`, тег `v0.2.40`) |
| `5b8c2188c` | build: qsa_decode_attn template arg, ngram AVX2 include, **sm_61 w8a8 link** (#10693, #10712, PR #10678) — тот же класс CUDA-гарда, что и патч форка (§7) |
| `8a7e41e47` | sycl: **slot_capacity link without Q4S** (#10770), гейт Win bmg-g21 архов, Win UR DLL — тот же SYCL-фикс, что и патч форка (§7) |
| `b17f8530a` | nemochonk(ncx): mixed-arch peer-pool dispatch, >65535 gridDim.y, **Tesla P100 sm_60 split** |
| `d8443d695` | dsv41(cuda): снять `__grid_constant__` — **sm_61 Pascal** совместимость |
| `22564c358` | serve: сохранить `--dmtp5` на **NVIDIA V100** PG500-216 |
| `4258c7b21` | dsv41(sycl): CUDA/**Pascal**/GB10 host stubs (= тег `v0.2.39`) |

Заметка: апстрим 0.2.39 активно чинит Pascal/Volta-сборки — расхождение форка по линку (§7) после
слияния уменьшится или исчезнет (апстрим-фиксы superset'ят патч форка).

---

## Differences from upstream

### 1. Engine: SSD spill for layer-split (C++, backport of lwYeo/Strata b763bb3)

**What:** conversations under layer-split (model split by layers across GPUs — the fork's production stand
is 4× Tesla V100-SXM2-32GB, see `docs/research/STRATA_V100_LAB.md`) are persisted to the conversation
cache's SSD tier: one session file per stage (`conv-N.session`, `conv-N.sK.session`), SPM3 index format
(file count after the magic; SPM2 keeps the loop_key index, SPM1 the plain one), part and byte counting,
validation of all stage files at adoption, cleanup of partially written entries, at most 64 stages (index
format limit). With `--conversation-spill-persist`, QUIT first writes the current and every RAM-parked
conversation to disk.

**Why:** open upstream issue #6355 — spill/session files cannot serialize `stage_images`, so at RAM
eviction long layer-split conversations are lost and re-prefill costs tens of seconds. The candidate was
found in the V100 research: [lwYeo/Strata b763bb3](https://github.com/lwYeo/Strata/commit/b763bb380e78e4f1fdbe283b45142ac66a826479)
(claims base 0.1.84). The fork attached the patch file and ported the logic into its own tree.

**Key commits:** `b8945f716` (patch file `patches/lwyeo-layer-split-spill-b763bb3.patch`), `ced24a1a1`
(`generate.cpp`: removed `stages.empty()` gates, QUIT flush), `9aed74dc6` (`conversation_spill.hpp`
+76/−40: stage files, SPM3), `76b9ae2ee` (spill test), `7230e35b3` (`server.py`: 300 s QUIT wait with
`--conversation-spill-persist`), `82fb6ff0b` (≤64 stages), tests `10d5435a4`, `f2db5cec7`, `478b741b2`,
`a29cbf2ed`.

**The 0.2.38 merge kept this as a superset:** in `d3df0fe1a`, `conversation_spill.hpp` resolved as
fork-layer-split/SPM3 + upstream-peer-spill/ram_short, and the QUIT-persist in `generate.cpp` combines
the fork's evict-all with upstream's spill_live/spill_persist_one (see the merge commit message).

**Key files:** `engine/include/strata/core/conversation_spill.hpp`, `engine/src/program/generate.cpp`,
`engine/src/core/conversation_spill_test.cpp`, `patches/lwyeo-layer-split-spill-b763bb3.patch`.

### 2. Terminal: serve / control / web

- **q4_lite SSD-tier metrics (`49614a041`)** — `ConvCacheLog` in `terminal/serve/server.py` parses the
  q4_lite engine's SSD-tier lines ("SSD tier in …", "spilled N tokens …", "read N tokens back …",
  "kept across restarts …", "no SSD tier", "saved for the next start …") into the same `disk_*` fields
  as the Inkling disk layer. Test: `terminal/serve/test_conv_cache_q4_log.py` (new).
  *Why:* the q4_lite SSD tier state was not reported in conversation cache metrics before.
- **Conversation cache RAM budget, split-GGUF (`d9e9af009`)** — `model_mib()` in
  `terminal/strata_control/conversation_cache_size.py` now sums **all** parts of a split GGUF
  (`…-00001-of-00006.gguf`), not just the first file. *Why:* the budget subtracts the model size before
  loading; the first part (a few MB of metadata) understates the model — the engine reads every part,
  so the budget was overstated. **Note:** the `--conversation-cache-mib` flag itself is an upstream
  feature (present in both trees); the fork's difference is only the all-parts accounting.
- **Shutdown policy (`62ded511f`, `d0fb26d4d`, `1671c2e7f`)** — extracted pure helper
  `terminal/serve/shutdown_policy.py` (`conversation_spill_quit_wait`): 300 s QUIT wait with
  `--conversation-spill-persist`, else default; `server.py` uses it; test
  `terminal/serve/test_shutdown_policy.py` (new). *Note:* `62ded511f` wires the import before the file
  exists (`d0fb26d4d`) — the tree at `62ded511f` does not import; the net effect of the three commits
  together is what is described.
- **Workers card in the Monitor view (`f358b1c2c`)** — `terminal/serve/web/workers-card.js` + `.css`
  (new), wired in from `index.html` (lines 11 and 354). One row per engine batch slot (`live.slots` from
  `/metrics`), only when the run config sets `parallel: N`; per-slot tok/s is a window rate (10 s
  window), not the decaying mean. *Why:* local UI patch for issue #2857 — the upstream PR #2858 was
  closed as "not planned" (see the file header). The server reads `serve/web/*` from disk on every
  request, so a browser refresh suffices; no service restart.

### 3. CI / releases / packaging

- **Fork engine build workflow (`6fb5add57`, `e95a40dd6`, `987bb9386`, `9c2835a17`, `42ead96c3`, `154b2ae6a`)** —
  `.github/workflows/fork-engine-build.yml`: push to `main` + manual dispatch; container
  `nvidia/cuda:12.9.1-devel-ubuntu22.04`, shape `q4_lite`, archs `60;61;70` (V100 stand only), ccache,
  venv build (cmake/ninja from `terminal/requirements-build.txt`, not the system ones). Later fixes:
  venv cmake on PATH and q4_lite defaults on push (`e95a40dd6`), `$PWD` instead of `github.workspace`
  for the venv in container jobs (`987bb9386`), restoring execute bits before packing — artifact
  extraction drops them and `elf_check` refuses the package (`42ead96c3`), `paths-ignore`
  (`docs/**`, `**.md`) and a per-ref concurrency group (`154b2ae6a`). This document's rebuild adds
  `patches/**` to `paths-ignore` (patch files are inert).
- **Signed feed release from every push (`9c2835a17`)** — same workflow, `release` job: downloads
  engine+terminal artifacts, writes the signing key from the `STRATA_FEED_KEY` secret, rebuilds the
  public half, computes a monotonic feed sequence (latest published feed + 1, floor 100001), runs
  `feed_tool sign-package / pack-engine / pack-control / build-feed`, verifies the feed offline, creates
  ONE full (non-draft) release with archives + `install-manifest.txt` + `.sig` + `strata-feed.json`
  (feed last) and publishes it. Every release re-carries all archives the feed names (clients read
  `.../releases/latest/download`).
- **Fork feed key (`7f2805e28`)** — `terminal/strata_control/update_keys.json` gained a second trusted
  Ed25519 key, the fork's own (`key_id 69cfdb5e5a783733`), beside the upstream one
  (`5d1bc23abbeffd0d` stays first so existing upstream-signed engines keep verifying at start);
  `app_minisign_public` untouched. `terminal/tests/terminal/test_release_keys.py` expects the two-key
  set and validates each `key_id`. (Only key identifiers are included in this document, never values.)
- **V100 host checks (`ce8dafc44`, `e06977250`, `7b857ad68`, `96c62cba6`, `0040b3c48`, `5ccb8f2f8`)** —
  `.github/workflows/strata-v100-host.yml`: host-only spill/shutdown/PLE-helper tests; spill tests
  compiled as C++20; parallel jobs; spill test verified through the engine CMake target; trigger paths
  cover the spill integration files. NOTE: triggers on push to branch `strata-v100-lab` (not `main`),
  path-filtered, plus `workflow_dispatch`.

### 4. Versions (variant C)

Pin history: `5326cc118` — 0.1.86 (first fork release); `88a761a24` — single clean number 0.1.89 after
merging upstream v0.2.36 (the merged tree was version-inconsistent: upstream's unreleased hotfix 0.1.88);
`e911cbb40` — the "Niko base + our sub-version" scheme: 0.1.88.1. Merge `d3df0fe1a` preserved that
scheme (**variant C**): product 0.2.38 (as upstream), engine **0.1.90.1** (Niko base 0.1.90 + the fork's
first), metal 0.1.90.1-metal, ncsy 0.1.90.1. Suffix schemes are impossible: the feed parser
fullmatches numeric-only versions and pads to four components, so 0.1.90.1 = (0,1,90,1) sorts strictly
above 0.1.90 = (0,1,90,0).

`c74795960` (2026-12-23) aligned the release manifest: `docs/data/release.json` `control_version` and
`engine_version` 0.1.90 → 0.1.90.1 (at merge time the file stayed in the upstream view), regenerated
`docs/CAPABILITIES.md`, closed inherited bench-index (`docs/bench-results/README.md`) and
settings-register (`terminal/data/settings-register.json`, +66 getenv entries) gaps. This is a standing
patch: the upstream manifest is frozen at upstream versions; the fork's X.Y.Z.W diverges from it.
`MIN_RUNTIME` 0.1.81 in the workflow is a runtime floor, not a release number.

**Observation:** upstream moved ahead — 0.2.39 (engine 0.1.91, `0e462ef1a`) and 0.2.40 (control 0.1.92,
`715c2c3b1`); the fork's pin 0.1.90.1 is now numerically **below** upstream's numbers. The next merge
will require re-aligning the pins under variant C again (base 0.1.91/0.1.92 + the fork's sub-version).
The old document's note about the 0.2.37 series is closed: all 6 of its commits entered the fork via
`d3df0fe1a` (verified: each is an ancestor of `dcdffb052`).

### 5. Documentation

- **Fork notice (`92a03b2fd`)** — "This is a fork" block at the top of `README.md`, linking
  `Niko1221/Strata` and stating the original project and its MIT license belong to Niko1221.
- **Path replacements Niko1221/Strata → toshiroakio/Strata (`4cd15a33a`)** — 32 files: clone URLs,
  install one-liners, release and download links, issue and advisory links, download badge; `README.md`,
  `AGENTS.md`, current `docs/*.md`, seven `docs/lang/README.*.md`, `.github/CONTRIBUTING.md`,
  `SECURITY.md`, issue-template forms; `terminal/tests/terminal/test_net_install_sh.py` pins follow the
  docs. **Kept as attribution, not paths:** the README fork notice, MIT copyright (LICENSE untouched),
  `github.com/sponsors/Niko1221` and the license badge, numbered upstream citations (pull/NNN,
  issues/NNN, SHAs) in DETAILS/AMD_HIP/MULTI_GPU/archived pages, the signed-feed address in UPDATES.md/
  SAFETY.md (the code's `DEFAULT_FEED` — `terminal/strata_cli/update_cmd.py` — still points at Niko1221:
  the code deliberately unchanged; the fork delivers by copy+pin). Note: the fork has issues disabled
  (verified via API 2026-12-23), so replaced issue links lead to a disabled-issues page.
- **Russian README (`c6a0e7247`)** — new `docs/lang/README.ru.md` and a "Русский" link in the language
  bar of `README.md` and all other `docs/lang/README.*.md`.
- **V100 research (`docs/research/`, notes, partly in Russian):**
  - `e7234cefd` + `737eb323b` + `c2ddb0ff1` + `ade2143fc` — `STRATA_V100_LAB.md`: research and backport
    plan for the 4× Tesla V100-SXM2-32GB stand (sm_70, CUDA 12); candidate b763bb3; spill-lab
    implementation write-up; host validation and parallel CI validation results.
  - `69179ebab` — `V100_DFLASH2_RU_MATRIX.md`: Russian acceptance, latency and quality matrix for
    DFlash2 on V100; status: methodology reconstructed from community sources, no V100 inference run.
  - `b990ed859` + `b6f1fd80c` + `7f9485dc8` — `V100_PLE_RAM_RELIEF.md`: bounded RAM / direct-I/O
    experiment for PLE; host-side capacity helper committed, GPU/SSD measurements not run.
- **This document (`f55a6f988`, rebuilt 2026-12-23)** — `docs/FORK-DIFFS.md`, bilingual.

### 6. Fixes after the 0.2.38 merge (2026-12-22..23)

Landed on the fork branch after merge commit `d3df0fe1a`:

- **`8047ec0b2`** (2026-12-23 04:02) — the link fix for two undefined-reference breaks that came in with
  upstream: the CUDA W8A8 guard in `dense_i8_tc.cu` + SYCL `slot_capacity` in `expert_cache.cpp`. Pinned
  as `patches/sm70-dense-i8-link-8047ec0b.patch` — details in §7.
- **`c74795960`** (2026-12-23 01:47) — Docs-tie: `docs/data/release.json` 0.1.90 → 0.1.90.1
  (control/engine), `docs/CAPABILITIES.md` regeneration, bench-index and settings-register gaps
  (more in §4).
- **A batch of 9 py fixes** (2026-12-23 04:29..04:36, batch tip = current `cd869f7c8`): two substantive
  + seven test fixes, all consequences of 0.2.38 (the Muse-Glimmer family and its moves):
  - `bcc5b9ad2` glimmer: `is_glimmer_model_path` in `terminal/serve/glimmer_kind.py` reads a Windows
    path on any OS;
  - `55af722a8` intel: the Arc card gate in `terminal/strata_control/intel_app.py` counts Glimmer's
    Windows SYCL engine; a Mac never sees the route;
  - tests: `df76c2dee` (Mac model list: six Muse-Glimmer builds), `c6f537692` (the Mac dispatch window
    reaches the Control path again), `1c9f2e91b` (the updater's lazy setup import — single-pass update),
    `1082ffcc0` (the three spawn sites the merge brought in), `aa0cb5122` (`--effort medium` — Glimmer's
    level, which the launch parser accepts), `d09c7cbf7` (the moved picture section — the 23 GB reader
    rule), `cd869f7c8` (Glimmer keeps its own placement rule in the V100 menu test).
- **CI:** `154b2ae6a` (paths-ignore + concurrency, see §3) and `42ead96c3` (execute bits, see §3; first
  parent of the merge commit).

**Line-endings note:** merge `d3df0fe1a` normalized `engine/src/nemochonk/sycl/ncsy/CMakeLists.txt` and
`ncsy_main.cpp` from CRLF to LF while resolving conflicts (902 lines "changed" in the merge commit's
diff against its first parent). Content-wise these files differ from upstream only in the version line
(`NCSY_VERSION 0.1.85` → `0.1.90.1`). That is why the raw three-dot diff (+3911/−1112) is inflated; with
`--ignore-cr-at-eol` it is +3011/−212.

### 7. The patch `patches/sm70-dense-i8-link-8047ec0b.patch`

**What:** `git format-patch -1 8047ec0b2b4142bf832a88a19d6b3939a6f2332d` — the post-merge link fix,
pinned as a standalone file (same convention as `patches/lwyeo-layer-split-spill-b763bb3.patch`: patch
files live in the `patches/` root). 2 files, +4/−2: `engine/src/kernels/cuda/dense_i8_tc.cu` and
`engine/sycl/src/core/expert_cache.cpp`.

**What it fixes (two undefined-reference link breaks that came in with `dcdffb052`):**

1. **CUDA (q4_lite, ARCHS 60;61;70).** The W8A8 repack kernels (`repack_q8_0_to_row_w8a8_kernel`,
   `repack_q6_k_to_row_w8a8_kernel`) are defined inside
   `#if !defined(__HIPCC__) && STRATA_DENSE_I8_SM80` (dense_i8_tc.cu:6755), and the macro
   `STRATA_DENSE_I8_SM80` is 1 only when `__CUDA_ARCH__ >= 750` (macro at :65-69). On sm_60/61/70 device
   passes the definitions vanish, while the host launchers in `dense_i8_tc_w8a8_prepare` (:7085, :7087)
   reference the kernels unconditionally → the final link fails. Fix: drop the arch gate from the
   definition block, following the pattern already in the tree (`dense_q8_0_tc_prefill_sm80_kernel`
   :1622-1629: the kernel is always defined, the body self-guards). Runtime behaviour on sm_70 is
   unchanged: the launchers keep their own `STRATA_DENSE_I8_SM80` guards, `dense_i8_tc_w8a8_prepare`
   refuses `ComputeCapabilityMajor < 8` (:7058), and the W8A8 path additionally needs
   `STRATA_VERIFY_W8A8=1`.
2. **SYCL (default geometry).** `ExpertCache::slot_capacity` is declared unconditionally
   (`expert_cache.hpp:204`) and defined unconditionally in the CUDA core
   (`engine/src/core/expert_cache.cpp:838`), but the SYCL definition sat inside
   `#if defined(STRATA_HAVE_Q4S)` (`engine/sycl/src/core/expert_cache.cpp:1031`), while the
   borrow-tracking fast path (`engine/sycl/src/program/generate.cpp:12877`) calls it outside any Q4S
   block → undefined reference. Fix: the definition moved above the guard; it only reads `slots_` and
   the header-inline `slot_room()` (`expert_cache.hpp:259`) — both always available.

No algorithm changes; build-compatibility only.

**Why upstream keeps sending the broken guard.** Upstream's supported CUDA floor is sm_75: the
`engine/CMakeLists.txt` header says the kernels need sm_80+ (tf32 mma, bf16), and
`engine/cmake/backends/cuda.cmake` refuses configurations below 75 without `STRATA_EXPERIMENTAL_SM60`,
whose help text says "upstream does not support it". Inside the supported range the macro
`STRATA_DENSE_I8_SM80` is 1 on every device pass, so the narrow gate breaks nothing there — and upstream's
cuda12 package default arch list is `60;61;70;75;80;86;120;89`, i.e. it includes 75+ passes where the
definitions are emitted and the link succeeds (`tools/packaging/build_cuda_linux.sh`).
The fork's CI builds **only** 60;61;70 for the V100 stand (`fork-engine-build.yml`: `ARCHS '60;61;70'`;
`build_cuda_linux.sh`: `sm60=ON` → `-DSTRATA_EXPERIMENTAL_SM60`) — the only configuration where the
gated definitions disappear entirely while the host references remain.

**Regression risk at future merges.** Upstream fixed both breaks itself, in the 0.2.39 series (not yet
merged): `5b8c2188c` dropped the same `STRATA_DENSE_I8_SM80` guards — all three places in
`dense_i8_tc.cu` (the fork's patch dropped only the definition block; the two host guards at :7052/:7112
remained), and `8a7e41e47` moved `slot_capacity` above the Q4S guard (same resolution). When merging
0.2.39/0.2.40, expect conflicts in exactly these two files; the correct resolution is to **take the
upstream version** (the fork's patch becomes redundant, and upstream also drops the remaining host
guards). If a merge silently loses the upstream fix, the engine link on sm_60/61/70 breaks again — the
`fork-engine-build.yml` engine leg catches it.

**How to re-apply:**

```sh
git am patches/sm70-dense-i8-link-8047ec0b.patch    # or: git apply patches/sm70-dense-i8-link-8047ec0b.patch
```

- If the tree already has the upstream fixes `5b8c2188c` / `8a7e41e47`: the hunks are already applied —
  `git am` will say "previously applied" or produce an empty/conflicting patch; in that case do **not**
  apply it, verify the guards (below) and move on.
- Expected conflicts when applying onto the 0.2.38 tree: nearly none (the patch was made against it);
  onto a tree where lines :6755/:1031 already changed — conflicts in the two hunks.
- Verification (no local C++ builds — project rule):
  - `grep -c '!defined(__HIPCC__) && STRATA_DENSE_I8_SM80' engine/src/kernels/cuda/dense_i8_tc.cu`:
    3 — base `dcdffb052` (broken), 2 — after the fork's patch (two host guards remain), 0 — after the
    full upstream fix `5b8c2188c`;
  - `slot_capacity` in `engine/sycl/src/core/expert_cache.cpp` — outside `#if defined(STRATA_HAVE_Q4S)`;
  - the real check — a green engine link leg in CI (`fork-engine-build.yml`, ARCHS 60;61;70).

### 8. V100 research branches (not in `main`)

Besides `main`, `origin` carries 14 branches; `docs/research/` (3 notes, §5) is the published part of
this research. State at `cd869f7c8` (ahead = commits not in `main`):

| branch | ahead | last commit | topic |
|---|---|---|---|
| `strata-v100-lab` | 0 (merged) | `ade2143fc` 2026-12-20 | V100 lab; triggers `strata-v100-host.yml` |
| `fix/sm70-dense-i8-link` | 0 (merged) | `8047ec0b2` 2026-12-23 | the link fix = §7 |
| `exp/v100-ple-rowcache-ab` | 43 | `1aa03bca0` 2026-12-22 | PLE row-cache A/B + telemetry |
| `exp/v100-ple-io-uring` | 28 | `ccf552064` 2026-12-22 | opt-in io_uring PLE backend (never in `main`) |
| `test/v100-spill-staging` | 17 | `f40a5fbf0` 2026-12-22 | spill-test staging, CUDA cleanroom |
| `exp/v100-dflash2-ru-matrix` | 11 | `f2c265e19` 2026-12-22 | DFlash2 RU matrix: acceptance tests |
| `exp/v100-bahooo-policy-eval` | 3 | `9f09bbbc0` 2026-12-22 | bahooo policy: evaluation |
| `exp/v100-alesha-nonkernel-eval` | 2 | `08c61ec8f` 2026-12-22 | Alesha non-kernel: provenance |
| `chore/v100-pin-engine-0184` | 2 | `77d6121d5` 2026-12-22 | pin prod engine 0.1.88.1 in docs |
| `exp/v100-qsa-live-blocks` | 2 | `dbccb93de` 2026-12-22 | QSA live blocks: arm reproducibility |
| `exp/v100-qwen4-control-baseline` | 1 | `057e59562` 2026-12-22 | Qwen4 4×V100 control baseline |
| `exp/v100-kqd-gdntc-sm70-study` | 1 | `4488ad382` 2026-12-22 | KQD/GDN TC portability limits on sm_70 |
| `exp/v100-jb-arch-ideas` | 1 | `187ead321` 2026-12-22 | JetBrains architecture ideas for V100 |
| `exp/v100-hardin22-concepts` | 1 | `95c8bda5f` 2026-12-22 | Hardin22 dual-GPU concepts for V100 |

Branches may also be behind `main` (after the 0.2.38 merge they all are); ahead counts only their own
commits. Research branches are idea drafts; only verified work lands in `main`.

### 9. Other

- **PLE row-cache calculator (`d04d68520`, `b4e92e65a`, `c3b3f7a3a`, `8870b077f`, `dc4cd6ad8`, `85228ea58`)** —
  `bench/v100/ple_cache_rows.py` + tests: translates a RAM budget (64/128/256/512 MiB) into a
  `--ple-row-cache` row count; the estimate includes the cache payload, one uint32 row key per slot and
  one replacement byte per 8-way set; excludes allocator overhead. Capacities align to the complete
  8-way set size, exact integer arithmetic, rounding to complete sets. Related to
  `V100_PLE_RAM_RELIEF.md`.
- **Merge commit `9c53241c0`** (2026-12-21 10:45 +0300) — merged `upstream/main` at `69332f62e`
  (0.2.36 series; 154 files, +26599/−3200 against the first parent). Conflicts in 10 version files
  resolved cleanly (empty combined diff).
- **Merge commit `d3df0fe1a`** (2026-12-22 23:09 +0300) — merged `upstream/main` at `dcdffb052`
  (36 upstream commits, including `v0.2.38` = `91eb3c22e` + 2 post-tag). Variant C preserved (§4),
  `update_keys.json` keeps both keys, fork-only files (workflows, Workers Card, `docs/research/`, this
  document) unchanged; 15 version/spill conflict files resolved (merge commit message).
- **The merge made `dcdffb052` the base** — everything upstream had at that point is already in the
  fork; the three-dot diff (`upstream/main...origin/main`) is exactly the fork's changes (numbers in
  the header table).

### Upstream ahead of the fork (85 commits, 0.2.39 + 0.2.40 series — not merged)

`dcdffb052..v0.2.39` (`4258c7b21`) — 84 commits; `v0.2.39..715c2c3b1` (`v0.2.40` = current
`upstream/main`) — 1 commit. Full list: `git log --oneline main..upstream/main`. Fork-relevant:

| commit | subject |
|---|---|
| `0e462ef1a` | Release: Strata 0.2.39 / engine 0.1.91 |
| `715c2c3b1` | Strata 0.2.40 / Control 0.1.92 (= `upstream/main`, tag `v0.2.40`) |
| `5b8c2188c` | build: qsa_decode_attn template arg, ngram AVX2 include, **sm_61 w8a8 link** (#10693, #10712, PR #10678) — the same CUDA-guard class as the fork's patch (§7) |
| `8a7e41e47` | sycl: **slot_capacity link without Q4S** (#10770), gate Win bmg-g21 archs, Win UR DLLs — the same SYCL fix as the fork's patch (§7) |
| `b17f8530a` | nemochonk(ncx): mixed-arch peer-pool dispatch, >65535 gridDim.y, **Tesla P100 sm_60 split** |
| `d8443d695` | dsv41(cuda): drop `__grid_constant__` — **sm_61 Pascal** compatibility |
| `22564c358` | serve: preserve `--dmtp5` on **NVIDIA V100** PG500-216 |
| `4258c7b21` | dsv41(sycl): CUDA/**Pascal**/GB10 host stubs (= tag `v0.2.39`) |

Note: upstream 0.2.39 actively fixes Pascal/Volta builds — the fork's link divergence (§7) will shrink
or disappear after the merge (the upstream fixes supersede the fork's patch).

---

## Футер / Footer — как пересоздать / how to regenerate

```sh
# в каталоге клона репозитория / in the repo clone directory
git remote add upstream https://github.com/Niko1221/Strata.git   # один раз / once
git fetch upstream --prune                                   # обновить кеш апстрима / refresh upstream cache
MB=$(git merge-base origin/main upstream/main)               # общая база / merge base
git log -1 --format='%h %ad %s' --date=iso "$MB"             # база: дата + тема / base date + subject
git rev-list --count upstream/main..origin/main              # вперёд / ahead
git rev-list --count origin/main..upstream/main              # назад / behind
git log --oneline --no-merges upstream/main..origin/main    # все коммиты форка / all fork commits
git log --name-only --format='### %h %s' upstream/main..origin/main   # файлы по коммитам / files per commit
git diff --name-status upstream/main...origin/main           # итоговая разница файлов / final file delta
git diff --stat upstream/main...origin/main | tail -1        # итог / totals
git diff --stat --ignore-cr-at-eol upstream/main...origin/main | tail -1   # итог без CRLF-шума / totals without CRLF noise
git show --cc <merge-sha>                                    # проверка слияния (пусто = чистое разрешение) / merge sanity check (empty = clean resolution)
git branch -r                                                # ветки форка (v100-исследования) / fork branches (v100 research)
```

**Оговорка о свежести / freshness caveat:** `git fetch upstream --prune` в этот раз прошёл успешно
(2026-12-23, апстрим `dcdffb052` → `715c2c3b1` + теги `v0.2.39`, `v0.2.40`). Если при пересоздании
fetch не пройдёт, документ следует строить по локальному кешу `remotes/upstream/main` и явно указать
дату этого кеша (`git reflog show upstream/main`), а числа ahead/behind могли устареть.
If a future regeneration cannot fetch, build from the locally cached `remotes/upstream/main`, state the
cache date (`git reflog show upstream/main`) and treat ahead/behind counts as possibly stale.