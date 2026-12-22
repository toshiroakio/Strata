# FORK-DIFFS — отличия форка от апстрима / differences of the fork from upstream

**Что это / What this is:** консолидированный список всех изменений форка `toshiroakio/Strata` (ветка `main`)
относительно апстрима `Niko1221/Strata`. Составлен только по данным git (сообщения коммитов и диффы);
никаких замеров или утверждений, не видимых в git, нет.
A consolidated list of every change in the fork `toshiroakio/Strata` (branch `main`) relative to upstream
`Niko1221/Strata`. Built solely from git data (commit messages and diffs); no measurements or claims
that are not visible in git.

| поле / field | значение / value |
|---|---|
| Форк / Fork | `toshiroakio/Strata`, `origin/main` = `c6a0e7247` |
| Апстрим / Upstream | `Niko1221/Strata`, `upstream/main` = `7c98495a3` |
| Merge-base | `69332f62e` — 2026-12-21 00:42:32 +0100 — «README: update model names & logos (Mistral 5 NemoChonk Nano, Ling 3.2 Air), drop ISTA-DASLab intro, refresh supporters» |
| Опережаем / Ahead | **48** коммитов (47 без слияний + 1 merge-коммит `9c53241c0`) / commits (47 non-merge + 1 merge commit) |
| Отстаём / Behind | **6** коммитов (серия апстрима 0.2.37, см. ниже) / commits (upstream 0.2.37 series, see below) |
| Разница файлов / File delta | `git diff upstream/main...origin/main`: 67 файлов, +2493 / −187 / files |
| Дата создания / Generated | 2026-12-22 (MSK) |
| Актуальность / Freshness | `git fetch upstream --prune` выполнен 2026-12-22 10:16:59 +0300; апстрим обновился `69332f62e` → `7c98495a3` (+ тег `v0.2.37`). Данные свежи на момент создания. / fetch succeeded; upstream moved; data fresh as of generation |
| Способ / Method | см. футер (команды git) / see footer (git commands) |

Существующего канонического списка изменений форка в репозитории **нет** (нет `CHANGELOG*`, нет `notes/`).
Ближайшее, что есть: заметка о форке в `README.md` (коммит `92a03b2fd`) и исследовательские заметки
`docs/research/STRATA_V100_LAB.md`, `V100_PLE_RAM_RELIEF.md`, `V100_DFLASH2_RU_MATRIX.md`. Этот документ —
первый консолидированный список; по V100/spill-исследованиям он отсылает к `STRATA_V100_LAB.md`.
No canonical fork-changes doc exists in the repo (no `CHANGELOG*`, no `notes/`). Closest existing items:
the README fork notice (`92a03b2fd`) and the `docs/research/` V100 notes. This document is the first
consolidated list; for V100/spill research it points at `STRATA_V100_LAB.md`.

---

## Отличия от апстрима

### 1. Движок: SSD spill для layer-split (C++, бэкпорт lwYeo/Strata b763bb3)

**Что:** разговоры при layer-split (модель разрезана по слоям между GPU) теперь сохраняются на SSD-тер
кеша разговоров: один session-файл на каждую stage (`conv-N.session`, `conv-N.sK.session`), формат
индекса SPM3 (счётчик файлов после магического числа; SPM2 — loop_key-индекс, SPM1 — простой),
счёт частей и байтов, валидация всех stage-файлов при adoption, очистка частично записанных записей.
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
- `82fb6ff0b` Bound SSD spill stage count to index format limit — не более 64 stage (лимит формата индекса)
- Тесты: `10d5435a4` (лимит числа stage), `f2db5cec7` (инъекция ошибок записи сессии), `478b741b2` (откат split spill и легаси-индексы SPM), `a29cbf2ed` (дренаж writer'а и рестарт при QUIT)

**Ключевые файлы:** `engine/include/strata/core/conversation_spill.hpp`, `engine/src/program/generate.cpp`,
`engine/src/core/conversation_spill_test.cpp`, `patches/lwyeo-layer-split-spill-b763bb3.patch`.

### 2. Терминал: serve / control / web

- **Метрики q4_lite на SSD-тер (`49614a041`)** — `ConvCacheLog` в `terminal/serve/server.py` разбирает
  строки SSD-тера движка q4_lite («SSD tier in …», «spilled N tokens …», «read N tokens back …»,
  «kept across restarts …», «no SSD tier», «saved for the next start …») в те же поля `disk_*`, что и
  дисковый слой Inkling. Тест: `terminal/serve/test_conv_cache_q4_log.py` (новый).
  *Зачем:* раньше состояние SSD-тера q4_lite не попадало в метрики кеша разговоров.
- **Бюджет RAM кеша разговоров, split-GGUF (`d9e9af009`)** — `model_mib()` в
  `terminal/strata_control/conversation_cache_size.py` теперь суммирует **все** части split GGUF
  (`…-00001-of-00006.gguf`), а не только первый файл. *Зачем:* бюджет вычитал размер модели до загрузки;
  первый_part'а (несколько МБ метаданных) мало — движок читает все части, бюджет был завышен.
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
  подключены из `index.html`. По одной строке на каждый batch-слот движка (`live.slots` из `/metrics`),
  только когда в конфиге задан `parallel: N`; tok/s на слот — оконная скорость (окно 10 c), а не
  затухающее среднее. *Зачем:* локальный UI-патч для issue #2857 — апстримский PR #2858 закрыт как
  «not planned» (см. заголовок файла). Сервер читает `serve/web/*` с диска на каждый запрос, поэтому
  нужен только refresh браузера, без перезапуска службы.

### 3. CI / релизы / упаковка

- **Рабочий процесс сборки форк-движка (`6fb5add57`, `e95a40dd6`, `987bb9386`, `9c2835a17`)** —
  новый `.github/workflows/fork-engine-build.yml`: пуш в `main` + ручной запуск; контейнер
  `nvidia/cuda:12.9.1-devel-ubuntu22.04`, форма `q4_lite`, архитектуры `60;61;70`, ccache, сборка в
  venv. Позже: cmake из venv в PATH и дефолты q4_lite при пуше (`e95a40dd6`), `$PWD` вместо
  `github.workspace` для venv в контейнерных джобах (`987bb9386`).
- **Подписанный feed-релиз с каждого пуша (`9c2835a17`)** — в том же workflow добавлен job `release`
  (+245/−12): скачивает артефакты engine+terminal, пишет ключ подписи из секрета `STRATA_FEED_KEY`,
  пересобирает публичную половину, считает монотонный номер feed (последний опубликованный + 1, пол
  100001), выполняет `feed_tool sign-package / pack-engine / pack-control / build-feed`, проверяет feed
  офлайн, создаёт ОДИН draft-релиз, загружает архивы + `install-manifest.txt` + `.sig` +
  `strata-feed.json` (feed последним) и публикует. Каждый релиз заново несёт все архивы, названные feed.
- **Ключ форк-feed (`7f2805e28`)** — в `terminal/strata_control/update_keys.json` добавлен второй
  доверенный Ed25519-ключ форка (`key_id 69cfdb5e5a783733`) рядом с апстримским
  (`5d1bc23abbeffd0d` остаётся первым, чтобы существующие подписанные апстримом движки продолжали
  проверяться); `app_minisign_public` не тронут. `terminal/tests/terminal/test_release_keys.py`
  ожидает набор из двух ключей и проверяет каждый `key_id`.
- **Host-проверки V100 (`ce8dafc44`, `e06977250`, `7b857ad68`, `96c62cba6`, `0040b3c48`, `5ccb8f2f8`)** —
  новый `.github/workflows/strata-v100-host.yml`: host-only тесты spill/shutdown/PLE-хелпера;
  компиляция spill-тестов как C++20; параллельные джобы; проверка spill-теста через CMake-таргет
  движка; пути триггера покрывают spill-интеграционные файлы. ВНИМАНИЕ: триггер — пуш в ветку
  `strata-v100-lab` (не в `main`), с фильтром по путям.

### 4. Версии / пины версий

Три коммита-пина, затрагивающие `engine/CMakeLists.txt`, `engine/metal/CMakeLists.txt`,
`engine/src/nemochonk/sycl/ncsy/`, `tools/packaging/build_hip_linux.sh`, `docs/data/release.json`,
`terminal/tests/terminal/test_tui2_023_versions.py` и сгенерированные страницы (`AGENTS.md`,
`AI_REFERENCE.md`, `CAPABILITIES.md`, packaging-доки):

- `5326cc118` — версия 0.1.86 для первого релиза форка.
- `88a761a24` — после слияния с апстримом v0.2.36 единое число 0.1.89: у апстрима CMake после v0.2.36
  стоял на 0.1.87 (релиз), затем хотфиксом 0.1.88 (без релиза) — дерево было несогласованным;
  суффиксы невозможны (парсер feed требует число-only, регэкспы упаковки тоже).
- `e911cbb40` — текущий пин **0.1.88.1** («база Niko 0.1.88 + наша подверсия»): парсер feed дополняет
  версии до четырёх компонент, поэтому 0.1.88.1 = (0,1,88,1) строго больше 0.1.88 = (0,1,88,0), а
  0.1.88.0 сравнялся бы с числом Niko.(Product-версия 0.2.36 не менялась; `MIN_RUNTIME` 0.1.81 — порог
  рантайма, не номер релиза.)

**Наблюдение:** апстрим в серии 0.2.37 (ещё не слит в форк) поднял движок до 0.1.89
(`eeafb7efe`), что числом **выше** текущего пина форка 0.1.88.1. При следующем слиянии/upstream-релизе
пины придётся снова согласовывать.

### 5. Документация

- **Заметка о форке (`92a03b2fd`)** — в начало `README.md` добавлен блок «This is a fork» со ссылкой на
  `Niko1221/Strata` и упоминанием, что оригинал и MIT-лицензия принадлежат Niko1221.
- **Замена путей Niko1221/Strata → toshiroakio/Strata (`4cd15a33a`)** — 32 файла: clone-URL, установочные
  однострочники (install.sh/install.ps1 из releases/latest), ссылки на релизы и загрузки, ссылки на
  issues/advisories, бейдж загрузки; `README.md`, `AGENTS.md`, актуальные `docs/*.md`, семь
  `docs/lang/README.*.md`, `.github/CONTRIBUTING.md`, `SECURITY.md`, шаблоны issue-форм; пины
  `terminal/tests/terminal/test_net_install_sh.py` следуют за доками. **Сохранено как атрибуция, не как
  пути:** заметка о форке в README, MIT-копирайт (LICENSE не тронут), `github.com/sponsors/Niko1221` и
  бейдж лицензии, нумерованные ссылки на апстрим (pull/NNN, issues/NNN, SHA) в DETAILS/AMD_HIP/MULTI_GPU/
  архивных страницах, адрес подписанного feed в UPDATES.md/SAFETY.md (в коде `DEFAULT_FEED` по-прежнему
  указывает на Niko1221 — код намеренно не менялся, форк доставляет «копией+пином»). nota bene: у форка
  `has_issues=false`, поэтому заменённые ссылки на issues ведут на отключённую страницу до включения issues.
- **Русский README (`c6a0e7247`)** — новый `docs/lang/README.ru.md` и ссылка «Русский» в языковой панели
  `README.md` и всех остальных `docs/lang/README.*.md`.
- **Исследования V100 (заметки, часть на русском):**
  - `e7234cefd` + `737eb323b` + `c2ddb0ff1` + `ade2143fc` — `docs/research/STRATA_V100_LAB.md` (новый):
    разведка и план бэкпорта для стенда 4× Tesla V100-SXM2-32GB (sm_70, CUDA 12); кандидат b763bb3;
    описание реализации spill-лаборатории; результаты host-валидации и параллельной CI-валидации.
  - `69179ebab` — `docs/research/V100_DFLASH2_RU_MATRIX.md` (новый): матрица приёмки русскоязычных
    возможностей DFlash2 на V100 — латентность и качество (сам документ написан по-английски);
    статус: методика восстановлена по комьюнити-источникам, инференс на V100 не запускался.
  - `b990ed859` + `b6f1fd80c` + `7f9485dc8` — `docs/research/V100_PLE_RAM_RELIEF.md` (новый):
    эксперимент «ограниченный RAM / direct-I/O» для PLE; хост-хелпер ёмкости закоммичен,
    GPU/SSD-замеры не выполнялись; примеры бюджетов приведены к целочисленной арифметике полных
    8-way-наборов кеша.

### 6. Прочее

- **Калькулятор PLE row-cache (`d04d68520`, `b4e92e65a`, `c3b3f7a3a`, `8870b077f`, `dc4cd6ad8`, `85228ea58`)** —
  новый `bench/v100/ple_cache_rows.py` + тесты: перевод бюджета RAM (64/128/256/512 МиБ) в число
  `--ple-row-cache` строк; оценка включает payload кеша, uint32-ключ строки на слот и один байт
  замещения на 8-way-набор; исключает накладные расходы аллокатора. Доработки: ёмкость выравнивается по
  размеру полного 8-way-набора, точная целочисленная арифметика, округление до полного набора,
  тесты на эти свойства. Связан с `V100_PLE_RAM_RELIEF.md` (см. выше).
- **Merge-коммит `9c53241c0`** (2026-12-21 10:45 +0300) — влил `upstream/main` на `69332f62e`
  (76 коммитов апстрима, включая v0.2.36; 154 файла, +26599/−3200 относительно первой родительской
  ветки). Конфликты в 10 файлах версий (`AGENTS.md`, `docs/AI_REFERENCE.md`, `docs/CAPABILITIES.md`,
  `docs/data/release.json`, `engine/CMakeLists.txt`, `test_tui2_023_versions.py`, packaging-доки);
  разрешение чистое (combined-diff пуст): сохранена заметка о форке в README, изменения spill в
  `server.py` совмещены с апстримскими.
- **Слияние сделало базой `69332f62e`** — всё, что апстрим имел на этот момент, уже в форке;
  трёхточечная диффа (`upstream/main...origin/main`) = ровно изменения форка: 67 файлов, +2493/−187.

### Апстрим впереди форка (6 коммитов, серия 0.2.37 — не слито)

| коммит | тема |
|---|---|
| `642d27b6a` | Strata 0.2.37: мажорное обновление движка Qwen4-35B-A3B (мультиарх CUDA/HIP/SYCL/Metal, universal spill) |
| `eeafb7efe` | Release: версия Strata 0.2.37 / движок 0.1.89 |
| `454723e3e` | fix(cuda12): защита `__dp4a` в dense_dp4a.cuh для сборок sm_60 |
| `c7e819cf8` | fix(0.2.37): кросс-OS сборки, порядок dual-AMD HIP, автообновление устаревшего конфига, BF16 blk.40 MTP |
| `841d72929` | hip: исправление LDS-переполнения QSA H16 на R9700 и стабильности WDDM prefill |
| `7c98495a3` | control/qwen4: Vision по умолчанию на CPU для дискретных NVIDIA-карт <23 ГБ |

---

## Differences from upstream

### 1. Engine: SSD spill for layer-split (C++, backport of lwYeo/Strata b763bb3)

**What:** conversations under layer-split (model split by layers across GPUs) are now persisted to the
conversation cache's SSD tier: one session file per stage (`conv-N.session`, `conv-N.sK.session`),
SPM3 index format (file count after the magic; SPM2 keeps the loop_key index, SPM1 the plain one),
part and byte counting, validation of all stage files at adoption, cleanup of partially written
entries. With `--conversation-spill-persist`, QUIT first writes the current and every RAM-parked
conversation to disk.

**Why:** open upstream issue #6355 — spill/session files cannot serialize `stage_images`, so at RAM
eviction long layer-split conversations are lost and re-prefill costs tens of seconds. The candidate
was found in the V100 research (`docs/research/STRATA_V100_LAB.md`):
[lwYeo/Strata b763bb3](https://github.com/lwYeo/Strata/commit/b763bb380e78e4f1fdbe283b45142ac66a826479)
(claims base 0.1.84). The fork attached the patch file and ported the logic into its own tree.

**Key commits:**
- `b8945f716` patch: preserve layer-split conversations in SSD spill — patch file `patches/lwyeo-layer-split-spill-b763bb3.patch`
- `ced24a1a1` Implement layer-split SSD conversation spill — `engine/src/program/generate.cpp` (removed `stages.empty()` gates, QUIT flush)
- `9aed74dc6` Implement layer-split SSD conversation spill — `engine/include/strata/core/conversation_spill.hpp` (+76/−40: stage files, SPM3)
- `76b9ae2ee` Implement layer-split SSD conversation spill — `engine/src/core/conversation_spill_test.cpp`
- `7230e35b3` Implement layer-split SSD conversation spill — `terminal/serve/server.py` (300 s QUIT wait with `--conversation-spill-persist`)
- `82fb6ff0b` Bound SSD spill stage count to index format limit — at most 64 stages (index format limit)
- Tests: `10d5435a4` (stage-count limit), `f2db5cec7` (session write failure injection), `478b741b2` (split spill rollback and legacy SPM indexes), `a29cbf2ed` (QUIT writer drain and restart)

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
  `terminal/serve/test_shutdown_policy.py` (new). *Why:* the logic was inline in `server.py` and
  unreachable from tests. *Note:* `62ded511f` wires the `shutdown_policy` import into `server.py`
  before the file itself is created in `d0fb26d4d` — the tree at `62ded511f` does not import; the
  net effect of the three commits together is what is described.
- **Workers card in the Monitor view (`f358b1c2c`)** — `terminal/serve/web/workers-card.js` + `.css`
  (new), wired in from `index.html`. One row per engine batch slot (`live.slots` from `/metrics`), only
  when the run config sets `parallel: N`; per-slot tok/s is a window rate (10 s window), not the
  decaying mean. *Why:* local UI patch for issue #2857 — the upstream PR #2858 was closed as "not
  planned" (see the file header). The server reads `serve/web/*` from disk on every request, so a
  browser refresh suffices; no service restart.

### 3. CI / releases / packaging

- **Fork engine build workflow (`6fb5add57`, `e95a40dd6`, `987bb9386`, `9c2835a17`)** — new
  `.github/workflows/fork-engine-build.yml`: push to `main` + manual dispatch; container
  `nvidia/cuda:12.9.1-devel-ubuntu22.04`, shape `q4_lite`, archs `60;61;70`, ccache, venv build.
  Later fixes: venv cmake on PATH and q4_lite defaults on push (`e95a40dd6`), `$PWD` instead of
  `github.workspace` for the venv in container jobs (`987bb9386`).
- **Signed feed release from every push (`9c2835a17`)** — same workflow gained a `release` job
  (+245/−12): downloads engine+terminal artifacts, writes the signing key from the `STRATA_FEED_KEY`
  secret, rebuilds the public half, computes a monotonic feed sequence (latest published feed + 1,
  floor 100001), runs `feed_tool sign-package / pack-engine / pack-control / build-feed`, verifies the
  feed offline, creates ONE draft release, uploads archives + `install-manifest.txt` + `.sig` +
  `strata-feed.json` (feed last) and publishes it. Every release re-carries all archives the feed names.
- **Fork feed key (`7f2805e28`)** — `terminal/strata_control/update_keys.json` gained a second trusted
  Ed25519 key, the fork's own (`key_id 69cfdb5e5a783733`), beside the upstream one
  (`5d1bc23abbeffd0d` stays first so existing upstream-signed engines keep verifying at start);
  `app_minisign_public` untouched. `terminal/tests/terminal/test_release_keys.py` expects the two-key
  set and validates each `key_id`.
- **V100 host checks (`ce8dafc44`, `e06977250`, `7b857ad68`, `96c62cba6`, `0040b3c48`, `5ccb8f2f8`)** —
  new `.github/workflows/strata-v100-host.yml`: host-only spill/shutdown/PLE-helper tests; spill tests
  compiled as C++20; parallel jobs; spill test verified through the engine CMake target; trigger paths
  cover the spill integration files. NOTE: triggers on push to branch `strata-v100-lab` (not `main`),
  path-filtered.

### 4. Versions / pins

Three pin commits touching `engine/CMakeLists.txt`, `engine/metal/CMakeLists.txt`,
`engine/src/nemochonk/sycl/ncsy/`, `tools/packaging/build_hip_linux.sh`, `docs/data/release.json`,
`terminal/tests/terminal/test_tui2_023_versions.py` and regenerated pages (`AGENTS.md`,
`AI_REFERENCE.md`, `CAPABILITIES.md`, packaging docs):

- `5326cc118` — version 0.1.86 for the first fork release.
- `88a761a24` — single clean number 0.1.89 after merging upstream v0.2.36: upstream's CMake stood at
  0.1.87 (released) then 0.1.88 (hotfix, never released) — the merged tree was version-inconsistent;
  suffix schemes impossible (the feed parser fullmatches numeric-only versions, packaging regexes too).
- `e911cbb40` — current pin **0.1.88.1** ("Niko base 0.1.88 + our sub-version"): the feed parser pads
  versions to four components, so 0.1.88.1 = (0,1,88,1) sorts strictly above 0.1.88 = (0,1,88,0), while
  0.1.88.0 would compare equal to Niko's number. (Product version 0.2.36 unchanged; `MIN_RUNTIME` 0.1.81
  is a runtime floor, not a release number.)

**Observation:** upstream's not-yet-merged 0.2.37 series bumped the engine to 0.1.89 (`eeafb7efe`),
numerically **above** the fork's current pin 0.1.88.1. The next merge/upstream release will require
re-aligning the pins.

### 5. Documentation

- **Fork notice (`92a03b2fd`)** — "This is a fork" block at the top of `README.md`, linking
  `Niko1221/Strata` and stating the original project and its MIT license belong to Niko1221.
- **Path replacements Niko1221/Strata → toshiroakio/Strata (`4cd15a33a`)** — 32 files: clone URLs,
  install one-liners (install.sh/install.ps1 from releases/latest), release and download links, issue
  and advisory links, download badge; `README.md`, `AGENTS.md`, current `docs/*.md`, seven
  `docs/lang/README.*.md`, `.github/CONTRIBUTING.md`, `SECURITY.md`, issue-template forms;
  `terminal/tests/terminal/test_net_install_sh.py` pins follow the docs. **Kept as attribution, not
  paths:** the README fork notice, MIT copyright (LICENSE untouched), `github.com/sponsors/Niko1221`
  and the license badge, numbered upstream citations (pull/NNN, issues/NNN, SHAs) in DETAILS/AMD_HIP/
  MULTI_GPU/archived pages, the signed-feed address in UPDATES.md/SAFETY.md (the code's `DEFAULT_FEED`
  still points at Niko1221 — code deliberately unchanged; the fork delivers by copy+pin). Note: the
  fork has `has_issues=false`, so replaced issue links lead to a disabled-issues page until issues
  are enabled.
- **Russian README (`c6a0e7247`)** — new `docs/lang/README.ru.md` and a "Русский" link in the language
  bar of `README.md` and all other `docs/lang/README.*.md`.
- **V100 research (notes, partly in Russian):**
  - `e7234cefd` + `737eb323b` + `c2ddb0ff1` + `ade2143fc` — `docs/research/STRATA_V100_LAB.md` (new):
    research and backport plan for the 4× Tesla V100-SXM2-32GB stand (sm_70, CUDA 12); candidate
    b763bb3; spill-lab implementation write-up; host validation and parallel CI validation results.
  - `69179ebab` — `docs/research/V100_DFLASH2_RU_MATRIX.md` (new): Russian acceptance, latency and
    quality matrix for DFlash2 on V100; status: methodology reconstructed from community sources, no
    V100 inference run.
  - `b990ed859` + `b6f1fd80c` + `7f9485dc8` — `docs/research/V100_PLE_RAM_RELIEF.md` (new): bounded
    RAM / direct-I/O experiment for PLE; host-side capacity helper committed, GPU/SSD measurements not
    run; budget examples aligned to exact integer set arithmetic of complete 8-way cache sets.

### 6. Other

- **PLE row-cache calculator (`d04d68520`, `b4e92e65a`, `c3b3f7a3a`, `8870b077f`, `dc4cd6ad8`, `85228ea58`)** —
  new `bench/v100/ple_cache_rows.py` + tests: translates a RAM budget (64/128/256/512 MiB) into a
  `--ple-row-cache` row count; the estimate includes the cache payload, one uint32 row key per slot and
  one replacement byte per 8-way set; excludes vector allocator/capacity overhead. Refinements:
  capacities align to the complete 8-way set size, exact integer arithmetic, rounding to complete sets,
  tests for these properties. Related to `V100_PLE_RAM_RELIEF.md` (above).
- **Merge commit `9c53241c0`** (2026-12-21 10:45 +0300) — merged `upstream/main` at `69332f62e`
  (76 upstream commits including v0.2.36; 154 files, +26599/−3200 against the first parent). Conflicts
  in 10 version files (`AGENTS.md`, `docs/AI_REFERENCE.md`, `docs/CAPABILITIES.md`,
  `docs/data/release.json`, `engine/CMakeLists.txt`, `test_tui2_023_versions.py`, packaging docs);
  resolution clean (combined diff empty): the README fork notice kept, spill changes in `server.py`
  combined with upstream's.
- **The merge made `69332f62e` the base** — everything upstream had at that point is already in the
  fork; the three-dot diff (`upstream/main...origin/main`) is exactly the fork's changes: 67 files,
  +2493/−187.

### Upstream ahead of the fork (6 commits, 0.2.37 series — not merged)

| commit | subject |
|---|---|
| `642d27b6a` | Strata 0.2.37: Qwen4-35B-A3B engine overhaul (multi-arch CUDA/HIP/SYCL/Metal, universal spill) |
| `eeafb7efe` | Release: bump Strata version to 0.2.37 / engine 0.1.89 |
| `454723e3e` | fix(cuda12): guard `__dp4a` in dense_dp4a.cuh for sm_60 builds |
| `c7e819cf8` | fix(0.2.37): cross-OS build fixes, dual-AMD HIP ordering, stale config auto-refresh, BF16 blk.40 MTP |
| `841d72929` | hip: fix R9700 QSA H16 LDS overflow and WDDM prefill stability |
| `7c98495a3` | control/qwen4: default Vision to CPU on <23 GB discrete NVIDIA cards |

---

## Футер / Footer — как пересоздать / how to regenerate

```sh
# в каталоге клона репозитория / in the repo clone directory
git fetch upstream --prune                                   # обновить кеш апстрима / refresh upstream cache
MB=$(git merge-base origin/main upstream/main)               # общая база / merge base
git log -1 --format='%h %ad %s' --date=iso "$MB"             # база: дата + тема / base date + subject
git rev-list --count upstream/main..origin/main              # вперёд / ahead
git rev-list --count origin/main..upstream/main              # назад / behind
git log --oneline --no-merges upstream/main..origin/main    # все коммиты форка / all fork commits
git log --name-only --format='### %h %s' upstream/main..origin/main   # файлы по коммитам / files per commit
git diff --name-status upstream/main...origin/main           # итоговая разница файлов / final file delta
git diff --stat upstream/main...origin/main | tail -1        # итог / totals
git show --cc <merge-sha>                                    # проверка слияния (пусто = чистое разрешение) / merge sanity check (empty = clean resolution)
```

**Оговорка о свежести / freshness caveat:** `git fetch upstream --prune` в этот раз выполнился успешно
(2026-12-22 10:16:59 +0300, апстрим `69332f62e` → `7c98495a3` + тег `v0.2.37`). Если при пересоздании
fetch не пройдёт, документ следует строить по локальному кешу `remotes/upstream/main` и явно указать
дату этого кеша (`git reflog show upstream/main`), а числа ahead/behind — мог устареть.
If a future regeneration cannot fetch, build from the locally cached `remotes/upstream/main`, state the
cache date (`git reflog show upstream/main`) and treat ahead/behind counts as possibly stale.
