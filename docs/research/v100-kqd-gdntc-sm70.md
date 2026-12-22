# V100 (sm_70): применимость fused KQD prefill и GDN Tensor Core

Дата проверки: 2026-12-22. База: main@154b2ae6a8c2068a7f065db812c28e92bc335257. Область: Q4 Lite / Qwen4-35B-A3B. Это source-level исследование, не аппаратный benchmark.

## Вывод

Прямой перенос текущих KQD и GDN TC-планов на sm_70 не подтверждён; в текущей main эти пути на V100 не включаются. Отрицательный результат принят как результат исследования. Новые sm_70-инстансы не добавлены.

- KQD: shape Q4 Lite подходит по compile-time условию, но host dispatch отсекает CC 7.0 до occupancy/setup. Turing-инстансы KQD доступны только для 7.5 при STRATA_PF_FUSED_SM75=1; device-код int8 MMA начинается с __CUDA_ARCH__ >= 750.
- GDN TC: Q4 Lite реализация compile-time и runtime ограничена sm_80+. Её ldmatrix / mma.sync.m16n8k16 wrappers trap на более старой архитектуре; runtime dispatcher возвращает false для major < 8. Сам факт наличия FP16 Tensor Cores в V100 не позволяет запускать этот план: для Volta нужна отдельная device implementation и геометрия.
- PR #9937 закрыт без merge. При этом текущая main уже содержит отдельную Turing KQD ветку; она не распространяет её на sm_70 и не добавляет sm_75 GDN TC в Q4 Lite copy.

## Проверка покрытия на новой main

### 1. Fused KQD prefill

В engine/src/prefill/moe_fused_iq.cu:

- Строки 135–145 задают shape-gate: down-K должен быть кратен 256, поскольку K-quant down обрабатывается 256-value superblocks. Для Q4 Lite Qwen4 это n_ff=512, поэтому kKqDownGeo=true. По умолчанию STRATA_PF_FUSED_KQD выключен, кроме явно перечисленных измеренных sm_86 / sm_89 / sm_120 классов.
- Строка 3250 — решающий host gate: major < 8 допускается только при major==7 && minor==5 && STRATA_PF_FUSED_SM75=1. Для V100 (7.0) dev_info возвращает пустой DevInfo до настройки инстансов; для Turing (7.5) пройти можно только с этим opt-in.
- Строки 3262–3280 показывают Turing KQD setup: K-quant gate/up должны пройти setup_ww; down Q5_K и Q6_K отдельно настраиваются как WW=2, после чего сохраняются occ_kqd5 / occ_kqd6.
- Строки 3049–3066 показывают setup_ww: проверка PTX version, shared memory против opt-in лимита, установка dynamic shared memory и вызов cudaOccupancyMaxActiveBlocksPerMultiprocessor. Для sm_70 ни одна такая проверка не выполняется из-за раннего возврата.
- Строки 3333–3356 содержат отдельный setup для sm_80+; это также не sm_70 путь.

Геометрия fused expert kernel в начале файла: 16 warps / 512 threads; работа размечается как WR=64*WW весовых строк на TR=256/WW routed rows. Для Turing комментарий и setup в строках 3262–3266 оставляют только WW=2 (128 weight rows / 128 routed rows), потому что это ограничение shared memory конкретного Turing-плана. Для V100 occupancy не рассчитана: setup не достигается, поэтому значений occ_kqd5/6 для sm_70 нет; их нельзя интерпретировать как измеренный ноль.

Device-код разделён по ISA: sm_80+ использует mma.sync.m16n8k32 / m16n8k16 (строки 384–429), Turing использует разложенный mma.sync.m8n8k16 (строки 431–468). Sm_70-ветки для этих MMA нет; load stage также заключён под __CUDA_ARCH__ >= 750. Следовательно, одной регистрации d.kqd для sm_70 недостаточно: понадобилась бы новая device implementation и отдельный dispatch.

### 2. GDN Tensor Core

Q4 Lite файл engine/src/q4lite/q4_gdn_tc.cuh прямо называет себя копией prefill scan с изменённой Qwen4 key-head pairing. Его compile guard (строки 32–37) выставляет STRATA_GDN_TC_SM80 только при __CUDA_ARCH__ >= 800; иначе wrappers для старой архитектуры trap. gtc_ldsm_x4 / gtc_ldsm_x4_trans используют ldmatrix.sync.aligned.m8n8.x4, а gtc_mma_f16 использует mma.sync.aligned.m16n8k16.f32.f16.f16.f32 (около строк 140–180), только в SM80 ветке.

Runtime в engine/src/q4lite/q4_gdn_tc.cu (строки 90–100) также требует major >= 8 и достаточный dynamic shared-memory limit. На V100 функция отказывается от TC-плана; caller в engine/src/q4lite/q4_gdn.cu (строки 720–724) выполняет FP32 chunk recurrence. Переключатель STRATA_Q4_PF_GDN_TC сам по себе не снимает архитектурный gate.

Геометрия Qwen4 GDN TC из q4_gdn_tc.cuh (S=128, GCH=32):

| Параметр | Формула / значение |
|---|---:|
| GTC_KP | S+8 = 136 half elements (272 B row stride) |
| GTC_VP | S+4 = 132 float elements |
| GTC_PP | GCH+8 = 40 half elements (80 B row stride) |
| GTC_CW | S/16 = 8 consumer warps |
| Full double buffer, no fused norm | 124,944 B / CTA |
| Full double buffer + fused norm | 160,784 B / CTA |
| Split buffer, no fused norm | 97,808 B / CTA |
| Split buffer + fused norm | 98,832 B / CTA |

Значения зафиксированы static_assert в строках 39–55. Текущий launch path использует split plan и раздаёт HV*NTL CTA по value heads / tiles; это не occupancy-измерение V100. Для sm_70 occupancy не вычисляется, потому что runtime gate возвращает false раньше запуска.

### 3. PR #9937 и контроль TuringStrata

Upstream PR [#9937](https://github.com/Niko1221/Strata/pull/9937) “Turing (sm_75) support: kqd fused prefill + GDN tensor-core path” на момент проверки имеет состояние closed, merged=false. Поэтому нельзя утверждать, что сам PR влился в upstream 0.2.38.

При этом новая main этого форка уже содержит Turing KQD setup в moe_fused_iq.cu (строки 3248–3280), включая d.kqd и occ_kqd5/6. Это наблюдаемое содержимое текущего дерева независимо от статуса PR. Оно доступно только ветке sm_75 и не покрывает sm_70. В Q4 Lite GDN TC copy sm_75-расширение отсутствует.

Контрольный diff [gzsiang/TuringStrata commit 08a7ec0](https://github.com/gzsiang/TuringStrata/commit/08a7ec07a5f9cd0744875d0d434009a5c8f5b55e) показывает, почему Turing-порт — отдельная реализация, а не безопасный бэкпорт:

- KQD добавляет только WW=2 Turing instances и проверки их occupancy.
- GDN добавляет отдельный sm_75 scan kernel, оставленный opt-in через STRATA_GDN_TC75=1.
- Для GDN Turing реализует каждый логический FP16 m16n8k16 product двумя m16n8k8 MMA и использует single-buffered shared-memory план 50,240 B. Контрольный diff добавляет отдельный synthetic parity test против serial recurrence.
- Эти изменения адресуют sm_75, используют sm_75 device code и Turing resource envelope. Ни commit, ни тест не заявляют применимость к Volta.

Это контрольная архитектурная разница и методология; код из TuringStrata не переносился.

## Решение по переносимости

**KQD: NO-GO для прямого включения на sm_70.** Текущая Q4 Lite ветка не выполняет setup на CC 7.0; device kernel путь KQD написан для sm_75+ / sm_80+. Новый sm_70 путь потребовал бы отдельной реализации на доступном для Volta механизме, нового compile gate и occupancy setup на самом V100.

**GDN TC: NO-GO для прямого переноса текущего плана.** Текущая реализация содержит sm_80-specific instructions и shared-memory план. TuringStrata показывает, что даже для sm_75 понадобился отдельный kernel, другой разбор MMA и single-buffered план. Для Volta понадобился бы новый WMMA FP16 kernel, свой shared-memory layout и новый parity harness; это отдельный эксперимент, а не backport #9937.

Не менялись defaults, dispatch, архитектурные gates и исходные kernels. Не добавлялись sm_70 инстансы.

## Методика следующего аппаратного исследования (не запускалась)

Это воспроизводимый план на случай отдельной реализации, а не критерий приёмки текущего отрицательного результата.

1. Зафиксировать baseline на V100: тот же бинарник и Qwen4-35B-A3B UD-Q4_K_XL, те же prompt lengths, top-k, batch, context, KV policy и server load; записать model/tokenizer hashes, CUDA/driver, GPU clocks/power/temperature и free VRAM.
2. KQD: сравнить baseline MMQ/dp4a с отдельной будущей STRATA_PF_FUSED_KQD_SM70=1 веткой. Прогнать WW=2 и WW=4 только после успешных runtime shared-memory и occupancy queries; логировать requested/accepted shared memory, blocks/SM, registers, spills, grid и kernel name. Не выводить occupancy из Turing значений.
3. GDN: сравнить FP32 recurrence с отдельным будущим Volta WMMA FP16 вариантом. На случай реализации сравнивать каждый chunk output и финальное state с serial FP32 reference на тех же входах; synthetic test отдельно, затем реальный модельный слой.
4. Для обоих путей обязательны host/device coverage checks, отсутствие launch на неподдерживаемом CC, тесты граничных chunk lengths и tail. Снять повторяемые A/B/B/A в отдельных процессах, менять только один env switch.
5. Model-level gate: lossless-greedy parity сначала на фиксированных prompts; затем KLD и top-1 agreement на одинаковом наборе logits/tokens, длинах и нагрузке. Указывать sample count, max/mean KLD, top-1 agreement и greedy token mismatch rate. Без этого не объявлять путь quality-equivalent. Hardware runs и качество модели остаются за владельцем стенда.

## Что не проверено

- Не выполнялись CUDA-сборки sm_70 / sm_75, ptxas resource reports и device occupancy queries.
- Не выполнялись прогоны на V100 или Turing, включая GDN synthetic test, A/B/B/A, KLD, top-1 и production-load измерения.
- Не подтверждена производительность гипотетического нового WMMA FP16 пути; никаких оценок ускорения нет.
- Не менялись принятые ветки io_uring и старые базы; rebase не выполнялся.

## Решения

1. Сохранить результат как docs-only отрицательное исследование; sm_70 KQD/GDN kernels не писать без отдельного kernel design.
2. Не включать TuringStrata patch и не считать #9937 доказательством sm_70.
3. Оставить все production defaults и архитектурные gates без изменений.
4. Аппаратные тесты и model-quality gates запускать только владельцем V100 стенда.