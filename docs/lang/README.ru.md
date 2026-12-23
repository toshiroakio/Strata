<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Мощный ИИ на вашем собственном компьютере.</h3>
<p align="center">Общайтесь, пишите код и работайте с изображениями — локально.</p>

<p align="center">
  <a href="#модели">Модели</a> · <a href="#установка"><b>Установка</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#помощь">Помощь</a> · <a href="#поддержите-strata">Поддержать</a>
</p>

<p align="center">
  <a href="https://github.com/toshiroakio/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/toshiroakio/Strata?label=download&color=0ab887" alt="Скачать Strata"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="Лицензия MIT"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Поддержать Strata на GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Поддержать Strata на Buy Me a Coffee"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a> · <b>Русский</b></sub></p>

**Бесплатно, с открытым исходным кодом и полностью в ваших руках.** Используйте Strata на десктопе или с любимыми инструментами для кода. Аккаунт не нужен.

## Модели

<details>
<summary><img src="../media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Пак | Размер | Рассчитан на |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Полное качество (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Небольшие системы (40 GiB VRAM + RAM) |

Дополнительные файлы (опционально): **DMTP-5-Drafter** (1.00 GiB) и **Vision** (1.62 GiB).

Запускается на видеокарте от 8 GiB с выгрузкой в RAM или на SSD и работает быстрее при большем объёме памяти.

[Пакеты Strata на Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Руководство по движку](../NEMOCHONK.md)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Пак | Размер | Рассчитан на |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | Видеокарта 12 GiB |
| **Strata Balanced** | 22.64 GB | Видеокарта 24 GiB |
| **Strata Ultra** | 28.08 GB | Видеокарта 32 GiB |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Каждый пакет запускается на видеокарте с 6 GiB или Mac с 16 GiB и работает быстрее при большем объёме памяти.

[Пакеты Strata на Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Поставщик | Варианты |
| --- | --- |
| **ISTA-DASLab · рекомендуется** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](../MODELS.md#coder) для программирования. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Меньше расход памяти, но медленнее. |
| **Другие варианты** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[Сравнить размеры, требования к памяти и совместимость](../MODELS.md).

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Пак | Ваш RAM | Видеокарта |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 или 16 GiB |
| **SQ-96** | 96 GiB | 8 или 12 GiB |
| **SQ-128** | 128 GiB | 8 или 12 GiB |

Число в названии — это объём RAM, под который рассчитан пакет.

[Пакеты Hy4-Flash на Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="../media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Пак | Размер | Рассчитан на |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM или 128 GiB объединённой памяти |

Дополнительные файлы (опционально): **MTP-Drafter** (0.92 GiB) и **Vision** (0.81 GiB).

Один пакет работает на любом поддерживаемом компьютере, размещая экспертов на видеокарте, в RAM или на SSD по мере необходимости.

[Пакеты Ling-3.2-Air на Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. Это задокументированные на данный момент пакеты для этой модели.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. Та же архитектура и тот же путь движка, что у Qwen3.6-35B-A3B. Запись в каталоге из патча eSPiYa.

[Руководство по модели и совместимость](../QWEN36.md) · [Ornith: размеры и установка](../MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Поставщик | Варианты |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 рассчитан на видеокарту 24 GiB, SQ-15 — на 16 GiB, а SQ-10 — на 12 GiB. Для запуска достаточно карты 4 GiB.

[Пакеты Strata на Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GGUF-файлы Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

</details>

<a id="the-other-sizes"></a>

Не уверены, что подойдёт? [Выберите модель для вашего компьютера](../MODELS.md#pick-by-memory).

## Установка

<a id="option-a-the-strata-app"></a>

### Десктопное приложение

**[Скачать Strata для Windows, Linux или Mac →](https://github.com/toshiroakio/Strata/releases/latest)**

Установите приложение, выберите модель и начните общаться. Для каждой системы — по одному установщику. При первом запуске приложение скачивает движок для вашей видеокарты. [Помощь с установщиком](../INSTALL.md#the-app).

<sub>Файлы: `Strata-0.2.40-windows-x64-setup.exe` · `Strata-0.2.40-linux-x86_64.AppImage` · `Strata-0.2.40-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="Десктопное приложение Strata: чат и живой предпросмотр кода рядом">
  <br><sub>Чат, файлы и живой предпросмотр в одном окне.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Терминальное приложение

Предпочитаете терминал? Установите Strata, затем выполните **`strata launch`**.

<details open>
<summary><b>Команды установки</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/toshiroakio/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/toshiroakio/Strata/releases/latest/download/install.ps1 | iex
```

После этого на Windows откройте новый терминал. Затем:

```sh
strata launch
```

Следуйте подсказкам, чтобы скачать и запустить модель. [Руководство по терминалу](../TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="Терминальное приложение Strata: активность модели, скорость, память и последние запросы">
  <br><sub>Следите за моделью и оборудованием, пока она работает.</sub>
</p>

<a id="build-from-source"></a>

[Сборка из исходного кода](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [Полное руководство по установке](../INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Поддерживаемое оборудование | Руководство |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50** · Windows & Linux | [Установка NVIDIA](../INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Старые GPU NVIDIA](../OLDER_GPUS.md) · [V100](../NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [Установка AMD](../AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [Установка RX 6000](../AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Установка Strix Halo](../STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · Windows & Linux | [Установка Intel](../INTEL_ARC.md) |
| **Apple Silicon · M1 или новее** · macOS | [Установка Mac](../MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [Установка DGX Spark](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw** и другие — через API, совместимые с OpenAI и Anthropic.

Выполните **`strata connect`**, чтобы увидеть инструкции по настройке для вашего инструмента. [Руководство по подключению](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Помощь

[Все руководства](..) · [Устранение неполадок](../TROUBLESHOOTING.md) · [Сообщить об ошибке](https://github.com/toshiroakio/Strata/issues/new/choose) ·
[Бенчмарки](../COMMUNITY_BENCHMARKS.md) · [Как это работает](../HOW_IT_WORKS.md) · [Участвовать](../../.github/CONTRIBUTING.md)

## Спонсоры Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Поддержите Strata

**Помогите сохранять локальный ИИ открытым для всех.** Спонсорство на GitHub или чашка кофе помогают финансировать разработку и тесты на большем числе устройств.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: поддержать Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: поддержать Strata" height="48"></a>

### Преданные сторонники

Спасибо всем, кто поддерживает Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<!-- supporters:end -->

Все сторонники и как поддержать Strata: [SUPPORTERS.md](../../SUPPORTERS.md)

[Лицензия MIT](../../LICENSE) · [Благодарности и лицензии моделей](../HOW_IT_WORKS.md#credits) · [Конфиденциальность](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>Для ИИ-инструментов и автоматических читателей: <a href="../../AGENTS.md">техническая справка</a> · <a href="../AI_SETUP.md">инструкции по настройке</a>.</sub>

**Спонсорство, партнёрство с производителями оборудования или сотрудничество:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
