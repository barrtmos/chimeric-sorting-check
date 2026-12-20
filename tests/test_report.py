"""Проверки графиков и технического отчёта (задания 11 и 13).

Проверяются:
1. Совпадение блока ``PAPER`` в ``experiments/make_figures.py`` с ``config.paper`` в JSON
   и наличие явного источника (страница/рисунок) у каждой цифры статьи.
2. Генерация всех 14 непустых PNG (EN и RU) во временный каталог и наличие готовых
   графиков в ``results/figures/``.
3. Целостность всех локальных ссылок и картинок в ``REPORT.md`` и ``REPORT.ru.md``,
   соблюдение правил записи (``p ≤ 0.001``, отсутствие ссылок на файлы/пути приватного
   хаба и неподтверждённых формулировок).
4. Якорная программная сверка реестра ключевых цифр (только пути в 6 JSON + якорь строки
   таблицы/фразы, поиск отдельного числа по границам цифр) и мутационная самопроверка,
   что искажение числа в его строке действительно роняет тест.

Тесты не запускают ``experiments/authors_code/`` и не требуют копии репозитория авторов.
"""

from __future__ import annotations

import json
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from experiments.make_figures import FIGURE_FILES, PAPER, generate_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT_EN = ROOT / "REPORT.md"
REPORT_RU = ROOT / "REPORT.ru.md"
MAKE_FIGURES = ROOT / "experiments" / "make_figures.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

JSON_FILES = (
    "stage4_baseline.json",
    "stage5_mobility.json",
    "stage5_bursts.json",
    "stage5_duplicates.json",
    "stage5_disorder.json",
    "authors_code_run.json",
)


@pytest.fixture(scope="module")
def jsons() -> dict[str, dict]:
    missing = [name for name in JSON_FILES if not (RESULTS / name).is_file()]
    if missing:
        pytest.skip(f"нет готовых JSON: {missing}")
    return {name: json.loads((RESULTS / name).read_text(encoding="utf-8")) for name in JSON_FILES}


# ---------------------------------------------------------------------------
# 1. Сверка блока PAPER с config.paper в JSON
# ---------------------------------------------------------------------------


def test_paper_block_has_sources_and_matches_json_config(jsons: dict[str, dict]) -> None:
    for section_name, section in PAPER.items():
        if "source" in section:
            assert isinstance(section["source"], str) and section["source"].strip(), section_name
        else:
            for key, entry in section.items():
                assert isinstance(entry["source"], str) and entry["source"].strip(), (section_name, key)

    bursts_paper = jsons["stage5_bursts.json"]["config"]["paper"]
    for comp, val in bursts_paper["swaps"].items():
        assert PAPER["swaps"][comp]["value"] == pytest.approx(val)
    for comp, (val, pct) in bursts_paper["peaks"].items():
        assert PAPER["peaks"][comp]["value"] == pytest.approx(val)
        assert PAPER["peaks"][comp]["percent"] == pct

    dup_paper = jsons["stage5_duplicates.json"]["config"]["paper"]
    for comp, val in dup_paper["final"].items():
        assert PAPER["duplicates_final"][comp]["value"] == pytest.approx(val)
    for comp, (val, pct) in dup_paper["max"].items():
        assert PAPER["duplicates_max"][comp]["value"] == pytest.approx(val)
        assert PAPER["duplicates_max"][comp]["percent"] == pct


# ---------------------------------------------------------------------------
# 2. Генерация 12 PNG во временный каталог, наличие готовых файлов и права
# ---------------------------------------------------------------------------


def test_make_figures_generates_all_14_pngs(tmp_path: Path, jsons: dict[str, dict]) -> None:
    out_dir = tmp_path / "figures"
    created = generate_all(RESULTS, out_dir, dpi=110)
    assert len(created) == 14
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o755
    for lang in ("en", "ru"):
        assert stat.S_IMODE((out_dir / lang).stat().st_mode) == 0o755
        for fname in FIGURE_FILES:
            path = out_dir / lang / fname
            assert path.is_file(), path
            assert stat.S_IMODE(path.stat().st_mode) == 0o644
            data = path.read_bytes()
            assert len(data) > 10_000, (path, len(data))
            assert data.startswith(PNG_SIGNATURE), path


def test_production_figures_exist_and_are_valid_pngs() -> None:
    fig_root = RESULTS / "figures"
    for lang in ("en", "ru"):
        for fname in FIGURE_FILES:
            path = fig_root / lang / fname
            assert path.is_file(), f"не найден график {path}"
            data = path.read_bytes()
            assert len(data) > 10_000 and data.startswith(PNG_SIGNATURE), path


# ---------------------------------------------------------------------------
# 3. Локальные ссылки, картинки и правила оформления отчётов
# ---------------------------------------------------------------------------


LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


@pytest.mark.parametrize(("report_path", "lang", "other_name"), [
    (REPORT_EN, "en", "REPORT.ru.md"),
    (REPORT_RU, "ru", "REPORT.md"),
])
def test_report_links_images_and_conventions(report_path: Path, lang: str, other_name: str) -> None:
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")
    first_line = text.splitlines()[0]
    assert f"({other_name})" in first_line, "в первой строке должна быть перекрёстная ссылка"

    targets = LINK_RE.findall(text)
    local_targets = [t.split("#", 1)[0] for t in targets if not t.startswith(("http://", "https://", "#"))]
    assert local_targets, "в отчёте должны быть локальные ссылки и картинки"
    for rel in local_targets:
        resolved = (report_path.parent / rel).resolve()
        assert resolved.exists(), f"{report_path.name}: битая ссылка {rel!r}"

    for fname in FIGURE_FILES:
        expected_img = f"results/figures/{lang}/{fname}"
        assert expected_img in text, f"{report_path.name}: не встроен график {expected_img}"

    # Правило записи перестановочного p при k = 0: только p ≤ 0.001, не p = 0.001.
    assert "p = 0.001" not in text and "p=0.001" not in text
    assert "p ≤ 0.001" in text

    # Не ссылаться на файлы приватного хаба, не переносить «горячие точки» и ошибочные 48 / 30.
    low = text.lower()
    assert "st_levin.pdf" not in low
    assert "горячих точ" not in low and "hot spot" not in low
    assert "48 вариантов" not in low and "48 setups" not in low
    assert "30 вариантов" not in low and "30 setups" not in low


def test_make_figures_and_authors_artifacts_have_no_private_hub_refs() -> None:
    targets = [
        MAKE_FIGURES,
        RESULTS / "authors_code_run.json",
        ROOT / "experiments" / "authors_code" / "worker.py",
        ROOT / "experiments" / "authors_code" / "run_and_analyze.py",
    ]
    for path in targets:
        assert path.is_file(), path
        low = path.read_text(encoding="utf-8").lower()
        assert "st_levin.pdf" not in low, path
        assert "sorting-morphogenesis-check" not in low, path


# ---------------------------------------------------------------------------
# 4. Якорная программная сверка ключевых цифр обоих отчётов с пятью JSON
# ---------------------------------------------------------------------------


def _get(obj: object, path: tuple[str | int, ...]) -> object:
    cur = obj
    for key in path:
        cur = cur[key]  # type: ignore[index]
    return cur


def _boot(data: dict, **match: object) -> dict:
    for entry in data["bootstrap"]:
        if all(entry.get(k) == v for k, v in match.items()):
            return entry["result"]
    raise KeyError(f"bootstrap-запись не найдена: {match}")


def _patterns(value: float | int, decimals: int, kind: str, *, allow_comma: bool) -> list[str]:
    """Допустимые текстовые представления числа (в русской версии допускается запятая)."""
    if kind == "int":
        iv = int(round(value))
        plain = str(iv)
        spaced = f"{iv:,}".replace(",", " ")
        comma_sep = f"{iv:,}"
        return list(dict.fromkeys([plain, spaced, comma_sep]))
    if kind == "percent":
        scaled = float(value) * 100.0
        raw = f"{scaled:.{decimals}f}%"
        out = [raw]
        if allow_comma and "." in raw:
            out.append(raw.replace(".", ","))
        return out
    if kind == "signed":
        raw = f"{float(value):+.{decimals}f}"
        variants = [raw]
        if raw.startswith("-"):
            variants.append("−" + raw[1:])
        if allow_comma:
            variants += [v.replace(".", ",") for v in list(variants)]
        return list(dict.fromkeys(variants))
    if kind == "float":
        raw = f"{float(value):.{decimals}f}"
        variants = [raw]
        if raw.startswith("-"):
            variants.append("−" + raw[1:])
        if allow_comma:
            variants += [v.replace(".", ",") for v in list(variants)]
        return list(dict.fromkeys(variants))
    raise ValueError(f"неизвестный формат {kind!r}")


def _standalone_regex(candidate: str, kind: str) -> re.Pattern[str]:
    """Регулярка для поиска числа как отдельного токена, а не подстроки другого числа."""
    escaped = re.escape(candidate)
    # Слева не должно быть цифры, точки или запятой; для беззнаковых — также знака минуса.
    left = r"(?<![0-9.,+\-−])" if kind == "signed" else r"(?<![0-9.,\-−])"
    # Справа не должно быть цифры или разделителя с цифрой (0.591 не сработает в 0.5912,
    # а 10 не сработает в 100 или 10.6; пунктуация в конце фразы вроде «10, » допускается).
    right = r"(?![0-9]|[.,][0-9])"
    return re.compile(left + escaped + right)


def _slice_after(lines: list[str], heading: str) -> list[str]:
    """Вернуть строки раздела начиная с ``heading`` до следующего заголовка того же/высшего уровня."""
    start = None
    for i, line in enumerate(lines):
        if heading in line:
            start = i
            break
    if start is None:
        return []
    level = len(lines[start]) - len(lines[start].lstrip("#")) if lines[start].startswith("#") else 99
    out = [lines[start]]
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            cur_level = len(line) - len(line.lstrip("#"))
            if cur_level <= level:
                break
        out.append(line)
    return out


@dataclass(frozen=True)
class KeyEntry:
    label: str
    json_file: str
    extractor: Callable[[dict], float | int]
    decimals: int
    kind: str
    en_section: str
    en_anchor: str
    ru_section: str
    ru_anchor: str


# Реестр ключевых цифр: путь в JSON + якорь раздела и строки таблицы/фразы в EN и RU.
# Ни одно ожидаемое число в реестр и в якоря руками не вбивается.
KEY_REGISTRY: tuple[KeyEntry, ...] = (
    # --- Опыт 06: stage4_baseline.json ---
    KeyEntry("06: count compositions", "stage4_baseline.json", lambda d: len(d["compositions"]), 0, "int",
             "### 3.1", "**Data:** [`results/stage4_baseline.json`]", "### 3.1", "**Данные:** [`results/stage4_baseline.json`]"),
    KeyEntry("06: B|B swaps", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B|B", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Attempts", "| `B\\|B` |", "#### Обмены и попытки", "| `B\\|B` (П\\|П) |"),
    KeyEntry("06: S|S swaps", "stage4_baseline.json", lambda d: _get(d, ("compositions", "S|S", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Attempts", "| `S\\|S` |", "#### Обмены и попытки", "| `S\\|S` (Выб\\|Выб) |"),
    KeyEntry("06: B+S swaps", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+S", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Attempts", "| `B+S` |", "#### Обмены и попытки", "| `B+S` (П+Выб) |"),
    KeyEntry("06: I+S swaps", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Attempts", "| `I+S` |", "#### Обмены и попытки", "| `I+S` (Вст+Выб) |"),
    KeyEntry("06: B+I+S swaps", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I+S", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Attempts", "| `B+I+S` |", "#### Обмены и попытки", "| `B+I+S` (П+Вст+Выб) |"),
    KeyEntry("06: I|I attempts", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I|I", "sorting", "attempts", "mean")), 0, "int",
             "#### Swaps and Attempts", "| `I\\|I` |", "#### Обмены и попытки", "| `I\\|I` (Вст\\|Вст) |"),
    KeyEntry("06: B+S MAIN/PAIRS peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+S", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "| `B+S` | **", "#### Пики агрегации", "| `B+S` | **"),
    KeyEntry("06: B+I MAIN/PAIRS peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "| `B+I` | **", "#### Пики агрегации", "| `B+I` | **"),
    KeyEntry("06: I+S MAIN/PAIRS peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "| `I+S` | **", "#### Пики агрегации", "| `I+S` | **"),
    KeyEntry("06: B+I+S MAIN/PAIRS peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I+S", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "| `B+I+S` | **", "#### Пики агрегации", "| `B+I+S` | **"),
    KeyEntry("06: B|B MAIN/PAIRS peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B|B", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "| `B\\|B` (null) |", "#### Пики агрегации", "| `B\\|B` (нуль) |"),
    KeyEntry("06: B+S AUTH/AUTH peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+S", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "**Authors' grid & ruler", "| `B+S` |", "**Авторская сетка и линейка", "| `B+S` |"),
    KeyEntry("06: B+I AUTH/AUTH peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "**Authors' grid & ruler", "| `B+I` |", "**Авторская сетка и линейка", "| `B+I` |"),
    KeyEntry("06: I+S AUTH/AUTH peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "**Authors' grid & ruler", "| `I+S` |", "**Авторская сетка и линейка", "| `I+S` |"),
    KeyEntry("06: B+I+S AUTH/AUTH peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I+S", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "**Authors' grid & ruler", "| `B+I+S` |", "**Авторская сетка и линейка", "| `B+I+S` |"),
    KeyEntry("06: B|B AUTH gmax", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B|B", "aggregation", "grids", "authors", "authors", "peaks", "mean_grid_max")), 3, "float",
             "**Authors' grid & ruler", "| `B\\|B` |", "**Авторская сетка и линейка", "| `B\\|B` |"),
    KeyEntry("06: B|B AUTH fmax", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B|B", "aggregation", "grids", "authors", "authors", "peaks", "mean_frame_max")), 3, "float",
             "**Authors' grid & ruler", "| `B\\|B` |", "**Авторская сетка и линейка", "| `B\\|B` |"),
    KeyEntry("06: I|I AUTH gmax", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I|I", "aggregation", "grids", "authors", "authors", "peaks", "mean_grid_max")), 3, "float",
             "**Authors' grid & ruler", "| `I\\|I` |", "**Авторская сетка и линейка", "| `I\\|I` |"),
    KeyEntry("06: S|S AUTH gmax", "stage4_baseline.json", lambda d: _get(d, ("compositions", "S|S", "aggregation", "grids", "authors", "authors", "peaks", "mean_grid_max")), 3, "float",
             "**Authors' grid & ruler", "| `S\\|S` |", "**Авторская сетка и линейка", "| `S\\|S` |"),
    KeyEntry("06: B+S ALL_SAME peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+S", "aggregation", "grids", "main", "all_same", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "literal Methods ruler (`Grid.MAIN / ALL_SAME`", "#### Пики агрегации", "буквальной линейке «Методов» (`Grid.MAIN / ALL_SAME`"),
    KeyEntry("06: I+S ALL_SAME peak", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "aggregation", "grids", "main", "all_same", "peaks", "peak")), 3, "float",
             "#### Aggregation Peaks", "literal Methods ruler (`Grid.MAIN / ALL_SAME`", "#### Пики агрегации", "буквальной линейке «Методов» (`Grid.MAIN / ALL_SAME`"),
    KeyEntry("06: B+S−B|B boot diff", "stage4_baseline.json", lambda d: _boot(d, experiment="B+S", control="B|B", grid="main", ruler="pairs")["diff"]["peak"]["estimate"], 3, "signed",
             "#### Aggregation Peaks", "| `B+S` | **", "#### Пики агрегации", "| `B+S` | **"),
    KeyEntry("06: B+I−B|B boot diff", "stage4_baseline.json", lambda d: _boot(d, experiment="B+I", control="B|B", grid="main", ruler="pairs")["diff"]["peak"]["estimate"], 3, "signed",
             "#### Aggregation Peaks", "| `B+I` | **", "#### Пики агрегации", "| `B+I` | **"),
    KeyEntry("06: I+S−I|I boot diff", "stage4_baseline.json", lambda d: _boot(d, experiment="I+S", control="I|I", grid="main", ruler="pairs")["diff"]["peak"]["estimate"], 3, "signed",
             "#### Aggregation Peaks", "| `I+S` | **", "#### Пики агрегации", "| `I+S` | **"),
    KeyEntry("06: B+I+S−I|I|I boot diff", "stage4_baseline.json", lambda d: _boot(d, experiment="B+I+S", control="I|I|I", grid="main", ruler="pairs")["diff"]["peak"]["estimate"], 3, "signed",
             "#### Aggregation Peaks", "| `B+I+S` | **", "#### Пики агрегации", "| `B+I+S` | **"),
    KeyEntry("06: I+S max run length", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "runs", "peak", "mean_max_length")), 1, "float",
             "#### Same-Color Runs", "- `I+S @", "#### Однородные серии", "- `I+S @"),
    KeyEntry("06: I+S share in runs >= 10", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "runs", "peak", "share_in_runs_ge_10")), 1, "percent",
             "#### Same-Color Runs", "- `I+S @", "#### Однородные серии", "- `I+S @"),
    KeyEntry("06: I+S I-I episode frames", "stage4_baseline.json", lambda d: _get(d, ("compositions", "I+S", "neighbours", "by_label_pair", "0-0", "mean_frames")), 1, "float",
             "#### Same-Color Runs", "- `I+S @", "#### Однородные серии", "- `I+S @"),
    KeyEntry("06: B+I+S S max run length", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B+I+S", "runs", "peak", "by_label", "2", "mean_max_length")), 2, "float",
             "#### Same-Color Runs", "- `B+I+S @", "#### Однородные серии", "- `B+I+S @"),
    KeyEntry("06: B|B recolor null p", "stage4_baseline.json", lambda d: _get(d, ("compositions", "B|B", "recolor", "rulers", "pairs", "indicators", "peak", "p_value")), 3, "float",
             "#### Aggregation Peaks", "| `B\\|B` (null) |", "#### Пики агрегации", "| `B\\|B` (нуль) |"),

    # --- Опыт 07: stage5_mobility.json ---
    KeyEntry("07: count setups", "stage5_mobility.json", lambda d: len(d["setups"]), 0, "int",
             "### 3.2", "**Data:** [`results/stage5_mobility.json`]", "### 3.2", "**Данные:** [`results/stage5_mobility.json`]"),
    KeyEntry("07: B|B@5 peak PAIRS", "stage5_mobility.json", lambda d: _get(d, ("setups", "B|B@5", "aggregation", "pairs", "peaks", "peak")), 3, "float",
             "#### Part 1:", "| **5%** |", "#### Часть 1:", "| **5%** |"),
    KeyEntry("07: B|B@5 boot diff vs 100%", "stage5_mobility.json", lambda d: _boot(d, experiment="B|B@5", control="B|B@100", ruler="pairs")["diff"]["peak"]["estimate"], 3, "signed",
             "#### Part 1:", "| **5%** |", "#### Часть 1:", "| **5%** |"),
    KeyEntry("07: B|B@5 slow-slow frames", "stage5_mobility.json", lambda d: _get(d, ("setups", "B|B@5", "neighbours", "by_label_pair", "1-1", "mean_frames")), 1, "float",
             "#### Part 1:", "| **5%** |", "#### Часть 1:", "| **5%** |"),
    KeyEntry("07: I+S zones C explained", "stage5_mobility.json", lambda d: _get(d, ("setups", "I+S", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "I+S", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Part 2:", "| `I+S` |", "#### Часть 2:", "| `I+S` |"),
    KeyEntry("07: B+S zones C explained", "stage5_mobility.json", lambda d: _get(d, ("setups", "B+S", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "B+S", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Part 2:", "| `B+S` |", "#### Часть 2:", "| `B+S` |"),
    KeyEntry("07: B+I+S zones C explained", "stage5_mobility.json", lambda d: _get(d, ("setups", "B+I+S", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "B+I+S", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Part 2:", "| `B+I+S` |", "#### Часть 2:", "| `B+I+S` |"),
    KeyEntry("07: B+I zones C explained", "stage5_mobility.json", lambda d: _get(d, ("setups", "B+I", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "B+I", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Part 2:", "| `B+I` |", "#### Часть 2:", "| `B+I` |"),
    KeyEntry("07: B|B@5 zones C explained", "stage5_mobility.json", lambda d: _get(d, ("setups", "B|B@5", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "B|B@5", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Part 2:", "| `B\\|B@5` |", "#### Часть 2:", "| `B\\|B@5` |"),
    KeyEntry("07: I+S Q1 I blocked share", "stage5_mobility.json", lambda d: _get(d, ("setups", "I+S", "xray", "movement", "0", "quarters", 0, "blocked_share")), 1, "percent",
             "#### Part 2:", "**Left-edge pumping", "#### Часть 2:", "**Откачка влево"),
    KeyEntry("07: I+S Q1 I foreign shift", "stage5_mobility.json", lambda d: _get(d, ("setups", "I+S", "xray", "movement", "0", "quarters", 0, "moved_mean_shift")), 2, "signed",
             "#### Part 2:", "**Left-edge pumping", "#### Часть 2:", "**Откачка влево"),
    KeyEntry("07: B+I Q1 I blocked share", "stage5_mobility.json", lambda d: _get(d, ("setups", "B+I", "xray", "movement", "1", "quarters", 0, "blocked_share")), 1, "percent",
             "#### Part 2:", "**Local sticking of slow pairs", "#### Часть 2:", "**Локальное залипание медленных"),

    # --- Опыт 08: stage5_bursts.json ---
    KeyEntry("08: count setups", "stage5_bursts.json", lambda d: len(d["setups"]), 0, "int",
             "### 3.3", "**Data:** [`results/stage5_bursts.json`]", "### 3.3", "**Данные:** [`results/stage5_bursts.json`]"),
    KeyEntry("08: S|S@5 swaps", "stage5_bursts.json", lambda d: _get(d, ("setups", "S|S@5", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks", "| `S\\|S` | Swaps", "#### Обмены и пики", "| `S\\|S` | Обмены"),
    KeyEntry("08: S|S@20 swaps", "stage5_bursts.json", lambda d: _get(d, ("setups", "S|S@20", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks", "| `S\\|S` | Swaps", "#### Обмены и пики", "| `S\\|S` | Обмены"),
    KeyEntry("08: S|S@inf swaps", "stage5_bursts.json", lambda d: _get(d, ("setups", "S|S@inf", "sorting", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks", "| `S\\|S` | Swaps", "#### Обмены и пики", "| `S\\|S` | Обмены"),
    KeyEntry("08: B+S@5 AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@5", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+S@20 AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@20", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+S@100 AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@100", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+S@inf AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@inf", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+S@inf PAIRS peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@inf", "aggregation", "grids", "main", "pairs", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+S` | Peak (`Grid.MAIN", "#### Обмены и пики", "| `B+S` | Пик (`Grid.MAIN"),
    KeyEntry("08: I+S@inf AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "I+S@inf", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `I+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `I+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+I@inf AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+I@inf", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+I` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+I` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+I+S@inf AUTH peak", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+I+S@inf", "aggregation", "grids", "authors", "authors", "peaks", "peak")), 3, "float",
             "#### Swaps and Peaks", "| `B+I+S` | Peak (`Grid.AUTHORS", "#### Обмены и пики", "| `B+I+S` | Пик (`Grid.AUTHORS"),
    KeyEntry("08: B+S@inf zones C explained", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@inf", "xray", "strata", "partitions", "zones", str(_get(d, ("setups", "B+S@inf", "xray", "strata", "peak_percent"))), "explained_share")), 0, "percent",
             "#### Swaps and Peaks", "In `B+S@∞`, spatial zones", "#### Обмены и пики", "В `B+S@∞` вклад зон"),
    KeyEntry("08: B+S@inf B-B frames", "stage5_bursts.json", lambda d: _get(d, ("setups", "B+S@inf", "neighbours", "by_label_pair", "0-0", "mean_frames")), 1, "float",
             "#### Swaps and Peaks", "In `B+S@∞`, spatial zones", "#### Обмены и пики", "В `B+S@∞` вклад зон"),

    # --- Опыт 09: stage5_duplicates.json ---
    KeyEntry("09: count setups", "stage5_duplicates.json", lambda d: len(d["setups"]), 0, "int",
             "### 3.4", "**Data:** [`results/stage5_duplicates.json`]", "### 3.4", "**Данные:** [`results/stage5_duplicates.json`]"),
    KeyEntry("09: A:B+S@1 AUTH final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "aggregation", "grids", "authors", "authors", "final")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@1` |", "#### Блоки A и B", "| `A:B+S@1` |"),
    KeyEntry("09: A:B+S@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@1` |", "#### Блоки A и B", "| `A:B+S@1` |"),
    KeyEntry("09: A:B+S@inf AUTH final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@inf", "aggregation", "grids", "authors", "authors", "final")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@∞` |", "#### Блоки A и B", "| `A:B+S@∞` |"),
    KeyEntry("09: A:B+S@inf PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@inf", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@∞` |", "#### Блоки A и B", "| `A:B+S@∞` |"),
    KeyEntry("09: A:I+S@1 AUTH final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:I+S@1", "aggregation", "grids", "authors", "authors", "final")), 3, "float",
             "#### Blocks A and B", "| `A:I+S@1` |", "#### Блоки A и B", "| `A:I+S@1` |"),
    KeyEntry("09: A:I+S@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:I+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `A:I+S@1` |", "#### Блоки A и B", "| `A:I+S@1` |"),
    KeyEntry("09: A:B+I@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+I@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `A:B+I@1` |", "#### Блоки A и B", "| `A:B+I@1` |"),
    KeyEntry("09: B:B+S@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "B:B+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `B:B+S@1` |", "#### Блоки A и B", "| `B:B+S@1` |"),
    KeyEntry("09: B:I+S@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "B:I+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Blocks A and B", "| `B:I+S@1` |", "#### Блоки A и B", "| `B:I+S@1` |"),
    KeyEntry("09: A:B+S@1 inside share", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "finish", "final", "inside_share")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@1` |", "#### Блоки A и B", "| `A:B+S@1` |"),
    KeyEntry("09: A:B+S@1 boundary share", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "finish", "final", "boundary_share")), 3, "float",
             "#### Blocks A and B", "| `A:B+S@1` |", "#### Блоки A и B", "| `A:B+S@1` |"),
    KeyEntry("09: A:B+S@1 profile pos 0 B", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "finish", "final", "position_profile", "0", "shares", 0)), 2, "float",
             "#### Blocks A and B", "**Mechanism inside blocks:**", "#### Блоки A и B", "**Механика внутри блоков:**"),
    KeyEntry("09: A:B+S@1 profile pos 9 B", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "finish", "final", "position_profile", "0", "shares", 9)), 2, "float",
             "#### Blocks A and B", "**Mechanism inside blocks:**", "#### Блоки A и B", "**Механика внутри блоков:**"),
    KeyEntry("09: A:B+S@1 S first entry %", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "entry", "1", "first_entry_percent")), 1, "float",
             "#### Blocks A and B", "**Mechanism inside blocks:**", "#### Блоки A и B", "**Механика внутри блоков:**"),
    KeyEntry("09: A:B+S@1 B first entry %", "stage5_duplicates.json", lambda d: _get(d, ("setups", "A:B+S@1", "entry", "0", "first_entry_percent")), 1, "float",
             "#### Blocks A and B", "**Mechanism inside blocks:**", "#### Блоки A и B", "**Механика внутри блоков:**"),
    KeyEntry("09: C1 total sorted", "stage5_duplicates.json", lambda d: sum(int(round(s["sorting"]["sorted_share"] * s["sorting"]["runs"])) for k, s in d["setups"].items() if k.startswith("C1:")), 0, "int",
             "#### Block C:", "- **C1 (`selection_swap_equal = True`", "#### Блок C:", "- **C1 (`selection_swap_equal = True`"),
    KeyEntry("09: C1 total runs", "stage5_duplicates.json", lambda d: sum(s["sorting"]["runs"] for k, s in d["setups"].items() if k.startswith("C1:")), 0, "int",
             "#### Block C:", "- **C1 (`selection_swap_equal = True`", "#### Блок C:", "- **C1 (`selection_swap_equal = True`"),
    KeyEntry("09: C2:B+S@1 PAIRS final", "stage5_duplicates.json", lambda d: _get(d, ("setups", "C2:B+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Block C:", "- **C2 (fixed random tie-break", "#### Блок C:", "- **C2 (фиксированный `tie-break`"),

    # --- Опыт 10: stage5_disorder.json ---
    KeyEntry("10: count setups", "stage5_disorder.json", lambda d: len(d["setups"]), 0, "int",
             "### 3.5", "**Data:** [`results/stage5_disorder.json`]", "### 3.5", "**Данные:** [`results/stage5_disorder.json`]"),
    KeyEntry("10: A:S↑+B↓@1 swap_limit share", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "stop", "shares", "swap_limit")), 2, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@1 swaps mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "stop", "swaps", "mean")), 0, "int",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@1 moving mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "stop", "activity_mean", "moving")), 1, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@1 mono mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "order", "final", "monotonicity", "mean")), 1, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@inf mono mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@inf", "order", "final", "monotonicity", "mean")), 1, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@∞` |", "#### Причины остановки", "| `A:S↑+B↓@∞` |"),
    KeyEntry("10: A:S↑+B↓@1 tau mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "order", "final", "kendall_tau", "mean")), 3, "signed",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@1` |", "#### Причины остановки", "| `A:S↑+B↓@1` |"),
    KeyEntry("10: A:S↑+B↓@inf PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@inf", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `A:S↑+B↓@∞` |", "#### Причины остановки", "| `A:S↑+B↓@∞` |"),
    KeyEntry("10: A:B↑+I↓@1 frozen share", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:B↑+I↓@1", "stop", "shares", "frozen")), 2, "float",
             "#### Stop Reasons", "| `A:B↑+I↓@1` |", "#### Причины остановки", "| `A:B↑+I↓@1` |"),
    KeyEntry("10: A:B↑+I↓@1 mono mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:B↑+I↓@1", "order", "final", "monotonicity", "mean")), 1, "float",
             "#### Stop Reasons", "| `A:B↑+I↓@1` |", "#### Причины остановки", "| `A:B↑+I↓@1` |"),
    KeyEntry("10: A:B↑+I↓@1 tau mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:B↑+I↓@1", "order", "final", "kendall_tau", "mean")), 3, "signed",
             "#### Stop Reasons", "| `A:B↑+I↓@1` |", "#### Причины остановки", "| `A:B↑+I↓@1` |"),
    KeyEntry("10: A:B↑+I↓@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:B↑+I↓@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `A:B↑+I↓@1` |", "#### Причины остановки", "| `A:B↑+I↓@1` |"),
    KeyEntry("10: A:I↑+S↓@1 swaps mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:I↑+S↓@1", "stop", "swaps", "mean")), 0, "int",
             "#### Stop Reasons", "| `A:I↑+S↓@1` |", "#### Причины остановки", "| `A:I↑+S↓@1` |"),
    KeyEntry("10: A:I↑+S↓@1 mono mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:I↑+S↓@1", "order", "final", "monotonicity", "mean")), 1, "float",
             "#### Stop Reasons", "| `A:I↑+S↓@1` |", "#### Причины остановки", "| `A:I↑+S↓@1` |"),
    KeyEntry("10: A:I↑+S↓@1 tau mean", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:I↑+S↓@1", "order", "final", "kendall_tau", "mean")), 3, "signed",
             "#### Stop Reasons", "| `A:I↑+S↓@1` |", "#### Причины остановки", "| `A:I↑+S↓@1` |"),
    KeyEntry("10: A:I↑+S↓@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:I↑+S↓@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `A:I↑+S↓@1` |", "#### Причины остановки", "| `A:I↑+S↓@1` |"),
    KeyEntry("10: A:S↑+S↓@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+S↓@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `A:S↑+S↓@1`", "#### Причины остановки", "| `A:S↑+S↓@1`"),
    KeyEntry("10: A:I↑+I↓@1 authors runs_used", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:I↑+I↓@1", "aggregation", "grids", "authors", "runs_used")), 0, "int",
             "### 3.5", "**CI and edge-case notes:**", "### 3.5", "**Замечания по ДИ и граничным случаям:**"),
    KeyEntry("10: factor 1.25 final points", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "factor", "1.25", "points_at_final_frame")), 0, "int",
             "#### Stop Reasons", "**Freeze vs oscillation:**", "#### Причины остановки", "**Замирание против качания:**"),
    KeyEntry("10: C:B+S@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "C:B+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `C:B+S@1`", "#### Причины остановки", "| `C:B+S@1`"),
    KeyEntry("10: C:B+I@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "C:B+I@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `C:B+I@1`", "#### Причины остановки", "| `C:B+I@1`"),
    KeyEntry("10: C:I+S@1 PAIRS final", "stage5_disorder.json", lambda d: _get(d, ("setups", "C:I+S@1", "aggregation", "grids", "main", "pairs", "final")), 3, "float",
             "#### Stop Reasons", "| `C:I+S@1`", "#### Причины остановки", "| `C:I+S@1`"),
    KeyEntry("10: C:B+I@1 frozen share", "stage5_disorder.json", lambda d: _get(d, ("setups", "C:B+I@1", "stop", "shares", "frozen")), 2, "float",
             "#### Stop Reasons", "| `C:B+I@1`", "#### Причины остановки", "| `C:B+I@1`"),
    KeyEntry("10: A:S↑+B↓@1 reverse-side swaps", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "stop", "selection", "up_reverse_side_swaps")), 1, "float",
             "#### Stop Reasons", "**Selection pointer breakdown", "#### Причины остановки", "**Поломка указателя Выбора"),
    KeyEntry("10: A:S↑+B↓@1 pointers outside", "stage5_disorder.json", lambda d: _get(d, ("setups", "A:S↑+B↓@1", "stop", "activity_mean", "selection_pointer_outside")), 1, "float",
             "#### Stop Reasons", "**Selection pointer breakdown", "#### Причины остановки", "**Поломка указателя Выбора"),

    # --- Задание 12 / Раздел 3.6: authors_code_run.json ---
    KeyEntry("12: total completed runs", "authors_code_run.json", lambda d: d["run_summary"]["completed_ok"] + d["run_summary_sequential"]["completed_ok"], 0, "int",
             "### 3.6", "**Data:** [`results/authors_code_run.json`]", "### 3.6", "**Данные:** [`results/authors_code_run.json`]"),
    KeyEntry("12: main B+S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+S`"),
    KeyEntry("12: main B+S B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+S`"),
    KeyEntry("12: main B+S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+S`"),
    KeyEntry("12: main B+I swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+I", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+I`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+I`"),
    KeyEntry("12: main B+I B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+I", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+I`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+I`"),
    KeyEntry("12: main B+I B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+I", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B+I`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B+I`"),
    KeyEntry("12: main I+S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I+S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `I+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `I+S`"),
    KeyEntry("12: main I+S B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I+S", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `I+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `I+S`"),
    KeyEntry("12: main I+S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I+S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `I+S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `I+S`"),
    KeyEntry("12: main B|B B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B|B", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B\\|B`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B\\|B`"),
    KeyEntry("12: main B|B B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B|B", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `B\\|B`", "#### Обмены и пики на коде авторов", "| `main_0.005` `B\\|B`"),
    KeyEntry("12: main I|I B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I|I", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `I\\|I`", "#### Обмены и пики на коде авторов", "| `main_0.005` `I\\|I`"),
    KeyEntry("12: main I|I B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I|I", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `I\\|I`", "#### Обмены и пики на коде авторов", "| `main_0.005` `I\\|I`"),
    KeyEntry("12: main S|S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "S|S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `S\\|S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `S\\|S`"),
    KeyEntry("12: main S|S B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "S|S", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `S\\|S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `S\\|S`"),
    KeyEntry("12: main S|S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "S|S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `main_0.005` `S\\|S`", "#### Обмены и пики на коде авторов", "| `main_0.005` `S\\|S`"),
    KeyEntry("12: seq B+S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "B+S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `seq_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `seq_0.005` `B+S`"),
    KeyEntry("12: seq B+S B1 peak", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "B+S", "authors_peaks", "mean_curve_peak")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `seq_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `seq_0.005` `B+S`"),
    KeyEntry("12: seq B+S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "B+S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `seq_0.005` `B+S`", "#### Обмены и пики на коде авторов", "| `seq_0.005` `B+S`"),
    KeyEntry("12: seq S|S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "S|S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `seq_0.005` `S\\|S`", "#### Обмены и пики на коде авторов", "| `seq_0.005` `S\\|S`"),
    KeyEntry("12: seq S|S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "S|S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `seq_0.005` `S\\|S`", "#### Обмены и пики на коде авторов", "| `seq_0.005` `S\\|S`"),
    KeyEntry("12: sens_0.0005 B+S B2 fmax", "authors_code_run.json", lambda d: _get(d, ("series", "sens_0.0005", "compositions", "B+S", "authors_peaks", "mean_frame_max")), 4, "float",
             "#### Swaps and Peaks on Authors' Code", "| `sens_0.0005` `B+S`", "#### Обмены и пики на коде авторов", "| `sens_0.0005` `B+S`"),
    KeyEntry("12: sens_0.05 S|S swaps", "authors_code_run.json", lambda d: _get(d, ("series", "sens_0.05", "compositions", "S|S", "swaps", "mean")), 1, "float",
             "#### Swaps and Peaks on Authors' Code", "| `sens_0.05` `S\\|S`", "#### Обмены и пики на коде авторов", "| `sens_0.05` `S\\|S`"),
    KeyEntry("12: main B+S Bubble consec swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "thread_bursts", "consecutive_swap_bursts", "by_type", "Bubble", "mean")), 2, "float",
             "#### Measured Thread Bursts", "| `main_0.005` `B+S` | `Bubble` |", "#### Измеренные серии потоков", "| `main_0.005` `B+S` | `Bubble` |"),
    KeyEntry("12: main B+S Bubble consec >=10", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "thread_bursts", "consecutive_swap_bursts", "by_type", "Bubble", "share_events_in_ge10")), 1, "percent",
             "#### Measured Thread Bursts", "| `main_0.005` `B+S` | `Bubble` |", "#### Измеренные серии потоков", "| `main_0.005` `B+S` | `Bubble` |"),
    KeyEntry("12: main I|I consec swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "I|I", "thread_bursts", "consecutive_swap_bursts", "by_type", "Insertion", "mean")), 2, "float",
             "#### Measured Thread Bursts", "| `main_0.005` `I\\|I` | `Insertion` |", "#### Измеренные серии потоков", "| `main_0.005` `I\\|I` | `Insertion` |"),
    KeyEntry("12: seq B+S Bubble consec swaps", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "B+S", "thread_bursts", "consecutive_swap_bursts", "by_type", "Bubble", "mean")), 2, "float",
             "#### Measured Thread Bursts", "| `seq_0.005` `B+S` | `Bubble` |", "#### Измеренные серии потоков", "| `seq_0.005` `B+S` | `Bubble` |"),
    KeyEntry("12: seq B+S Bubble consec >=10", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "B+S", "thread_bursts", "consecutive_swap_bursts", "by_type", "Bubble", "share_events_in_ge10")), 1, "percent",
             "#### Measured Thread Bursts", "| `seq_0.005` `B+S` | `Bubble` |", "#### Измеренные серии потоков", "| `seq_0.005` `B+S` | `Bubble` |"),
    KeyEntry("12: seq S|S lock >=10", "authors_code_run.json", lambda d: _get(d, ("series", "seq_0.005", "compositions", "S|S", "thread_bursts", "lock_acquisitions", "by_type", "Selection", "share_events_in_ge10")), 1, "percent",
             "#### Measured Thread Bursts", "| `seq_0.005` `S\\|S` | `Selection` |", "#### Измеренные серии потоков", "| `seq_0.005` `S\\|S` | `Selection` |"),
    KeyEntry("12: main B+S first10 swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "first_10", "swaps_mean")), 1, "float",
             "#### Measured Thread Bursts", "**Sensitivity to switch interval vs machine load:**", "#### Измеренные серии потоков", "**Чувствительность к интервалу переключения и нагрузке машины:**"),
    KeyEntry("12: main B+S first10 B1", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "first_10", "mean_curve_peak")), 4, "float",
             "#### Measured Thread Bursts", "**Sensitivity to switch interval vs machine load:**", "#### Измеренные серии потоков", "**Чувствительность к интервалу переключения и нагрузке машины:**"),
    KeyEntry("12: main B+S first10 B2", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "B+S", "first_10", "mean_frame_max")), 4, "float",
             "#### Measured Thread Bursts", "**Sensitivity to switch interval vs machine load:**", "#### Измеренные серии потоков", "**Чувствительность к интервалу переключения и нагрузке машины:**"),
    KeyEntry("12: main S|S first10 swaps", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "S|S", "first_10", "swaps_mean")), 1, "float",
             "#### Measured Thread Bursts", "**Sensitivity to switch interval vs machine load:**", "#### Измеренные серии потоков", "**Чувствительность к интервалу переключения и нагрузке машины:**"),
    KeyEntry("12: main S|S first10 B2", "authors_code_run.json", lambda d: _get(d, ("series", "main_0.005", "compositions", "S|S", "first_10", "mean_frame_max")), 4, "float",
             "#### Measured Thread Bursts", "**Sensitivity to switch interval vs machine load:**", "#### Измеренные серии потоков", "**Чувствительность к интервалу переключения и нагрузке машины:**"),
)


def _check_registry(text: str, jsons: dict[str, dict], *, lang: str) -> list[str]:
    """Проверить все записи ``KEY_REGISTRY`` строго в нужной строке нужного раздела как отдельные числа."""
    lines = text.splitlines()
    allow_comma = lang == "ru"
    errors: list[str] = []
    for entry in KEY_REGISTRY:
        section = entry.en_section if lang == "en" else entry.ru_section
        anchor = entry.en_anchor if lang == "en" else entry.ru_anchor
        scope = _slice_after(lines, section)
        if not scope:
            errors.append(f"{entry.label}: раздел {section!r} не найден в отчёте")
            continue
        matched_lines = [line for line in scope if anchor in line]
        if len(matched_lines) != 1:
            errors.append(
                f"{entry.label}: якорь {anchor!r} в разделе {section!r} нашёл {len(matched_lines)} строк (ожидалась ровно 1)"
            )
            continue
        val = entry.extractor(jsons[entry.json_file])
        candidates = _patterns(val, entry.decimals, entry.kind, allow_comma=allow_comma)
        regexes = [_standalone_regex(c, entry.kind) for c in candidates]
        if not any(rx.search(matched_lines[0]) for rx in regexes):
            errors.append(
                f"{entry.label}: в строке {anchor!r} нет отдельного числа из {candidates}"
            )
    return errors


@pytest.mark.parametrize(("report_path", "lang"), [(REPORT_EN, "en"), (REPORT_RU, "ru")])
def test_key_numbers_match_json_in_both_reports(
    jsons: dict[str, dict], report_path: Path, lang: str
) -> None:
    errors = _check_registry(report_path.read_text(encoding="utf-8"), jsons, lang=lang)
    assert not errors, f"{report_path.name} — расхождения с JSON:\n" + "\n".join(errors)


def test_anchored_check_catches_corrupted_numbers(jsons: dict[str, dict]) -> None:
    """Самопроверка: искажение числа в его строке (в т.ч. дописывание цифры) роняет сверку."""
    en_text = REPORT_EN.read_text(encoding="utf-8")
    ru_text = REPORT_RU.read_text(encoding="utf-8")
    assert _check_registry(en_text, jsons, lang="en") == []
    assert _check_registry(ru_text, jsons, lang="ru") == []

    # 1. Искажение дробного числа в строке таблицы (0.591 -> 0.592) и приписывание цифры (0.591 -> 0.5912).
    for bad in ("0.592", "0.5912"):
        mutated = "\n".join(
            line.replace("0.591", bad, 1) if line.startswith("| `B+S` | **") else line
            for line in en_text.splitlines()
        )
        errs = _check_registry(mutated, jsons, lang="en")
        assert any("06: B+S MAIN/PAIRS peak" in e for e in errs), (bad, errs)

    # 2. Искажение короткого целого числа в его строке (42 -> 48, 24 -> 30, 73 -> 74) — даже если
    # верное число встречается в других местах отчёта, тест обязан упасть.
    for anchor, old, bad, expected_label in (
        ("**Data:** [`results/stage5_duplicates.json`]", "42", "48", "09: count setups"),
        ("**Data:** [`results/stage5_disorder.json`]", "24", "30", "10: count setups"),
        ("**CI and edge-case notes:**", "73", "74", "10: A:I↑+I↓@1 authors runs_used"),
    ):
        mutated = "\n".join(
            line.replace(old, bad, 1) if anchor in line else line
            for line in en_text.splitlines()
        )
        errs = _check_registry(mutated, jsons, lang="en")
        assert any(expected_label in e for e in errs), (expected_label, errs)

    # 3. Искажение 7.35 -> 7.4 в русской версии и искажение цифры раздела 3.6 (1093.2 -> 1094.2).
    mutated_ru = "\n".join(
        line.replace("7.35", "7.4", 1) if line.startswith("- `B+I+S @") else line
        for line in ru_text.splitlines()
    )
    errs_ru = _check_registry(mutated_ru, jsons, lang="ru")
    assert any("06: B+I+S S max run length" in e for e in errs_ru), errs_ru

    mutated_36 = "\n".join(
        line.replace("1093.2", "1094.2", 1) if line.startswith("| `main_0.005` `S\\|S`") else line
        for line in en_text.splitlines()
    )
    errs_36 = _check_registry(mutated_36, jsons, lang="en")
    assert any("12: main S|S swaps" in e for e in errs_36), errs_36


def test_disorder_null_edge_case_is_explicitly_documented(jsons: dict[str, dict]) -> None:
    d10 = jsons["stage5_disorder.json"]
    for name in ("A:I↑+I↓@1", "A:I↑+I↓@inf"):
        s = d10["setups"][name]
        assert s["factor"] is None
        assert "pairs" not in s["aggregation"]["grids"]["authors"]
        assert s["aggregation"]["grids"]["authors"]["runs_used"] < len(s["per_run"])
    for path in (REPORT_EN, REPORT_RU):
        text = path.read_text(encoding="utf-8")
        assert "I↑+I↓" in text and "73" in text and "factor" in text
