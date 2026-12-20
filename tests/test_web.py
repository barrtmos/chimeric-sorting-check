"""Проверки интерактивного стенда и скрипта экспорта данных (задание 14).

Проверяются:
1. Детерминизм экспорта ``experiments/export_web_data.py`` и совпадение ``web/data.js``
   с переэкспортом.
2. Точное совпадение траекторий, обменов, кривых ``matching_pairs`` и случайного уровня
   для всех экранов (1–6) с нашим движком (``src/engine_fast.py``, ``src/variants.py``,
   ``src/aggregation.py``).
3. Совпадение всех сводных цифр экранов 1–7 со всеми шестью JSON-файлами
   (``stage4_baseline.json``, ``stage5_mobility.json``, ``stage5_bursts.json``,
   ``stage5_duplicates.json``, ``stage5_disorder.json``, ``authors_code_run.json``).
4. Полное совпадение структуры словаря EN и RU в ``web/i18n.js`` (включая карточки
   ``s7Cards``), наличие всех используемых ключей и валидность якорных ссылок
   в ``REPORT.md`` и ``REPORT.ru.md``.
5. Автономность стенда: отсутствие внешних сетевых ссылок и существование всех
   локальных файлов (работает двойным щелчком по ``web/index.html`` и на GitHub Pages).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from experiments.export_web_data import (
    SCREEN1_SPECS,
    SCREEN2_CONTROLS,
    SCREEN2_PAIRS,
    SCREEN3_BB5_SEED,
    SCREEN4_BURST_LIMITS,
    SCREEN4_BURST_SEED,
    SCREEN5_DUP_SEED,
    SCREEN6_DISORDER_SEED,
    SCREEN6_SB_HEAD_SWAPS,
    SCREEN6_SB_TAIL_SWAPS,
    build_web_payload,
)
from src.aggregation import Ruler, frame_counts, matching_pairs, random_level, trajectory
from src.cells import Rule
from src.engine_fast import run_seed_fast
from src.variants import (
    light_trajectory,
    run_seed_activity,
    run_seed_bursts,
    run_seed_directional,
    run_seed_variant,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WEB = ROOT / "web"
REPO_BLOB = "https://github.com/barrtmos/chimeric-sorting-check/blob/main/"


def _load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _load_web_data_js() -> dict:
    path = WEB / "data.js"
    assert path.is_file(), "не найден web/data.js"
    raw = path.read_text(encoding="utf-8")
    prefix = "window.CHIMERIC_DATA = "
    idx = raw.index(prefix) + len(prefix)
    body = raw[idx:].strip()
    assert body.endswith(";")
    return json.loads(body[:-1])


def _parse_i18n_js() -> dict:
    """Разобрать объектный литерал ``window.CHIMERIC_I18N = { ... };`` в Python dict."""
    raw = (WEB / "i18n.js").read_text(encoding="utf-8")
    lines = [line for line in raw.splitlines() if not line.lstrip().startswith("//")]
    text = "\n".join(lines)
    prefix = "window.CHIMERIC_I18N = "
    idx = text.index(prefix) + len(prefix)
    body = text[idx:].strip().rstrip(";")
    body = re.sub(r'(?m)^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', body)
    body = re.sub(r",(\s*[}\]])", r"\1", body)
    return json.loads(body)


def _flatten_keys(obj: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for k, v in obj.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out |= _flatten_keys(v, full)
        elif isinstance(v, list):
            for idx, item in enumerate(v):
                if isinstance(item, dict):
                    out |= _flatten_keys(item, f"{full}[{idx}]")
                else:
                    out.add(f"{full}[{idx}]")
        else:
            out.add(full)
    return out


def _get_nested(obj: dict, path: str):
    cur = obj
    for part in path.split("."):
        m = re.fullmatch(r"([^\[]+)\[(\d+)\]", part)
        if m:
            cur = cur[m.group(1)][int(m.group(2))]
        else:
            cur = cur[part]
    return cur


def _github_heading_anchors(md_path: Path) -> set[str]:
    anchors: set[str] = set()
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            text = line.lstrip("#").strip()
            slug = re.sub(r"[^\w\s-]", "", text.lower()).replace(" ", "-")
            anchors.add("#" + slug)
    return anchors


def _replay_and_check(pack: dict, *, check_sorted_vals: list[int] | None = None) -> tuple[list[int], list[int]]:
    vals = list(pack["init_values"])
    labs = list(pack["init_labels"])
    swaps = pack["swaps"]
    total = pack["swaps_total"]
    assert len(swaps) == 2 * total
    assert matching_pairs(labs) == pack["matching_pairs"][0]

    peak_step = pack["run_peak"]["step"]
    for step in range(total):
        a, b = swaps[2 * step], swaps[2 * step + 1]
        vals[a], vals[b] = vals[b], vals[a]
        labs[a], labs[b] = labs[b], labs[a]
        if step + 1 in (1, peak_step, total):
            assert matching_pairs(labs) == pack["matching_pairs"][step + 1]

    if check_sorted_vals is not None:
        assert vals == check_sorted_vals
    assert pack["run_peak"]["value"] == pytest.approx(max(pack["matching_pairs"]) / (pack["n"] - 1))
    return vals, labs


def _find_bootstrap(data: dict, **filters: str) -> dict:
    for item in data["bootstrap"]:
        if all(item.get(k) == v for k, v in filters.items()):
            return item["result"]
    raise KeyError(filters)


# ---------------------------------------------------------------------------
# 1. Детерминизм экспорта и совпадение web/data.js
# ---------------------------------------------------------------------------


def test_export_is_deterministic_and_matches_web_data_js() -> None:
    p1 = build_web_payload(RESULTS)
    p2 = build_web_payload(RESULTS)
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)

    disk = _load_web_data_js()
    assert disk["version"] == 2
    assert disk == p1


# ---------------------------------------------------------------------------
# 2. Экран 1: траектории, линейки и сверка с stage4_baseline.json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", SCREEN1_SPECS, ids=[s["id"] for s in SCREEN1_SPECS])
def test_screen1_runs_match_engine_and_rulers(spec: dict) -> None:
    data = _load_web_data_js()
    mix = data["screen1"]["mixes"][spec["id"]]

    n = sum(spec["counts"].values())
    res = run_seed_fast(spec["seed"], list(range(n)), spec["counts"], spec["rules"])
    traj = trajectory(res)
    mp, _ = frame_counts(traj)

    assert mix["n"] == n
    assert mix["seed"] == spec["seed"]
    assert mix["swaps_total"] == res.swaps
    assert mix["matching_pairs"] == mp.tolist()
    assert mix["random_level"] == pytest.approx(float(random_level(spec["counts"], Ruler.PAIRS)))

    _replay_and_check(mix, check_sorted_vals=list(range(n)))


def test_screen1_series_summary_matches_stage4_json() -> None:
    data = _load_web_data_js()
    s4 = _load_json("stage4_baseline.json")

    for cid, mix in data["screen1"]["mixes"].items():
        c = s4["compositions"][cid]
        pairs = c["aggregation"]["grids"]["main"]["pairs"]
        recolor = c["recolor"]["rulers"]["pairs"]["indicators"]["peak"]

        assert mix["series"]["runs"] == c["sorting"]["runs"]
        assert mix["series"]["peak"] == pytest.approx(pairs["peaks"]["peak"])
        assert mix["series"]["peak_percent"] == pairs["peaks"]["peak_percent"]
        assert mix["series"]["mean_curve_101"] == [round(float(x), 4) for x in pairs["mean_curve"]]
        assert mix["series"]["recolor_exceeded"] == int(
            round(recolor["share_not_below"] * recolor["valid"])
        )
        assert mix["series"]["recolor_repeats"] == recolor["valid"]


# ---------------------------------------------------------------------------
# 3. Экран 2: контроли на том же seed и бутстреп против stage4_baseline.json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", SCREEN2_CONTROLS, ids=[s["id"] for s in SCREEN2_CONTROLS])
def test_screen2_controls_match_engine_and_same_seed_start(spec: dict) -> None:
    data = _load_web_data_js()
    ctrl = data["screen2"]["controls"][spec["id"]]

    n = sum(spec["counts"].values())
    res = run_seed_fast(spec["seed"], list(range(n)), spec["counts"], spec["rules"])
    traj = trajectory(res)
    mp, _ = frame_counts(traj)

    assert ctrl["swaps_total"] == res.swaps
    assert ctrl["matching_pairs"] == mp.tolist()
    _replay_and_check(ctrl, check_sorted_vals=list(range(n)))

    # Контроль стартует с той же раскладки высот и цветов, что и парная смесь (seed=16).
    paired_mix_id = "I+S" if spec["id"] == "I|I" else "B+S"
    paired_mix = data["screen1"]["mixes"][paired_mix_id]
    assert ctrl["init_values"] == paired_mix["init_values"]
    assert ctrl["init_labels"] == paired_mix["init_labels"]


def test_screen2_pairs_and_bootstrap_match_stage4_json() -> None:
    data = _load_web_data_js()
    s4 = _load_json("stage4_baseline.json")

    assert len(data["screen2"]["pairs"]) == len(SCREEN2_PAIRS)
    for pair_obj, (mix_id, ctrl_id) in zip(data["screen2"]["pairs"], SCREEN2_PAIRS):
        assert pair_obj["mix_id"] == mix_id
        assert pair_obj["control_id"] == ctrl_id
        boot = _find_bootstrap(s4, experiment=mix_id, control=ctrl_id, grid="main", ruler="pairs")
        diff_peak = boot["diff"]["peak"]
        assert pair_obj["bootstrap_diff_peak"] == pytest.approx(diff_peak["estimate"])
        assert pair_obj["bootstrap_ci_low"] == pytest.approx(diff_peak["low"])
        assert pair_obj["bootstrap_ci_high"] == pytest.approx(diff_peak["high"])


# ---------------------------------------------------------------------------
# 4. Экран 3: подвижность (B|B@5%) и зоны (stage5_mobility.json)
# ---------------------------------------------------------------------------


def test_screen3_mobility_matches_engine_and_stage5_mobility_json() -> None:
    data = _load_web_data_js()
    s3 = data["screen3"]
    s7 = _load_json("stage5_mobility.json")

    counts = {0: 50, 1: 50}
    rules = {0: Rule.BUBBLE, 1: Rule.BUBBLE}
    ar = run_seed_activity(SCREEN3_BB5_SEED, list(range(100)), counts, rules, {0: 100, 1: 5})
    traj = trajectory(ar.result)
    mp, _ = frame_counts(traj)

    bb5 = s3["bb5_run"]
    assert bb5["seed"] == SCREEN3_BB5_SEED
    assert bb5["swaps_total"] == ar.result.swaps
    assert bb5["matching_pairs"] == mp.tolist()
    _replay_and_check(bb5, check_sorted_vals=list(range(100)))

    is_xray = s7["setups"]["I+S"]["xray"]["strata"]
    bs_xray = s7["setups"]["B+S"]["xray"]["strata"]
    assert s3["is_zones_explained"] == pytest.approx(
        is_xray["partitions"]["zones"][str(is_xray["peak_percent"])]["explained_share"]
    )
    assert s3["bs_zones_explained"] == pytest.approx(
        bs_xray["partitions"]["zones"][str(bs_xray["peak_percent"])]["explained_share"]
    )
    assert s3["bb5_series_peak"] == pytest.approx(
        s7["setups"]["B|B@5"]["aggregation"]["pairs"]["peaks"]["peak"]
    )
    boot_bb5 = _find_bootstrap(s7, experiment="B|B@5", control="B|B@100", ruler="pairs")
    assert s3["bb5_boot_diff"] == pytest.approx(boot_bb5["diff"]["peak"]["estimate"])


# ---------------------------------------------------------------------------
# 5. Экран 4: заходы (stage5_bursts.json) и код авторов (authors_code_run.json)
# ---------------------------------------------------------------------------


def test_screen4_bursts_and_authors_code_match_engine_and_json() -> None:
    data = _load_web_data_js()
    s4 = data["screen4"]
    s8 = _load_json("stage5_bursts.json")
    s12 = _load_json("authors_code_run.json")

    bs_counts = {0: 50, 1: 50}
    bs_rules = {0: Rule.BUBBLE, 1: Rule.SELECTION}

    run_peaks: list[float] = []
    for key, bl in SCREEN4_BURST_LIMITS:
        pack = s4["bursts"][key]
        br = run_seed_bursts(SCREEN4_BURST_SEED, list(range(100)), bs_counts, bs_rules, bl)
        traj = trajectory(br.result)
        mp, _ = frame_counts(traj)

        assert pack["swaps_total"] == br.result.swaps
        assert pack["matching_pairs"] == mp.tolist()
        _replay_and_check(pack, check_sorted_vals=list(range(100)))
        run_peaks.append(pack["run_peak"]["value"])

        s8_bs = s8["setups"][f"B+S@{key}"]
        s8_ss = s8["setups"][f"S|S@{key}"]
        assert pack["series_pairs_peak"] == pytest.approx(
            s8_bs["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"]
        )
        assert pack["series_authors_peak"] == pytest.approx(
            s8_bs["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
        )
        assert pack["ss_swaps_mean"] == pytest.approx(s8_ss["sorting"]["swaps"]["mean"])

    # Показательный прогон выбран по правилу, а не под эффект: минимальная сумма отклонений
    # личного пика от медианы по всем длинам захода.
    import statistics
    per_run = {
        key: {r["seed"]: r["frame_max_pairs"] for r in s8["setups"][f"B+S@{key}"]["per_run"]}
        for key, _ in SCREEN4_BURST_LIMITS
    }
    medians = {key: statistics.median(v.values()) for key, v in per_run.items()}
    best = min(
        per_run["1"],
        key=lambda s: (sum(abs(per_run[k][s] - medians[k]) for k in per_run), s),
    )
    assert SCREEN4_BURST_SEED == best
    assert run_peaks == pytest.approx([per_run[k][SCREEN4_BURST_SEED] for k, _ in SCREEN4_BURST_LIMITS])

    ac = s4["authors_code"]
    main_c = s12["series"]["main_0.005"]["compositions"]
    seq_c = s12["series"]["seq_0.005"]["compositions"]
    assert ac["ss_swaps_parallel"] == pytest.approx(main_c["S|S"]["swaps"]["mean"])
    assert ac["ss_swaps_sequential"] == pytest.approx(seq_c["S|S"]["swaps"]["mean"])
    assert ac["bs_bubble_swaps_parallel"] == pytest.approx(
        main_c["B+S"]["thread_bursts"]["consecutive_swap_bursts"]["by_type"]["Bubble"]["mean"]
    )
    assert ac["bs_bubble_swaps_sequential"] == pytest.approx(
        seq_c["B+S"]["thread_bursts"]["consecutive_swap_bursts"]["by_type"]["Bubble"]["mean"]
    )
    assert ac["bs_b2_parallel"] == pytest.approx(main_c["B+S"]["authors_peaks"]["mean_frame_max"])


# ---------------------------------------------------------------------------
# 6. Экран 5: повторы значений 10×10 (stage5_duplicates.json)
# ---------------------------------------------------------------------------


def test_screen5_duplicates_match_engine_and_stage5_duplicates_json() -> None:
    data = _load_web_data_js()
    s5 = data["screen5"]
    s9 = _load_json("stage5_duplicates.json")

    dup_vals = [v for v in range(10) for _ in range(10)]
    bs_counts = {0: 50, 1: 50}
    bs_rules = {0: Rule.BUBBLE, 1: Rule.SELECTION}

    for mode, tb_seed, setup_key in (
        ("equality", None, "A:B+S@1"),
        ("tie_break", 10_000 + SCREEN5_DUP_SEED, "C2:B+S@1"),
    ):
        pack = s5["modes"][mode]
        vr = run_seed_variant(SCREEN5_DUP_SEED, dup_vals, bs_counts, bs_rules, tie_break_seed=tb_seed)
        traj = light_trajectory(vr)
        mp, _ = frame_counts(traj)

        assert pack["swaps_total"] == vr.result.swaps
        assert pack["matching_pairs"] == mp.tolist()
        _replay_and_check(pack, check_sorted_vals=dup_vals)

        s9_item = s9["setups"][setup_key]
        assert pack["series_final_pairs"] == pytest.approx(
            s9_item["aggregation"]["grids"]["main"]["pairs"]["final"]
        )
        assert pack["series_final_authors"] == pytest.approx(
            s9_item["aggregation"]["grids"]["authors"]["authors"]["final"]
        )
        prof = s9_item["finish"]["final"]["position_profile"]["1"]["shares"]
        assert pack["selection_left_share"] == pytest.approx(prof[0])
        assert pack["selection_right_share"] == pytest.approx(prof[-1])

    assert s5["modes"]["tie_break"]["init_values"] == s5["modes"]["equality"]["init_values"]
    assert s5["modes"]["tie_break"]["init_labels"] == s5["modes"]["equality"]["init_labels"]
    assert s5["c1_sorted_runs"] == 0
    assert s5["c1_total_runs"] == 600


# ---------------------------------------------------------------------------
# 7. Экран 6: встречные цели (stage5_disorder.json)
# ---------------------------------------------------------------------------


def test_screen6_opposing_goals_match_engine_and_stage5_disorder_json() -> None:
    data = _load_web_data_js()
    s6 = data["screen6"]
    s10 = _load_json("stage5_disorder.json")

    r_is = run_seed_directional(
        SCREEN6_DISORDER_SEED,
        list(range(100)),
        {0: 50, 1: 50},
        {0: Rule.INSERTION, 1: Rule.SELECTION},
        reverse={0: False, 1: True},
        max_swaps=15_000,
    )
    t_is = light_trajectory(r_is)
    mp_is, _ = frame_counts(t_is)

    fr = s6["frozen_run"]
    assert fr["stop_reason"] == "frozen"
    assert fr["swaps_total"] == r_is.result.swaps
    assert fr["matching_pairs"] == mp_is.tolist()
    _replay_and_check(fr)

    r_sb = run_seed_directional(
        SCREEN6_DISORDER_SEED,
        list(range(100)),
        {0: 50, 1: 50},
        {0: Rule.SELECTION, 1: Rule.BUBBLE},
        reverse={0: False, 1: True},
        max_swaps=15_000,
    )
    t_sb = light_trajectory(r_sb)
    mp_sb, _ = frame_counts(t_sb)

    osc = s6["oscillating_run"]
    assert osc["stop_reason"] == "swap_limit"
    assert osc["swaps_total_full"] == r_sb.result.swaps == 15_000
    assert osc["head"]["swaps_count"] == SCREEN6_SB_HEAD_SWAPS
    assert osc["head"]["matching_pairs"] == mp_sb[: SCREEN6_SB_HEAD_SWAPS + 1].tolist()
    assert osc["tail"]["start_step"] == 15_000 - SCREEN6_SB_TAIL_SWAPS
    assert osc["tail"]["swaps_count"] == SCREEN6_SB_TAIL_SWAPS
    assert osc["tail"]["matching_pairs"] == mp_sb[15_000 - SCREEN6_SB_TAIL_SWAPS :].tolist()

    # Проверяем, что оба среза (head и tail) корректно прокручиваются по своим обменам.
    for slice_pack in (osc["head"], osc["tail"]):
        vals = list(slice_pack["init_values"])
        labs = list(slice_pack["init_labels"])
        swaps = slice_pack["swaps"]
        assert len(swaps) == 2 * slice_pack["swaps_count"]
        assert matching_pairs(labs) == slice_pack["matching_pairs"][0]
        for step in range(slice_pack["swaps_count"]):
            a, b = swaps[2 * step], swaps[2 * step + 1]
            vals[a], vals[b] = vals[b], vals[a]
            labs[a], labs[b] = labs[b], labs[a]
        assert matching_pairs(labs) == slice_pack["matching_pairs"][-1]

    s10_is = s10["setups"]["A:I↑+S↓@1"]
    s10_sb = s10["setups"]["A:S↑+B↓@1"]
    s10_sb50 = s10["setups"]["B:S↑+B↓@1"]
    assert fr["series_frozen_share"] == pytest.approx(s10_is["stop"]["shares"]["frozen"])
    assert fr["series_swaps_mean"] == pytest.approx(s10_is["stop"]["swaps"]["mean"])
    assert osc["series_limit_share"] == pytest.approx(s10_sb["stop"]["shares"]["swap_limit"])
    assert osc["series_limit_50k_share"] == pytest.approx(s10_sb50["stop"]["shares"]["swap_limit"])
    assert osc["series_moving_mean"] == pytest.approx(s10_sb["stop"]["activity_mean"]["moving"])


# ---------------------------------------------------------------------------
# 8. Экран 7: сводные цифры вердиктов против всех JSON
# ---------------------------------------------------------------------------


def test_screen7_summary_numbers_match_all_jsons() -> None:
    data = _load_web_data_js()
    d7 = data["screen7"]

    s4 = _load_json("stage4_baseline.json")
    s7 = _load_json("stage5_mobility.json")
    s8 = _load_json("stage5_bursts.json")
    s9 = _load_json("stage5_duplicates.json")
    s10 = _load_json("stage5_disorder.json")
    s12 = _load_json("authors_code_run.json")

    is_xray = s7["setups"]["I+S"]["xray"]["strata"]
    assert d7["sorted_total_runs"] == 5000
    assert d7["ss_authors_seq"] == pytest.approx(s12["series"]["seq_0.005"]["compositions"]["S|S"]["swaps"]["mean"])
    assert d7["ss_authors_parallel"] == pytest.approx(s12["series"]["main_0.005"]["compositions"]["S|S"]["swaps"]["mean"])
    assert d7["ss_paper"] == pytest.approx(s8["config"]["paper"]["swaps"]["S|S"])
    assert d7["is_zones_explained"] == pytest.approx(
        is_xray["partitions"]["zones"][str(is_xray["peak_percent"])]["explained_share"]
    )
    assert d7["bb5_peak"] == pytest.approx(s7["setups"]["B|B@5"]["aggregation"]["pairs"]["peaks"]["peak"])
    assert d7["dup_eq_final"] == pytest.approx(s9["setups"]["A:B+S@1"]["aggregation"]["grids"]["main"]["pairs"]["final"])
    assert d7["dup_tb_final"] == pytest.approx(s9["setups"]["C2:B+S@1"]["aggregation"]["grids"]["main"]["pairs"]["final"])
    assert d7["is_frozen_share"] == pytest.approx(s10["setups"]["A:I↑+S↓@1"]["stop"]["shares"]["frozen"])
    assert d7["sb_limit_share"] == pytest.approx(s10["setups"]["A:S↑+B↓@1"]["stop"]["shares"]["swap_limit"])
    assert d7["triple_peak_main"] == pytest.approx(
        s4["compositions"]["B+I+S"]["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"]
    )
    assert d7["triple_peak_burst_auth"] == pytest.approx(
        s8["setups"]["B+I+S@inf"]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
    )
    assert d7["triple_paper"] == pytest.approx(s8["config"]["paper"]["peaks"]["B+I+S"][0])


# ---------------------------------------------------------------------------
# 9. Словарь EN / RU, карточки вердиктов и валидность якорных ссылок
# ---------------------------------------------------------------------------


def test_i18n_en_and_ru_keys_match_and_anchors_exist_in_reports() -> None:
    i18n = _parse_i18n_js()
    assert set(i18n.keys()) == {"en", "ru"}

    en_keys = _flatten_keys(i18n["en"])
    ru_keys = _flatten_keys(i18n["ru"])
    assert en_keys == ru_keys, f"расхождение ключей: en-ru={en_keys - ru_keys}, ru-en={ru_keys - en_keys}"

    for lang in ("en", "ru"):
        for key in en_keys:
            val = _get_nested(i18n[lang], key)
            assert isinstance(val, str) and val.strip(), (lang, key)

    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    used_html = set(re.findall(r'data-i18n="([^"]+)"', html))
    used_js = set(re.findall(r'\bt\("([^"]+)"', js))
    missing = (used_html | used_js) - set(i18n["en"].keys())
    assert not missing, f"отсутствуют ключи словаря: {missing}"

    # Карточки экрана 7: валидные statusKey и существующие якоря в REPORT.md и REPORT.ru.md.
    anchors_en = _github_heading_anchors(ROOT / "REPORT.md")
    anchors_ru = _github_heading_anchors(ROOT / "REPORT.ru.md")
    for lang in ("en", "ru"):
        cards = i18n[lang]["s7Cards"]
        assert len(cards) == 5
        for card in cards:
            assert card["statusKey"] in i18n[lang], (lang, card["statusKey"])
            assert card["anchorEn"] in anchors_en, f"битый якорь EN: {card['anchorEn']}"
            assert card["anchorRu"] in anchors_ru, f"битый якорь RU: {card['anchorRu']}"


# ---------------------------------------------------------------------------
# 10. Автономность (без сети и без сервера) и локальные файлы
# ---------------------------------------------------------------------------


def test_web_is_offline_self_contained_and_links_exist() -> None:
    for fname in ("index.html", "styles.css", "i18n.js", "app.js", "data.js"):
        path = WEB / fname
        assert path.is_file(), path
        text = path.read_text(encoding="utf-8")
        # Сеть стенду не нужна: внешние адреса допустимы только как обычные ссылки
        # на файлы этого же репозитория на GitHub (отчёт), и эти файлы должны существовать.
        for url in re.findall(r"https?://[^\s\"'<>)]+", text):
            assert url.startswith(REPO_BLOB), f"внешняя ссылка в {fname}: {url}"
            assert (ROOT / url[len(REPO_BLOB):].split("#", 1)[0]).is_file(), url
        assert not re.search(r'<(?:script|link|img)[^>]+(?:src|href)="https?://', text), fname

    html = (WEB / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="([^"#][^"]*)"', html):
        if ref.startswith(REPO_BLOB):
            continue
        file_part = ref.split("#", 1)[0]
        resolved = (WEB / file_part).resolve()
        assert resolved.exists(), f"битая ссылка в web/index.html: {ref!r}"

    i18n = _parse_i18n_js()
    for lang, name in (("en", "REPORT.md"), ("ru", "REPORT.ru.md")):
        assert i18n[lang]["reportHref"] == REPO_BLOB + name, lang
