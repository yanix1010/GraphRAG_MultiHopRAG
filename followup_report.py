import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from followup import FOLLOWUP
from prepare import ROOT, load_json

LABELS = {
    "original_flat": "Исходный гибрид",
    "original_graph": "Исходный GraphRAG",
    "learned_flat": "Новый гибрид",
    "learned_graph": "Новый GraphRAG",
}
COLORS = {
    "original_flat": "#536580", "original_graph": "#7868a9",
    "learned_flat": "#3366ae", "learned_graph": "#008477",
}
STYLES = {"standard": "Исходный формат", "brief": "Короткая инструкция", "lean": "Короткая шапка"}


def pct(value):
    return f"{100 * value:.2f}%".replace(".", ",")


def point_key(point):
    return point["method"], point["style"], point["budget"]


def reference(points, method):
    return next(p for p in points if point_key(p) == (method, "standard", 650))


def compact(points, old, require_facts=True):
    matches = [
        p for p in points
        if p["method"] == "learned_graph" and p["recall"] >= old["recall"]
        and (not require_facts or p["exact_fact_recall"] >= old["exact_fact_recall"])
    ]
    return min(matches, key=lambda p: p["mean_tokens"], default=None)


def frontier(points, metric):
    ordered = sorted(points, key=lambda p: (p["mean_tokens"], -p[metric]))
    best = -1
    front = []
    for point in ordered:
        if point[metric] > best:
            front.append(point)
            best = point[metric]
    return front


def make_chart(points, destination, selected):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), facecolor="#f5f8fa")
    for ax, metric, ylabel in zip(axes, ("recall", "exact_fact_recall"),
                                 ("Recall статей в промпте", "Recall точных цитат в промпте")):
        for method, name in LABELS.items():
            subset = [p for p in points if (p["method"] == method and
                      (method.startswith("learned") or p["style"] == "standard"))]
            curve = frontier(subset, metric)
            ax.plot([p["mean_tokens"] for p in curve], [p[metric] for p in curve],
                    marker="o", markersize=3.5, color=COLORS[method], label=name)
        global_front = frontier(points, metric)
        ax.plot([p["mean_tokens"] for p in global_front], [p[metric] for p in global_front],
                color="#182c3f", linestyle=":", linewidth=1.6, label="Фронт всех точек")
        for point, marker in selected:
            if point:
                ax.scatter(point["mean_tokens"], point[metric], color=COLORS[point["method"]],
                           marker=marker, edgecolor="#172d3e", linewidths=.7, s=70, zorder=5)
        ax.set(xlabel="Средние токены промпта (WordPiece)", ylabel=ylabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#dce5eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("GraphRAG · Доработка поиска и упаковки контекста", y=.96, fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, .09, 1, .9))
    fig.savefig(destination, dpi=165, bbox_inches="tight")
    plt.close(fig)


def markdown(out, ranks, points):
    old_graph = reference(points, "original_graph")
    old_flat = reference(points, "original_flat")
    strict = compact(points, old_graph)
    recall_only = compact(points, old_graph, require_facts=False)
    ranking = [p for p in ranks["ranking"] if p["k"] == 10]
    delta = ranks["against_learned_flat"]
    low, high = delta["ci95"]
    lines = [
        "# GraphRAG после доработки",
        "",
        "Дополнительный эксперимент использует прежний корпус и прежнее разбиение на dev и контроль. "
        "Новые ранжировщики обучены только на dev. Поскольку исходные итоги на контроле уже были известны, "
        "это повторный анализ того же бенчмарка. Бюджетные точки ниже описывают измеренный "
        "фронт на этой выборке.",
        "",
        "## Поиск до ограничения токенов",
        "",
        "| Метод | Recall@10 | MRR@10 | Hit@10 | Все статьи@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in ranking:
        lines.append(f"| {LABELS[row['method']]} | {pct(row['recall'])} | {row['mrr']:.4f} | "
                     f"{pct(row['hit'])} | {pct(row['all_hit'])} |")
    lines += [
        "",
        f"При одинаковом пуле кандидатов и одинаковой модели новый GraphRAG изменил Recall@10 "
        f"на {100 * delta['delta']:+.2f} п.п. относительно нового гибрида. "
        f"95%-й парный групповой bootstrap-интервал [{100 * low:+.2f}; {100 * high:+.2f}] п.п.",
        "",
        "Обе версии используют MiniLM, BM25, совпадения заголовков, издателей, дат и времени, "
        "а также ранги кандидатов. GraphRAG получает дополнительные признаки совпадений "
        "именованных сущностей и их связей со стартовыми статьями. Оба ранжировщика обучены "
        "градиентным бустингом на одних и тех же парах вопрос–статья.",
        "",
        "## Стоимость промпта",
        "",
        "| Условие | Формат | Потолок | Среднее | Recall статей | Recall цитат |",
        "|---|---|---:|---:|---:|---:|",
    ]
    comparisons = [("Исходный гибрид", old_flat), ("Исходный GraphRAG", old_graph),
                   ("Новый GraphRAG, сохранить Recall статей", recall_only),
                   ("Новый GraphRAG, сохранить статьи и цитаты", strict)]
    for name, point in comparisons:
        if point:
            lines.append(f"| {name} | {STYLES[point['style']]} | {point['budget']} | "
                         f"{point['mean_tokens']:.1f} | {pct(point['recall'])} | "
                         f"{pct(point['exact_fact_recall'])} |")
        else:
            lines.append(f"| {name} | В проверенной сетке подходящего режима нет | — | — | — | — |")
    if strict:
        control = next(p for p in points if point_key(p) == (
            "learned_flat", strict["style"], strict["budget"],
        ))
        reduction = 1 - strict["mean_tokens"] / old_graph["mean_tokens"]
        lines += [
            "",
            f"В режиме с сохранением обоих видов Recall расход относительно исходного GraphRAG "
            f"изменился на {-100 * reduction:+.1f}%. При том же формате и потолке новый гибрид "
            f"получил {pct(control['recall'])} Recall статей, {pct(control['exact_fact_recall'])} "
            f"Recall цитат и в среднем {control['mean_tokens']:.1f} токена.",
        ]
    lines += [
        "",
        "Короткая инструкция сохраняет текст выдержек и метаданные. Короткая шапка дополнительно "
        "убирает заголовок, сохраняя идентификатор статьи, издателя, дату и текст выдержки. "
        "Полнота цитат измеряется буквальным совпадением с эталонной цитатой после нормализации. "
        "Во всех точках использована одна шкала WordPiece, включая инструкции и вопрос. "
        "Ранний отказ в этом сравнении выключен. Качество ответа и токены генерации отдельно не оценивались.",
        "Фронт охватывает варианты со сжатыми выдержками. В исходном эксперименте режим с полными "
        "фрагментами находил 40,85% точных цитат при средних 594 токенах и Recall статей 66,76%. "
        "Сохранение Recall цитат в таблице относится к прежнему сжатому режиму.",
        "",
        "![Расход токенов и покрытие](followup_pareto.png)",
        "",
        "[Ранжирование CSV](../artifacts/followup/ranking.csv) · "
        "[Сетка бюджетов CSV](../artifacts/followup/context.csv) · "
        "[Предсказания CSV](../artifacts/followup/predictions.csv)",
        "",
        "## Повторный запуск",
        "",
        "Для демонстрации нового поиска на отложенном вопросе используйте "
        "`python -B -X utf8 followup.py --example 189`. Флаг `--no-graph` запускает новый гибрид "
        "на том же вопросе и с тем же лимитом.",
        "",
        "```powershell",
        "python -B -X utf8 followup.py",
        "python -B -X utf8 followup_report.py",
        "```",
    ]
    out.mkdir(exist_ok=True)
    (out / "followup.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_chart(points, out / "followup_pareto.png", [(old_graph, "s"), (strict, "D")])


if __name__ == "__main__":
    markdown(ROOT / "output", load_json(FOLLOWUP / "ranking.json"), load_json(FOLLOWUP / "context.json"))
