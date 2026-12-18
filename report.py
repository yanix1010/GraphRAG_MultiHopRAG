import csv
import textwrap
import sqlite3
from contextlib import closing

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

from benchmark import metrics
from followup_report import LABELS, frontier, reference
from prepare import OUT, ROOT, datasets, load_json
from retrieval import canonical

INK = "#133047"
MUTED = "#456176"
TEAL = "#007d78"
PAPER = "#ffffff"
LINE = "#dbe6eb"
REPORT = ROOT / "output" / "pdf"


def pct(value):
    return f"{100 * value:.1f}%".replace(".", ",")


def n(value):
    return f"{value:,}".replace(",", " ")


def text(fig, x, y, value, size=11, color=INK, bold=False, **kwargs):
    fig.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
             va="top", **kwargs)


def paragraph(fig, y, value, width=77, x=.085, size=10.4):
    wrapped = textwrap.fill(value, width)
    text(fig, x, y, wrapped, size, MUTED, linespacing=1.5)


def page(number, topic, title, lead):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAPER)
    fig.add_artist(plt.Rectangle((.085, .943), .035, .006, color=TEAL,
                                 transform=fig.transFigure, clip_on=False))
    text(fig, .13, .952, f"MULTIHOP-RAG  /  {topic.upper()}", 9, TEAL, bold=True)
    text(fig, .085, .91, title, 26, bold=True)
    paragraph(fig, .862, lead)
    fig.add_artist(plt.Line2D([.086, .914], [.061, .061], color=LINE, transform=fig.transFigure))
    text(fig, .086, .047, "Практическая работа · GraphRAG", 8.5, MUTED)
    text(fig, .914, .047, f"{number} / 5", 8.5, MUTED, ha="right")
    return fig


def table(fig, y, rows, columns, spacing=.037, size=9.4):
    for i, row in enumerate(rows):
        current = y - i * spacing
        if i % 2 == 0:
            fig.add_artist(plt.Rectangle((.082, current - spacing + .007), .833, spacing,
                                         color="#eaf1f5", transform=fig.transFigure))
        for col, value in zip(columns, row):
            text(fig, col, current, str(value), size, TEAL if i == 0 else INK, i == 0)


def pareto_chart(ax, points, selected, metric):
    ax.set_facecolor("white")
    curve = frontier(points, metric)
    ax.scatter([row["mean_tokens"] for row in points], [row[metric] for row in points],
               s=10, color="#a2b3c2", alpha=.55, label="Проверенные режимы")
    ax.plot([row["mean_tokens"] for row in curve], [row[metric] for row in curve],
            color="#385675", linestyle=":", linewidth=1.6, marker=".", label="Фронт Парето")
    ax.scatter(selected["mean_tokens"], selected[metric], marker="D", s=63, color=TEAL,
               edgecolor=INK, linewidths=.7, zorder=5, label="Основной режим")
    ax.annotate(f"{selected['mean_tokens']:.0f} · {100 * selected[metric]:.2f}%",
                (selected["mean_tokens"], selected[metric]), xytext=(8, -16),
                textcoords="offset points", color=TEAL, fontsize=8)
    ax.set_xlabel("Средние токены WordPiece", fontsize=9, color=INK)
    ax.set_title("Recall статей" if metric == "recall" else "Recall точных цитат",
                 fontsize=11, color=INK, fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(color=LINE, linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)


def pareto_legend(fig, ax, y):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.5, y),
               ncol=3, fontsize=8, frameon=False)


def results_by_type():
    _, queries = datasets()
    with (OUT / "followup" / "predictions.csv").open(encoding="utf-8") as file:
        rows = {int(row["id"]): row for row in csv.DictReader(file)}
    gold = {i: set(map(int, row["gold"].split())) for i, row in rows.items()}
    table_rows = [("Тип вопроса", "n", "Гибрид R@10", "GraphRAG R@10")]
    for kind in ("inference_query", "comparison_query", "temporal_query"):
        ids = [i for i in rows if queries[i]["question_type"] == kind]
        scores = [
            metrics({i: list(map(int, rows[i][method].split())) for i in ids}, gold, ids)["recall"]
            for method in ("learned_flat", "learned_graph")
        ]
        table_rows.append((kind, len(ids), *(f"{100 * score:.2f}%".replace(".", ",") for score in scores)))
    return table_rows


def strengths(results, followup, selected, old):
    vector = next(r for r in results["metrics"] if r["k"] == 10
                  and r["type"] == "all_answerable" and r["method"] == "vector")
    all_at_10 = [("Векторный RAG", vector)] + [
        (LABELS[r["method"]], r) for r in followup["ranking"] if r["k"] == 10
    ]
    graph = all_at_10[-1][1]
    delta = followup["against_learned_flat"]
    lo, hi = delta["ci95"]
    savings = 1 - selected["mean_tokens"] / old["mean_tokens"]
    fig = page(3, "Результаты", "Результаты поиска",
               "Поиск доказательств в 609 новостных статьях. Новый GraphRAG сравнивается "
               "с векторным поиском и с обученным гибридом на одном сплите.")
    for x, stat, label in ((.085, f"{100 * graph['recall']:.2f}%".replace(".", ","), "Recall@10 · новый GraphRAG"),
                           (.375, f"{selected['mean_tokens']:.0f}", "Средние токены · лимит 450"),
                           (.665, "−" + pct(savings), "Токены к прежнему GraphRAG")):
        text(fig, x, .776, stat, 25, TEAL, True)
        text(fig, x, .736, label, 8.4)
    rows = [("Метод", "Recall@10", "MRR@10", "Hit@10", "Все@10")]
    rows += [(name, f"{100 * row['recall']:.2f}%".replace(".", ","), f"{row['mrr']:.4f}",
              pct(row["hit"]), f"{100 * row['all_hit']:.2f}%".replace(".", ","))
             for name, row in all_at_10]
    table(fig, .668, rows, (.096, .438, .565, .683, .807), .038)
    text(fig, .085, .411, "Вклад графовых признаков", 15, bold=True)
    paragraph(fig, .372, f"Обе новые модели обучались на одних и тех же парах вопрос–статья. "
              f"Графовые признаки добавили {100 * delta['delta']:+.2f} п.п. Recall@10. "
              f"95%-й парный групповой bootstrap-интервал [{100 * lo:+.2f}; {100 * hi:+.2f}] п.п. "
              "Анализ повторяет прежде использованный контрольный сплит. Основной контекст содержит 94,19% статей и 42,63% точных цитат.")
    text(fig, .085, .267, "Определения метрик", 13, bold=True)
    paragraph(fig, .231, "Recall — средняя доля эталонных статей в топ-10. MRR учитывает позицию "
              "первой. Hit требует хотя бы одну статью, «Все» — полный набор. "
              "Метрики рассчитаны до упаковки промпта.", size=9.6)
    table(fig, .147, results_by_type(), (.096, .4, .535, .738), .0185, 8.6)
    return fig


def architecture(results):
    d, g = results["dataset"], results["graph"]
    fig = page(2, "Архитектура", "Архитектура решения",
               "Индекс графа строится локально по тексту и метаданным публикаций. Разметка вопросов "
               "подключается для настройки порогов и вычисления метрик.")
    y = .775
    for title, description in (
        ("Текст → фрагменты → кандидаты", f"{n(d['passages'])} перекрывающихся фрагментов. "
         "Векторный baseline использует косинусную близость MiniLM. Для новых моделей один пул "
         "кандидатов строится по векторам, BM25, издателю и дате."),
        ("Статья → сущность → статья", "SQLite хранит статьи, сущности, издателей, даты и рубрики. "
         "Регулярные выражения и эвристики выделяют упоминания в 2–70 статьях. Связи взвешены "
         "по IDF. Для графового шага оставлено до 20 соседей статьи."),
        ("Два ранжировщика", "Обе версии используют градиентный бустинг, MiniLM, BM25 и совпадения "
         "заголовков, издателей, дат и времени. Версия GraphRAG получает дополнительные признаки "
         "совпадений сущностей и их связей со стартовыми статьями."),
        ("Контрольный сплит и контекст", "На dev — 1 917 вопросов, на контроле — 639, включая 75 null. "
         "Совпадающие полные наборы эталонных URL сгруппированы. Короткий промпт сохраняет ID статьи, "
         "издателя и дату при необходимости. Выдержки ищутся по вопросу и его частям."),
    ):
        text(fig, .085, y, title, 13, bold=True)
        paragraph(fig, y - .034, description)
        y -= .116
    node_total, edge_total = sum(g["nodes"].values()), sum(g["edges"].values())
    text(fig, .085, .284, f"{n(node_total)} узлов  ·  {n(edge_total)} рёбер  ·  "
         f"{g['sqlite_bytes'] / 2**20:.1f} МиБ SQLite", 13.5, TEAL, True)
    paragraph(fig, .248, f"Индекс графа использовал 0 токенов LLM. Общая для методов индексация "
              f"MiniLM обработала {n(d['embedding_index_tokens'])} входных WordPiece-токенов. "
              f"Ограничение до 20 соседей сократило число направленных переходов с "
              f"{n(g['neighbors_unpruned'])} до {n(g['neighbors_pruned'])}.")
    paragraph(fig, .145, "Совместное упоминание означает, что сущности встретились в одном "
              "предложении. Таблицы node, edge, article и passage хранят связи, а также ссылки "
              "на подтверждающие фрагменты там, где они есть.")
    return fig


def cost(points, selected, stages):
    fig = page(4, "Оптимизация", "Оптимизация контекста",
               "Точки показывают проверенные способы собрать контекст. Для каждого показателя "
               "построен свой фронт по среднему числу токенов.")
    left = fig.add_axes((.12, .49, .35, .29))
    right = fig.add_axes((.55, .49, .35, .29))
    pareto_chart(left, points, selected, "recall")
    pareto_chart(right, points, selected, "exact_fact_recall")
    pareto_legend(fig, left, .423)
    rows = [("Режим", "Среднее", "Статьи", "Цитаты")]
    for name, row in stages:
        rows.append((name, f"{row['mean_tokens']:.1f}".replace(".", ","),
                     f"{100 * row['recall']:.2f}%".replace(".", ","),
                     f"{100 * row['exact_fact_recall']:.2f}%".replace(".", ",")))
    table(fig, .37, rows, (.096, .562, .70, .815), .031, 9.0)
    paragraph(fig, .174, f"Основной режим ищет выдержки по частям вопроса и по вопросу целиком. "
              f"Все 639 промптов уложились в лимит 450 WordPiece, максимум {selected['max_tokens']}. "
              "Цитаты оцениваются по буквальному совпадению после нормализации. Среднее по токенам "
              "включает null-вопросы. Ранний отказ выключен в этом сравнении.", size=9.0)
    return fig


def introduction():
    fig = page(1, "Постановка задачи", "GraphRAG на MultiHop-RAG",
               "Технический отчёт по исследованию методов поиска доказательств в новостных публикациях.")
    sections = [
        ("1. Цель работы", "Исследовать влияние графовых признаков на полноту поиска доказательств для многошаговых вопросов и сократить объём контекста, передаваемого генеративной модели."),
        ("2. Данные", "Корпус содержит 609 новостных статей. Из 2 556 вопросов 1 917 отведены на разработку и 639 на контроль. Контроль включает 204 inference, 214 comparison, 146 temporal и 75 null-вопросов."),
        ("3. Методика сравнения", "Сравниваются векторный baseline, гибрид MiniLM и BM25 и модель с дополнительными графовыми признаками. Обученные модели используют одинаковые пары вопрос–статья и пул кандидатов. Совпадающие полные наборы эталонных URL группируются при разделении данных."),
        ("4. Критерии оценки", "Recall@10, MRR@10 и Hit@10 рассчитываются до упаковки на 564 вопросах с эталонными статьями. Покрытие статей и точных цитат измеряется также после упаковки. Средний размер промпта учитывает все 639 вопросов; установлен лимит 450 WordPiece."),
    ]
    for y, (heading, body) in zip((.775, .625, .465, .285), sections):
        text(fig, .085, y, heading, 14, bold=True)
        paragraph(fig, y-.04, body)
    return fig


def conclusion(results, availability, example):
    gate = results["gate"]["test"]
    usage = example["provider_usage"]
    fig = page(5, "Обсуждение", "Обсуждение и выводы",
               "Оценка отказа от ответа, пример генерации и ограничения экспериментальной методики.")
    sections = [
        ("Обработка вопросов без ответа", f"В отдельном эксперименте ранний отказ выявил {gate['true_null']} из 75 null-вопросов. При этом {gate['false_rejection']} вопросов с ответом были ошибочно отклонены. Отказ исключает вызов генеративной модели, но снижает полноту обслуживания ответимых запросов."),
        ("Пример генерации", f"В вопросе о Steam Deck OLED источники Polygon и Engadget подтверждают дату начала продаж 16 ноября 2023 года. Сохранённый вызов API использовал {usage['prompt_tokens']} входных и {usage['completion_tokens']} выходных токенов. Поиск даты продаж исследован отдельно: он изменил {availability['changed']} промпта."),
        ("Ограничения", "Эвристическое извлечение упоминаний не гарантирует точного распознавания сущностей и смысловых отношений. Контрольный сплит использовался повторно при развитии решения. WordPiece не эквивалентен токенизации API. Качество генерации на всём наборе не оценивалось."),
        ("Заключение", "Графовые признаки повысили Recall@10 относительно обученного гибрида без графа. Отбор выдержек по частям вопроса и компактная упаковка позволили сократить контекст при сохранении высокого покрытия статей. Полученные результаты характеризуют поиск доказательств, а не точность конечных ответов."),
    ]
    for y, (heading, body) in zip((.775, .62, .46, .30), sections):
        text(fig, .085, y, heading, 13, bold=True)
        paragraph(fig, y-.035, body, size=9.8)
    text(fig, .085, .145, "Источники", 11, bold=True)
    for y, label, url in (
        (.118, "MultiHop-RAG: датасет", "https://huggingface.co/datasets/yixuantt/MultiHopRAG"),
        (.097, "Tang & Yang: MultiHop-RAG (arXiv:2401.15391)", "https://arxiv.org/abs/2401.15391"),
        (.076, "Модель all-MiniLM-L6-v2", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
    ):
        text(fig, .085, y, label, 8.5, TEAL, url=url)
    return fig


def graph_figure(destination, demo_id):
    _, queries = datasets()
    query = " " + canonical(queries[demo_id]["query"]) + " "
    with closing(sqlite3.connect(OUT / "knowledge_graph.sqlite")) as db:
        options = db.execute("""
            SELECT e.dst, n.label
            FROM edge e JOIN node n ON n.id=e.dst
            JOIN article a ON e.src='article:' || a.id
            WHERE e.type='mentions' AND length(n.label) >= 8 AND n.label LIKE '% %'
                AND e.passage IS NOT NULL
            GROUP BY e.dst, n.label HAVING COUNT(DISTINCT a.source) >= 3
            ORDER BY length(n.label) DESC, AVG(e.weight) DESC, e.dst
        """).fetchall()
        key, label = next((option for option in options if f" {canonical(option[1])} " in query),
                          options[0])
        articles = db.execute("""
            WITH ranked AS (
                SELECT a.id, a.title, a.source, substr(a.published_at, 1, 10) AS day, e.passage,
                    e.weight, ROW_NUMBER() OVER (PARTITION BY a.source ORDER BY e.weight DESC, a.id) AS r
                FROM edge e JOIN article a ON e.src='article:' || a.id
                WHERE e.type='mentions' AND e.dst=? AND e.passage IS NOT NULL
            )
            SELECT id, title, source, day, passage FROM ranked WHERE r=1
            ORDER BY weight DESC, id LIMIT 3
        """, (key,)).fetchall()
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=PAPER)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.5, .99, "Фрагмент графа знаний", ha="center", va="top", fontsize=18,
            fontweight="bold", color=INK)
    ax.text(.5, .61, label, ha="center", va="center", color="white", fontsize=13,
            fontweight="bold", bbox={"boxstyle": "round,pad=.65", "fc": TEAL, "ec": TEAL}, zorder=5)
    for x, (article, title, source, date, passage) in zip((.15, .5, .85), articles):
        ax.annotate("", xy=(.5, .57), xytext=(x, .36), arrowprops={
            "arrowstyle": "->", "color": "#6b8898", "lw": 1.4,
        })
        ax.text(x, .32, f"[{article}] {source} · {date}", ha="center", va="top",
                color=TEAL, fontsize=9.6, fontweight="bold")
        ax.text(x, .24, textwrap.fill(title, 31), ha="center", va="top", color=INK, fontsize=9)
        ax.text(x, .035, f"Упоминание во фрагменте № {passage}", ha="center", color=MUTED, fontsize=8.7)
    ax.text(.5, .79, "Рёбра mentions связывают статьи с общей сущностью",
            ha="center", fontsize=10, color=MUTED)
    fig.savefig(destination, dpi=165, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)


def main():
    results = load_json(OUT / "results.json")
    followup = load_json(OUT / "followup" / "ranking.json")
    grid = load_json(OUT / "followup" / "context.json")
    adaptive = load_json(OUT / "adaptive" / "results.json")
    bounded = load_json(OUT / "bounded" / "results.json")
    quotes = load_json(OUT / "quotes" / "results.json")
    compact = load_json(OUT / "compact_quotes" / "results.json")
    facets = load_json(OUT / "facets" / "results.json")
    availability = load_json(OUT / "facets" / "availability_results.json")
    example = load_json(OUT / "facets" / "api_availability_189_concise.json")
    old, selected = reference(grid, "original_graph"), facets["facet"]
    availability_point = {
        "mean_tokens": availability["mean_tokens"], "recall": availability["article_recall"],
        "exact_fact_recall": availability["exact_fact_recall"],
    }
    points = [*results["context"], *grid, *(row["test"] for row in adaptive.values()),
              *(row["test"] for row in bounded.values()), quotes["test"], compact["after"],
              selected, availability_point]
    stages = [
        ("Исходный GraphRAG", old),
        ("Адаптивный контекст", adaptive["adaptive_quotes"]["test"]),
        ("Полные предложения, компактный формат", compact["after"]),
        ("Основной режим · по частям вопроса", selected),
        ("Проба с поиском даты продаж", availability_point),
    ]
    REPORT.mkdir(parents=True, exist_ok=True)
    with PdfPages(REPORT / "GraphRAG_MultiHopRAG.pdf", metadata={"Title": "GraphRAG на MultiHop-RAG"}) as pdf:
        for fig in (introduction(), architecture(results), strengths(results, followup, selected, old),
                    cost(points, selected, stages), conclusion(results, availability, example)):
            pdf.savefig(fig)
            plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), facecolor=PAPER)
    for ax, metric in zip(axes, ("recall", "exact_fact_recall")):
        pareto_chart(ax, points, selected, metric)
    fig.subplots_adjust(left=.085, right=.97, bottom=.22, top=.80, wspace=.28)
    fig.suptitle("GraphRAG · качество контекста и расход токенов", y=.95,
                 fontsize=17, color=INK, fontweight="bold")
    pareto_legend(fig, axes[0], .093)
    fig.savefig(REPORT.parent / "pareto.png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    graph_figure(REPORT.parent / "knowledge_graph.png", results["demos"]["temporal_query"])


if __name__ == "__main__":
    main()
