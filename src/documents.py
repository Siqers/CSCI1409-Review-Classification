"""Сборка двухстраничного отчёта и пяти слайдов из сохранённых результатов."""

import json
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from .schema import ROOT, LANGUAGES, read_csv
from .evaluate import FINAL, RESULTS
from .metrics import LENGTH_VARIANT, MAIN, SEEDS

DOCS = ROOT / "docs"
notes = json.loads((DOCS / "analysis.json").read_text(encoding="utf8"))
scores_path = FINAL / "scores.json"
scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
summary = read_csv(FINAL / "summary.csv") if scores else []
errors = read_csv(FINAL / "errors.csv") if scores else []
lengths = read_csv(FINAL / "length_comparison.csv") if scores else []
examples_path = FINAL / "small_groups.csv"
examples = read_csv(examples_path) if scores and examples_path.exists() else []
complete = bool(scores)
analysed = sum(bool(e["cause"].strip() and e["explanation"].strip()) for e in errors)
INK = "#102d41"
TEAL = "#006f66"
GREY = "#456174"
ORANGE = "#ac4424"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def text(x, y, value, size=11, color=INK, bold=False, wrap=None):
    if wrap:
        value = textwrap.fill(value, width=wrap, break_long_words=False)
    plt.gcf().text(
        x,
        y,
        value,
        ha="left",
        va="top",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
        linespacing=1.32,
    )


def line(y, color="#cbd7dc"):
    f = plt.gcf()
    f.add_artist(Rectangle((0.072, y), 0.856, 0.0018, color=color, transform=f.transFigure, lw=0))


def page(number, heading, slide=False):
    f = plt.figure(figsize=(12, 6.75) if slide else (8.27, 11.69), facecolor="white")
    text(0.072, 0.95, "CSCI1409    /    OPTION C", 12 if slide else 9, TEAL, True)
    text(0.81, 0.95, f"{number:02}   /   {5 if slide else 2:02}", 12 if slide else 9, GREY)
    text(0.072, 0.87 if slide else 0.902, heading, 29 if slide else 21, INK, True)
    line(0.75 if slide else 0.85, TEAL)
    line(0.085)
    status = (
        "Сравнение моделей   •   Technodom"
        if complete
        else "ЧЕРНОВИК   /   Требуется проверка результатов и выводов"
    )
    text(0.072, 0.064, status, 11 if slide else 9, TEAL if complete else ORANGE, True)
    return f


def finish(pdf):
    pdf.savefig(plt.gcf())
    plt.close()


def note(lang):
    if notes[lang].strip():
        return notes[lang].strip()
    if not scores:
        return "Ожидается разбор после итоговой оценки."
    if lang == "negative":
        better, worse = sorted(lengths, key=lambda r: float(r["val_macro_f1"]), reverse=True)
        high, low = float(better["val_macro_f1"]), float(worse["val_macro_f1"])
        if high == low:
            return f"На validation обе длины дали macro-F1 {high:.3f}. Улучшения от смены лимита нет."
        return f"Лимит {worse['max_length']} дал {low:.3f} на validation против {high:.3f} у {better['max_length']}."
    group_errors = [row for row in errors if row["language"] == lang]
    if group_errors:
        example = group_errors[0]
        run, prediction = example["mistakes"].split(" | ")[0].split("=")
        return f"Ошибок по ID: {len(group_errors)}. {example['id']} ({run}): {example['label']} → {prediction}."
    sample = next((row for row in examples if row["language"] == lang), None)
    if sample:
        return f"{sample['id']}: верный прогноз {sample['prediction']} ({sample['model']})."
    if scores["lstm_42"][lang]["n"] == 0:
        return "В тесте отзывов на этом языке нет."
    return "В этой группе сохранённые прогнозы совпали с метками."


def group(model, lang="all", metric="macro_f1"):
    if not scores:
        return "—"
    row = next(r for r in summary if r["model"] == model and r["language"] == lang)
    if not row[metric + "_mean"]:
        return "только примеры"
    return f'{float(row[metric+"_mean"]):.3f} ± {float(row[metric+"_sd"]):.3f}'


def comparison():
    if not scores:
        return "Итоговая оценка ещё не проведена. Прочерк означает отсутствие результата."
    delta = float(summary[4]["macro_f1_mean"]) - float(summary[0]["macro_f1_mean"])
    return f"Разница средних macro-F1 (DistilBERT минус LSTM) равна {delta:+.3f}. Разброс по трём запускам не измеряет неопределённость из-за малого теста."


def report(pdf):
    page(1, "Классификация отзывов о товарах")
    text(
        0.072,
        0.817,
        "Какой подход точнее определяет тему отзыва на русском, казахском или на смеси языков?",
        14,
        TEAL,
        True,
        55,
    )
    for y, title, body in [
        (
            0.731,
            "Данные и правила разметки",
            f"{'Тест' if scores else 'Кандидаты в тест'} — 100 отзывов со ссылками на восемь страниц Technodom. Один отзыв получает один язык и одну категорию. Приоритет жалоб по порядку — неверный товар, качество, доставка или сервис. Далее идут положительная оценка и прочие сообщения. Отдельное заимствование само по себе не делает отзыв смешанным.",
        ),
        (
            0.566,
            "Как разделены примеры",
            "Для обучения подготовлено 450 синтетических строк из 150 фраз, для проверки — 45 других синтетических фраз. Варианты каждой фразы остаются вместе. Совпадения текстов проверяются после нормализации. В исходнике нет авторов. Синтетические тексты могут быть проще реальных.",
        ),
        (
            0.420,
            "Две модели и дополнительный опыт",
            "LSTM читает слова по порядку. Вектор слова и скрытое состояние имеют размер 96. Последнее состояние проходит через dropout 0,25 и линейный слой. DistilBERT делит текст на части слов и учитывает связи между ними через внимание. При дообучении обновляются все веса.",
        ),
        (
            0.252,
            "Обучение и выбор версии",
            "У моделей четыре выходные оценки. Перекрёстная энтропия штрафует за низкую вероятность верного ответа. AdamW обновляет веса по 16 примерам. LSTM обучается 5 эпох с шагом 0,003, DistilBERT — 2 с шагом 0,00003. Основной лимит 128 токенов, дополнительный 64. Эпоха выбирается по validation macro-F1.",
        ),
    ]:
        text(0.072, y, title, 12, TEAL, True)
        text(0.072, y - 0.031, body, 10.3, INK, False, 84)
    finish(pdf)
    page(2, "Сравнение и разбор ошибок")
    text(
        0.072,
        0.822,
        "Слева направо идут три запуска, среднее и выборочное стандартное отклонение.",
        9.5,
        GREY,
        False,
        87,
    )
    for x, label in zip(
        [0.072, 0.30, 0.40, 0.50, 0.60, 0.78],
        ["Macro-F1", *map(str, SEEDS), "Среднее ± SD", "Accuracy ± SD"],
    ):
        text(x, 0.774, label, 9, TEAL, True)
    for i, (model, name) in enumerate(zip([*MAIN, LENGTH_VARIANT], ["LSTM", "DistilBERT", "DistilBERT 64"])):
        y = 0.742 - 0.031 * i
        text(0.072, y, name, 9.5, INK, True)
        for x, s in zip([0.30, 0.40, 0.50], SEEDS):
            run = scores.get(f"{model}_{s}")
            text(x, y, f'{run["all"]["macro_f1"]:.3f}' if run else "—", 9.5)
        if model in MAIN:
            text(0.60, y, group(model), 9)
            text(0.78, y, group(model, metric="accuracy"), 9)
        else:
            text(0.60, y, "1 запуск", 9)
            text(0.78, y, f'{scores[f"{LENGTH_VARIANT}_{SEEDS[0]}"]["all"]["accuracy"]:.3f}' if scores else "—", 9)
    text(0.072, 0.642, comparison(), 9.6, GREY, False, 88)
    text(0.072, 0.577, f"Языковые группы и ошибки · ручной разбор {analysed}/{len(errors)}", 12, TEAL, True)
    for i, (lang, title) in enumerate(LANGUAGES.items()):
        n = scores["lstm_42"][lang]["n"] if scores else "—"
        y = 0.542 - 0.077 * i
        text(
            0.072,
            y,
            f"{title}  ·  n = {n}     LSTM  {group('lstm',lang)}     DistilBERT  {group('distilbert',lang)}",
            9.5,
            INK,
            True,
        )
        text(0.072, y - 0.022, note(lang), 9.2, GREY, False, 92)
    text(0.072, 0.305, "Что не сработало", 11.5, TEAL, True)
    text(0.072, 0.278, note("negative"), 9.4, INK, False, 90)
    text(0.072, 0.218, "Применение", 11.5, TEAL, True)
    text(
        0.072,
        0.192,
        "Сервис удаляет личные данные, определяет категорию и отправляет спорные отзывы оператору. Порог выбирается на проверочной части. Для обновления нужны новые размеченные примеры и независимая проверка.",
        9.4,
        INK,
        False,
        91,
    )
    text(
        0.072,
        0.127,
        "Использование ИИ. Codex помог подготовить и проверить код, создать синтетические train и validation и подготовить черновики отчёта и слайдов. Тест размечает вручную автор проекта, он же проверяет выводы.",
        9,
        GREY,
        False,
        93,
    )
    finish(pdf)


def slides(pdf):
    page(1, "Как определить тему отзыва?", True)
    text(0.072, 0.67, "100", 74, TEAL, True)
    text(0.36, 0.643, "реальных отзывов\nс восьми страниц Technodom" if scores else "кандидатов в тест\nсо ссылками на Technodom", 24, INK, True)
    text(0.072, 0.39, "Сравнение LSTM с нуля и многоязычного DistilBERT", 20, INK, True)
    text(0.072, 0.27, "Русский   /   Қазақша   /   Смешанная речь", 18, GREY)
    finish(pdf)
    page(2, "Откуда берутся примеры", True)
    for i, (number, title, body) in enumerate(
        [
            ("450", "Обучение", "150 синтетических фраз в трёх вариантах."),
            ("45", "Проверка", "Синтетические примеры для выбора эпохи."),
            ("100", "Итоговый тест", "Реальные отзывы с ручной разметкой." if scores else "Кандидаты для ручной разметки."),
        ]
    ):
        x = 0.072 + 0.294 * i
        text(x, 0.68, number, 39, TEAL, True)
        text(x, 0.55, title, 17, INK, True)
        text(x, 0.47, body, 14, GREY, False, 22)
    text(0.072, 0.235, "Если есть и похвала, и жалоба, приоритет получает жалоба.", 16, INK, True)
    finish(pdf)
    page(3, "Два пути от текста к категории", True)
    for y, title, body in [
        (0.67, "LSTM", "Слова → векторы → память LSTM → 4 оценки"),
        (0.49, "DistilBERT", "Части слов → внимание → 4 оценки"),
    ]:
        text(0.072, y, title, 19, TEAL, True)
        text(0.31, y, body, 16, INK)
    line(0.365)
    text(0.072, 0.32, "Дополнительный опыт", 16, TEAL, True)
    text(
        0.072,
        0.239,
        "DistilBERT с лимитами 64 и 128 токенов при seed 42.",
        15,
        INK,
        False,
        82,
    )
    finish(pdf)
    page(4, "Точность на реальных отзывах", True)
    for x, t in zip([0.072, 0.34, 0.655], ["Модель", "Macro-F1", "Accuracy"]):
        text(x, 0.68, t, 16, TEAL, True)
    for i, (model, name) in enumerate(zip(MAIN, ["LSTM", "DistilBERT"])):
        y = 0.58 - 0.11 * i
        text(0.072, y, name, 19, INK, True)
        text(0.34, y, group(model), 19)
        text(0.655, y, group(model, metric="accuracy"), 19)
    text(0.072, 0.324, comparison(), 15, GREY, False, 69)
    finish(pdf)
    page(5, "Где модели ошибаются", True)
    for i, (lang, title) in enumerate(LANGUAGES.items()):
        y = 0.685 - 0.135 * i
        n = scores["lstm_42"][lang]["n"] if scores else "—"
        text(0.072, y, f"{title} · {n}", 14, TEAL, True)
        text(0.34, y, note(lang), 12.4, INK, False, 57)
    line(0.30)
    text(0.072, 0.26, "Неудачный опыт", 14, ORANGE, True)
    text(0.34, 0.26, note("negative"), 12.4, INK, False, 57)
    finish(pdf)


if __name__ == "__main__":
    for key, value in notes.items():
        if key != "weights_url" and len(value) > 112:
            raise SystemExit(f"Сократите вывод {key} до 112 символов для слайда.")
    for title, build in [("report", report), ("slides", slides)]:
        path = DOCS / (title + ("" if complete else "_draft") + ".pdf")
        with PdfPages(path) as pdf:
            build(pdf)
        print(path)
