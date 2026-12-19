# CSCI1409 · Kazakh and Russian product reviews

Option C compares an LSTM trained from scratch with a fine-tuned multilingual Transformer. The input is a single review. The primary metric will be macro-F1 on a held-out, manually labeled test set.

## Data status

[Technodom candidates](data/raw/Technodom_100_unlabeled.csv) contains 100 distinct texts for annotation. The source column links to review pages for eight products. The file has no labels or author identifiers. It is not a frozen test set. A matching product page alone cannot establish authorship, independent collection or permission to redistribute content.

## Annotation rules

Use one language and one category per review. Read the whole review. Keep the written text and spelling. Apply the first matching category below to the current purchase. Ignore issues attributed only to a previous seller.

| Priority | Category | Rule | Example |
| --- | --- | --- | --- |
| 1 | wrong_item | A different item, color, model or set of components arrived, even if the customer liked it. | «Заказал белый, пришёл синий.» |
| 2 | quality_issue | A defect, poor performance, or dissatisfaction with the product itself. | «Бір аптадан кейін істемей қалды.» |
| 3 | delivery_service | A complaint about delivery, packaging or service, or feedback only about service, including praise. | «Курьер приехал на день позже.» |
| 4 | product_feedback | Other product feedback, neutral descriptions, value for money or general thanks. | «Жақсы, маған ұнады.» |

Praise for both the product and timely delivery goes to product_feedback. A delivery delay with a good product goes to delivery_service. A wrong color with poor quality goes to wrong_item. If the text has no clear meaning, flag it for manual review before freezing the set.

Use kk for Kazakh, ru for Russian and mixed for meaningful phrases in both languages, e.g. «Маған ұнады. Звук отличный.» A brand or a borrowed product noun alone does not count as a second language. Keep informal spelling. The examples here illustrate the rules and are not additional data.

## Before training

1. Keep the original reviews for the defense. Verify sources, personal collection and usage permissions. Remove personal details. Keep the author grouping private, with all reviews from any one author in the same split. Check for cross-posts and near duplicates.
2. Annotate each review manually. Replace unsuitable candidates before freezing the test. At least 100 genuine reviews are needed, including Kazakh and Russian. Use separate sources for training and validation.
3. Run `python3 tools/check_test.py /path/to/annotated.csv` to check the file locally. The check does not determine provenance or author identity.
4. Once reviewed, put the file at `data/test.csv`, commit it and push it to the public repository **before training**. Verify the remote commit and use `git log --follow -- data/test.csv` to display the history. Never edit the test set after training starts.
5. Tune on validation only. Evaluate the selected models on the fixed test set once at the end. Report language scores only when the group contains at least 20 distinct test reviews.
