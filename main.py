import re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, expon, poisson
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


NEW_FULL_TEXT = """
Програмування — це процес створення програм, який включає написання коду, тестування та відлагодження.
Мови програмування, такі як Python, Java, C++, дозволяють реалізовувати алгоритми та автоматизувати задачі.
Комп'ютерні науки досліджують структури даних, алгоритми, бази даних та архітектуру комп'ютерних систем.

Біологія вивчає живі організми, їх структуру, функції та еволюцію. Генетика розглядає спадковість та мутації.
Екосистеми складаються з рослин, тварин та мікроорганізмів, що взаємодіють між собою.
Дослідження в галузі медицини дозволяють створювати нові ліки та методи лікування захворювань.

Історія розглядає події минулого, причини та наслідки історичних процесів.
Антропологія вивчає культуру, звичаї та соціальні структури різних народів.
Археологія займається дослідженням матеріальних залишків давніх цивілізацій.

Математика вивчає числа, функції, просторові структури та абстрактні моделі.
Статистика та ймовірності використовуються для аналізу даних та побудови прогнозів.
Фізика досліджує закони природи, рух тіл, енергію та взаємодії між об'єктами.

Мистецтво включає живопис, музику, театр, літературу та кінематограф.
Культура та естетика впливають на розвиток особистості та суспільства.
Соціологія аналізує соціальні відносини, поведінку людей та суспільні інститути.
"""

# Розбиваємо текст на речення
CORPUS = [s.strip() for s in NEW_FULL_TEXT.split('.') if s.strip()]
NUM_TOPICS = 5



def preprocess_text(text, stop_words=None):
    """Обробка тексту для частотного аналізу (видалення пунктуації та нижній регістр)."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    words = text.split()
    if stop_words:
        words = [word for word in words if word not in stop_words]
    return words


def build_frequency_dict(words):
    """Побудова та сортування частот слів."""
    word_counts = Counter(words)
    sorted_counts = sorted(word_counts.values(), reverse=True)
    return sorted_counts, word_counts


def zipf_law(rank, k=1):
    return k / rank


def plot_distributions(sorted_counts):
    ranks = np.arange(1, len(sorted_counts) + 1)
    empirical_freq = np.array(sorted_counts) / sum(sorted_counts)

    zipf_freq = np.array([zipf_law(r) for r in ranks])
    zipf_freq /= zipf_freq.sum()

    plt.figure(figsize=(10, 6))

    plt.loglog(ranks, empirical_freq, label="Емпіричні частоти (Факт)", linewidth=2, marker='o', markersize=4)
    plt.loglog(ranks, zipf_freq, label="Закон Ціпфа (Теорія 1/r)", linestyle="--", color='red')

    plt.xlabel("Ранг слова (log)")
    plt.ylabel("Ймовірність (log)")
    plt.title("Порівняння Емпіричного Розподілу Частот Слів із Законом Ціпфа")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.show()



def preprocess_corpus(corpus):
    """Обробка корпусу для TF-IDF та тематичного аналізу (включаючи стоп-слова)."""
    # Розширений список стоп-слів для української
    stop_words = set(['це', 'та', 'до', 'в', 'на', 'для', 'що', 'як', 'які', 'або', 'між', 'їх', 'це', 'її', 'з'])
    processed_corpus = []

    for doc in corpus:
        words = preprocess_text(doc, stop_words=stop_words)
        processed_corpus.append(" ".join(words))
    return processed_corpus


def build_thematic_warehouse(corpus, num_topics):

    processed_corpus = preprocess_corpus(corpus)

    #Формування матриці "слово–документ" (TF-IDF)
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(processed_corpus)
    feature_names = vectorizer.get_feature_names_out()

    kmeans = KMeans(n_clusters=num_topics, random_state=42, n_init=10)
    document_clusters = kmeans.fit_predict(tfidf_matrix)

    THEMATIC_DATA_WAREHOUSE = {"documents": {}, "topics": {}}

    #Формування словника документів та тем
    for doc_id, original_text in enumerate(corpus):
        cluster_id = int(document_clusters[doc_id])

        THEMATIC_DATA_WAREHOUSE["documents"][doc_id] = {
            "original_text_snippet": original_text[:50] + "...",
            "topic_id": cluster_id
        }

    #Визначення ключових слів для тем
    for topic_id in range(num_topics):
        doc_indices = np.where(document_clusters == topic_id)[0]
        topic_tfidf_sum = tfidf_matrix[doc_indices].sum(axis=0).A1

        top_n = 5
        top_indices = topic_tfidf_sum.argsort()[-top_n:][::-1]
        topic_keywords = [feature_names[i] for i in top_indices]

        THEMATIC_DATA_WAREHOUSE["topics"][topic_id] = {
            "topic_name": f"Тема {topic_id + 1}",
            "keywords": topic_keywords,
            "document_count": len(doc_indices)
        }

    return THEMATIC_DATA_WAREHOUSE, tfidf_matrix, document_clusters



def display_topic_tables(warehouse):
    print("ТЕМАТИЧНЕ СХОВИЩЕ ДАНИХ (РЕЗУЛЬТАТИ КЛАСТЕРИЗАЦІЇ)")

    topics_data = [
        {"ID Теми": t, "Назва Теми": d["topic_name"], "Кількість Документів": d["document_count"],
         "Ключові Слова (TF-IDF)": ", ".join(d["keywords"])}
        for t, d in warehouse["topics"].items()
    ]
    df_topics = pd.DataFrame(topics_data)
    print("1) Знайдені Тематичні Кластери (Topics)")
    print(df_topics.to_markdown(index=False))


    documents_data = [
        {"ID Документа": doc_id, "Фрагмент Тексту": d["original_text_snippet"],
         "Тема (Cluster ID)": d["topic_id"], "Назва Теми": warehouse["topics"][d["topic_id"]]["topic_name"]}
        for doc_id, d in warehouse["documents"].items()
    ]
    df_docs = pd.DataFrame(documents_data)
    print("2) Розподіл Документів за Темами")
    print(df_docs.to_markdown(index=False))


def plot_topic_clustering(tfidf_matrix, document_clusters, warehouse):

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(tfidf_matrix.toarray())

    df_viz = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
    df_viz['Topic'] = document_clusters

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(df_viz['PC1'], df_viz['PC2'],
                          c=df_viz['Topic'],
                          cmap='viridis',
                          s=100,
                          alpha=0.7)

    legend1 = plt.legend(handles=scatter.legend_elements()[0],
                         labels=[warehouse['topics'][i]['topic_name'] for i in sorted(warehouse['topics'].keys())],
                         title="Теми")
    plt.gca().add_artist(legend1)

    plt.title("Візуалізація Кластеризації Документів (PCA 2D)")
    plt.xlabel(f"Головна Компонента 1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    plt.ylabel(f"Головна Компонента 2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    plt.grid(True, which='both', ls='--', alpha=0.5)
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":

    print("РЕЗУЛЬТАТИ ЧАСТОТНОГО СЛОВНИКА (АНАЛІЗ НОВОГО ТЕКСТУ)")

    words = preprocess_text(NEW_FULL_TEXT)
    sorted_counts, word_counts = build_frequency_dict(words)

    print("Загальна кількість слів у тексті:", sum(word_counts.values()))
    print("Кількість унікальних слів:", len(word_counts))
    print("\nТоп-10 найчастіших слів:")

    top_10_data = [{"Слово": word, "Частота": freq, "Ранг": rank + 1}
                   for rank, (word, freq) in enumerate(word_counts.most_common(10))]
    df_freq = pd.DataFrame(top_10_data)
    print(df_freq.to_markdown(index=False))


    plot_distributions(sorted_counts)


    warehouse, tfidf_matrix, document_clusters = build_thematic_warehouse(CORPUS, NUM_TOPICS)

    display_topic_tables(warehouse)


    plot_topic_clustering(tfidf_matrix, document_clusters, warehouse)

