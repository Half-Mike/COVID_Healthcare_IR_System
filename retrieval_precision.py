import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from document_loader import load_documents
from preprocessing import preprocess_text
from precision import calculate_precision
from pathlib import Path

class InformationRetrieval:

    def __init__(self):

        # Load the document collection
        self.documents = load_documents()

        # Extract document content
        self.document_texts = [
            document["content"]
            for document in self.documents
        ]

        # Initialise the TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess_text,
            preprocessor=None,
            token_pattern=None,
            lowercase=False
        )

        # Convert documents into TF-IDF vectors
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.document_texts
        )

        print(f"Indexed {len(self.documents)} documents.")
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")


    def search(self, query, top_k=10):

        # Convert the search query into a TF-IDF vector
        query_vector = self.vectorizer.transform([query])

        # Calculate cosine similarity
        similarity_scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        # Sort documents by similarity (highest first)
        ranked_indices = similarity_scores.argsort()[::-1]

        # Prepare search results
        results = []

        for index in ranked_indices:

            score = similarity_scores[index]

            # Exclude documents with zero similarity
            if score <= 0:
                continue

            results.append({
                "id": self.documents[index]["id"],
                "title": self.documents[index]["title"],
                "content": self.documents[index]["content"],
                "score": float(score)
            })

            if len(results) == top_k:
                break

        return results

if __name__ == "__main__":

    # Initialise the Information Retrieval system
    ir_system = InformationRetrieval()

    # Locate the relevance judgement CSV
    csv_path = (
        Path(__file__).parent /
        "qrels_test_set_relevence_judged_by_opus_claude.csv"
    )

    # Load relevance judgements
    relevance_data = pd.read_csv(csv_path)

    print("\nRelevance judgements loaded successfully.")
    print("Total judgements:", len(relevance_data))

    # Create relevance lookup using query ID and filename
    relevance_lookup = relevance_data.set_index(
        ["query_id", "file_name"]
    )["relevance"].to_dict()

    # Predefined assignment queries
    queries = [
        (
            "Q1",
            "Does dexamethasone reduce mortality and mechanical ventilation duration in patients with acute respiratory distress syndrome (ARDS)?"
        ),
        (
            "Q2",
            "What are the benefits and risks of corticosteroid treatment in patients with severe COVID-19 pneumonia?"
        ),
        (
            "Q3",
            "Can oral prednisone prevent hospitalization in patients with mild COVID-19 pneumonia treated as outpatients?"
        ),
        (
            "Q4",
            "Is remdesivir effective in reducing the time to clinical improvement in hospitalized adults with severe COVID-19?"
        ),
        (
            "Q5",
            "Are corticosteroids effective and safe for treating elderly patients with COVID-19?"
        )
    ]

    # Execute all five queries
    for query_id, query in queries:

        print("\n" + "=" * 70)
        print(f"QUERY: {query_id} - {query}")
        print("=" * 70)

        # Retrieve the top five documents
        results = ir_system.search(query, top_k=5)

        # Store relevance scores in retrieval order
        relevance_scores = []

        # Display ranked results
        for rank, result in enumerate(results, start=1):

            document_id = result["id"]

            # Match retrieved filename to CSV relevance judgement
            relevance = relevance_lookup.get(
                (query_id, document_id), 0
            )

            relevance_scores.append(relevance)

            print(f"\nRank: {rank}")
            print("Document:", result["title"])
            print("Document ID:", document_id)
            print("Similarity:", round(result["score"], 4))
            print("Relevance:", relevance)

        # Calculate Precision@5
        precision = calculate_precision(
            relevance_scores,
            5
        )

        # Display Precision result
        print("\n------------------------------------------")
        print(f"Precision@5 for {query_id}: {precision:.4f}")
        print(f"Precision percentage: {precision * 100:.2f}%")
        print("------------------------------------------")
