
from retrieval import InformationRetrieval


# Initialise the Information Retrieval system
ir_system = InformationRetrieval()


# Display system information
print("\nCOVID-19 Healthcare Information Retrieval")
print("------------------------------------------")


# Enter a search query
queries = [
    "Q1	Does dexamethasone reduce mortality and mechanical ventilation duration in patients with acute respiratory distress syndrome (ARDS)?",
    "Q2	What are the benefits and risks of corticosteroid treatment in patients with severe COVID-19 pneumonia?",
    "Q3	Can oral prednisone prevent hospitalization in patients with mild COVID-19 pneumonia treated as outpatients?",
    "Q4	Is remdesivir effective in reducing the time to clinical improvement in hospitalized adults with severe COVID-19?",
    "Q5	Are corticosteroids effective and safe for treating elderly patients with COVID-19?"
    ]

print("\nSearch query:", queries)


# Execute all five queries
for query_number, query in enumerate(queries, start=1):

    print("\n" + "=" * 70)
    print(f"QUERY {query_number}: {query}")
    print("=" * 70)

    # Retrieve the top 5 documents
    results = ir_system.search(query, top_k=10)

    # Display ranked results
    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Document:", result["title"])
        print("Document ID:", result["id"])
        print("Similarity:", round(result["score"], 4))