from document_loader import load_documents


# Load the document collection
documents = load_documents()

# Display dataset information
print("COVID-19 Healthcare Dataset")
print("---------------------------")

print("Total documents loaded:", len(documents))

# Display information about each document
for document in documents:

    print("\nDocument:", document["title"])

    print("Characters:", len(document["content"]))

# Display a sample of the first document
if documents:
    print("\nFirst document sample:")
    print(documents[0]["content"][:500])