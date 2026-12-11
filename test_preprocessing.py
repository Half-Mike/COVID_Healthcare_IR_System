
from preprocessing import preprocess_text

print("Starting preprocessing test...")

document = """
COVID-19 is an infectious disease caused by the coronavirus.
Vaccination helps reduce the risk of severe illness.
"""

processed_document = preprocess_text(document)

print("Original document:")
print(document)

print("\nProcessed tokens:")
print(processed_document)

print("\nTest completed!")
