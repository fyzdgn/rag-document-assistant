
from src.pdf_loader import load_pdf

path = input("Enter PDF path: ").strip()

pages = load_pdf(path)

print(f"\nTotal extracted pages: {len(pages)}")

for page in pages:
    print("\n" + "=" * 50)
    print(f"Source: {page['source']}")
    print(f"Page: {page['page']}")
    print(f"Characters: {len(page['text'])}")
    print("\nText preview:")
    print(page["text"][:500])
