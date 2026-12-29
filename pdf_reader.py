from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


if __name__ == "__main__":

    print("Reading PDF...")
    text = read_pdf("sample.pdf")

    print("PDF reading completed!")

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_text(text)

    print("\nTotal chunks:", len(chunks))

    print("\nFirst chunk:")
    print(chunks[0])