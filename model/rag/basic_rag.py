import pandas as pd
import json
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from typing import List
import numpy as np
from datasets import load_from_disk, DatasetDict, Dataset
from tqdm import tqdm


# Custom Embeddings wrapper for sentence-transformers
class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # For ModernBERT, disable flash attention to avoid compatibility issues
        model_kwargs = {}
        if "modernbert" in model_name.lower():
            model_kwargs = {"model_kwargs": {"attn_implementation": "sdpa"}}

        self.model = SentenceTransformer(model_name, **model_kwargs)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text])[0].tolist()


# Load documents from CSV
def load_csv_documents(csv_path: str) -> List[Document]:
    df = pd.read_csv(csv_path)
    documents = []
    for idx, row in df.iterrows():
        content = f"search_document: {row['Title']}\n{row['Abstract']}"
        doc = Document(
            page_content=str(content),
            metadata={k: v for k, v in row.items() if k in ['MeSH_Terms', 'URL']}
        )
        documents.append(doc)
    return documents


# Load documents from JSONL
def load_jsonl_documents(jsonl_path: str, text_field: str = "text") -> List[Document]:
    documents = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            text = "search_document: "+data.pop(text_field, "")
            doc = Document(page_content=text, metadata=data)
            documents.append(doc)
    return documents


# Simple RAG System
class SimpleRAG:
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embeddings = SentenceTransformerEmbeddings(embedding_model)
        self.vectorstore = None
        self.documents = []

    def load_data(self, csv_path: str = None, jsonl_path: str = None,
                  index_path: str = "faiss_index", force_reindex: bool = False):
        """Load documents from CSV and/or JSONL files and create/load vector store"""
        import os

        # Try to load existing index
        if os.path.exists(index_path) and not force_reindex:
            print(f"Loading existing index from {index_path}...")
            self.vectorstore = FAISS.load_local(index_path, self.embeddings,
                                                allow_dangerous_deserialization=True)
            print(f"Loaded existing vector store from {index_path}")
            return

        # Create new index
        print("Creating new index...")
        if csv_path:
            self.documents.extend(load_csv_documents(csv_path))
        if jsonl_path:
            self.documents.extend(load_jsonl_documents(jsonl_path))

        # Create vector store
        self.vectorstore = FAISS.from_documents(self.documents, self.embeddings)

        # Save the index
        self.vectorstore.save_local(index_path)
        print(f"Created and saved {len(self.documents)} documents to {index_path}")

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """Retrieve top-k relevant documents"""
        if not self.vectorstore:
            raise ValueError("No documents loaded. Call load_data() first.")
        return self.vectorstore.similarity_search(query, k=k)

    def generate_response(self, query: str, k: int = 3) -> str:
        """Retrieve relevant docs and generate a simple response"""
        # Retrieve relevant documents
        docs = self.retrieve(query, k=k)

        # Simple generation: concatenate retrieved content
        context = "\n\n".join([f"Document {i + 1}:\n{doc.page_content}"
                               for i, doc in enumerate(docs)])

        response = f"Based on the retrieved documents:\n\n{context}\n\n"
        response += f"Query: {query}\n"
        response += "Note: For actual generation, integrate with an LLM API (OpenAI, Anthropic, etc.)"

        return response



def get_docs_by_ehr(rag,ds, ds_path, k_max=5):


    splits = ['train', 'val', 'test']

    # breakpoint()
    all_retrieved_docs = {}
    for split in splits:
        retrieved_docs = []
        ds_texts = ds[split]['text'] # EHR text
        for query in tqdm(ds_texts, desc=f"Querying dataset split: {split}"):
            results = rag.retrieve(query, k=k_max)
            docs = []
            for result in results:
                content = result.page_content.replace("search_document: ", "")
                docs.append(content)

            retrieved_docs.append(docs)
        all_retrieved_docs[split] = retrieved_docs

    # Create new_k datasets
    new_datasets = {}
    for k in range(1, k_max + 1):
        new_ds_dict = {}
        for split in splits:
            # Get original data
            original_data = ds[split].to_dict()

            # Create new concatenated texts
            new_texts = []
            for i, original_text in enumerate(original_data['text']):
                # Get top-k retrieved docs for this example
                top_k_docs = all_retrieved_docs[split][i][:k]
                # Concatenate original text with retrieved docs
                concatenated = original_text + "\n\n" + "\n\n".join(top_k_docs)
                new_texts.append(concatenated)

            # Update the text column
            original_data['text'] = new_texts

            # Create new dataset
            new_ds_dict[split] = Dataset.from_dict(original_data)

        # Create DatasetDict for this k value
        new_datasets[f'k_{k}'] = DatasetDict(new_ds_dict)

    for k in range(1, k_max + 1):
        new_datasets[f'k_{k}'].save_to_disk(f'{ds_path}_mbert_top_{k}_docs')
    # Generate response
    # print("\n" + "=" * 50)
    # response = rag.generate_response(query)
    # print(response)


# Example usage
if __name__ == "__main__":
    # Initialize RAG system
    rag = SimpleRAG(embedding_model="nomic-ai/modernbert-embed-base")

    # Load data from files
    rag.load_data(
        csv_path="./teratogens_pregnancy_20251203_173659.csv",  # CSV file with pubmed filtered papers
        jsonl_path="./book_chunked.jsonl",  # jsonl source KG from boook
        index_path="/deepia/inutero/efemeris/expes_journal/faiss_index",  # Where to save/load the index
        force_reindex=False  # Set to True to rebuild the index
    )


    # Query serialized EHR
    # ds_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/ds_full_eval_all_from_-30_to_56'
    # ds = load_from_disk(ds_path)

    ds_path_query_sgen ='/deepia/inutero/efemeris/data/efemeris_text_journal/ds_full_eval_all_from_-30_to_56_selfgen_llama3.2_ccat_False'
    ds = load_from_disk(ds_path_query_sgen)
    get_docs_by_ehr(rag, ds, ds_path_query_sgen)
