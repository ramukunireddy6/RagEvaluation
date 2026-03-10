import os
import openai
from pymongo import MongoClient
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import MongoDBAtlasVectorSearch
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from deepeval.test_suite import RAGTestSuite
from deepeval.dataset import RAGDataset
from deepeval.metrics import AnswerRelevancyMetric, ContextRelevancyMetric, FaithfulnessMetric

# Ensure environment variable for OpenAI API
openai.api_key = os.getenv("OPENAI_API_KEY")

# MongoDB Atlas vector store config
mongo_uri = "mongodb://localhost:27017"
client = MongoClient(mongo_uri)
db = client["ragdb"]
collection = db["documents"]

# Embedding setup
embedding = OpenAIEmbeddings()

# Wrap MongoDB vector store
vectorstore = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embedding,
    index_name="default"
)

# LangChain RAG pipeline
llm = ChatOpenAI(model_name="gpt-4", temperature=0)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever(), return_source_documents=True)

# Sample test data (assumes vectors have already been inserted in MongoDB)
test_samples = [
    {
        "input": "What is the capital of France?",
        "context": "France is a European country. The capital is Paris.",
        "expected_output": "Paris"
    },
    {
        "input": "Where is the Great Wall located?",
        "context": "The Great Wall is located in China.",
        "expected_output": "China"
    }
]

# RAG Dataset for DeepEval
dataset = RAGDataset(samples=test_samples)

# RAG Test Suite
test_suite = RAGTestSuite(
    name="LangChain + MongoDB RAG Test",
    model=qa_chain,
    dataset=dataset,
    metrics=[
        ContextRelevancyMetric(threshold=0.7),
        AnswerRelevancyMetric(threshold=0.7),
        FaithfulnessMetric(threshold=0.7)
    ]
)

# Optionally simulate Allure-style report (basic print output)
def report_results(results):
    print("\n==== Allure-style Summary Report ====")
    for r in results:
        print(f"Input: {r['input']}")
        print(f"Expected: {r['expected_output']}")
        print(f"Actual: {r['actual_output']}")
        print(f"Scores: {r['scores']}")
        print("-" * 40)

if __name__ == "__main__":
    results = test_suite.run(return_results=True)
    report_results(results)