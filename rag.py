import json
import threading

from search_flow import build_search_graph
from pathlib import Path

from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS = Path(__file__).resolve().parent / "documents"
EMBEDDING_MODEL = "text-embedding-3-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def load_chunks(directory=DOCUMENTS):
    """PDF 페이지를 청크로 나누고 출처·페이지·청크 ID를 붙인다."""
    # TODO(Q1): PDF를 페이지별로 읽고 청크를 나눈 뒤 source, page, chunk_id를 채운다.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = []

    for pdf_path in sorted(Path(directory).glob("*.pdf")):
        pages = PyPDFLoader(str(pdf_path)).load()

        for page_num, page_doc in enumerate(pages, start=1):
            if not page_doc.page_content.strip():
                continue

            page_chunks = splitter.split_documents([page_doc])
            for chunk_idx, chunk in enumerate(page_chunks, start=1):
                chunk.metadata["source"] = pdf_path.name
                chunk.metadata["page"] = page_num
                chunk.metadata["chunk_id"] = f"{pdf_path.stem}_p{page_num}_c{chunk_idx}"
                chunks.append(chunk)

    return chunks
    raise NotImplementedError('Q1 구현 필요')


def build_index(directory=DOCUMENTS, embeddings=None):
    chunks = load_chunks(directory)
    ids = [doc.metadata["chunk_id"] for doc in chunks]
    vector = Chroma.from_documents(
        chunks, embedding=embeddings if embeddings is not None else OpenAIEmbeddings(model=EMBEDDING_MODEL),
        ids=ids, collection_name="course_v2",
    )
    keyword = BM25Retriever.from_documents(chunks, k=min(6, len(chunks)))
    return vector.as_retriever(search_kwargs={"k": min(6, len(chunks))}), keyword


def hybrid_search(query, vector, keyword):
    """두 순위를 역순위 점수로 합치고 청크 ID 기준 중복을 제거한다."""
    # TODO(Q2): 두 검색기의 결과를 청크 ID로 합치고 순위 점수가 높은 후보를 정렬한다.
    scores = {}
    docs_by_id = {}
    k = 60  # RRF 표준 상수

    for retriever in (vector, keyword):
        results = retriever.invoke(query)
        for rank, doc in enumerate(results, start=1):
            cid = doc.metadata["chunk_id"]
            docs_by_id[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [docs_by_id[cid] for cid in ranked_ids]
    raise NotImplementedError('Q2 구현 필요')


def rerank(query, candidates, ranker, limit=3):
    """Cross-Encoder 점수로 재정렬하고 근거와 출처를 반환한다."""
    # TODO(Q3): 질문·청크 쌍을 점수화하고 text, source, page가 담긴 상위 근거를 반환한다.
    if not candidates:
        return []

    pairs = [(query, doc.page_content) for doc in candidates]
    scores = ranker.score(pairs)

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [
        {
            "text": doc.page_content,
            "source": doc.metadata["source"],
            "page": doc.metadata["page"],
        }
        for _, doc in ranked[:limit]
    ]
    raise NotImplementedError('Q3 구현 필요')



def build_search_tool(review, directory=DOCUMENTS):
    @tool
    def search_documents(query: str) -> str:
        """프로젝트 PDF에서 정책, 규정, 공략 등의 근거와 페이지를 검색한다."""
        nonlocal index, ranker
        with lock:  # 병렬 첫 검색이 인덱스를 동시에 만들지 않도록 한다.
            if index is None:
                index = build_index(directory)
            if ranker is None:
                ranker = HuggingFaceCrossEncoder(
                    model_name=RERANK_MODEL, model_kwargs={"device": "cpu"}
                )
        vector, keyword = index

        def retrieve(question):
            return rerank(question, hybrid_search(question, vector, keyword), ranker)

        # TODO(Q4): build_search_graph(retrieve, review)를 만들고 invoke 결과의 result를 JSON으로 반환한다.
        # 입력 상태는 original=query, query=query, rewrites=0이다.
        graph = build_search_graph(retrieve, review)
        output = graph.invoke({"original": query, "query": query, "rewrites": 0})
        return json.dumps(output["result"], ensure_ascii=False)
        raise NotImplementedError("Q4 구현 필요")

    index = ranker = None
    lock = threading.Lock()
    return search_documents
