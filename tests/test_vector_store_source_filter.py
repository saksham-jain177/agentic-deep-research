from vector_store import ResearchVectorStore


class FakeVector:
    def tolist(self):
        return [0.0, 0.0]


class FakeEmbedder:
    def encode(self, texts):
        return [FakeVector() for _ in texts]


class FakeCollection:
    def __init__(self):
        self.kwargs = None

    def query(self, **kwargs):
        self.kwargs = kwargs
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def test_research_source_only_search_filters_out_prior_summaries():
    collection = FakeCollection()
    store = ResearchVectorStore.__new__(ResearchVectorStore)
    store.collections = {"en": collection}
    store._embedder = FakeEmbedder()
    store._reranker = None
    store._reranker_enabled = False

    assert store.search("Inter agent communication", source_only=True) == []
    assert collection.kwargs is not None
    assert collection.kwargs["where"] == {"type": "source"}


def test_general_memory_search_keeps_default_unfiltered_behavior():
    collection = FakeCollection()
    store = ResearchVectorStore.__new__(ResearchVectorStore)
    store.collections = {"en": collection}
    store._embedder = FakeEmbedder()
    store._reranker = None
    store._reranker_enabled = False

    assert store.search("memory query") == []
    assert collection.kwargs is not None
    assert "where" not in collection.kwargs
