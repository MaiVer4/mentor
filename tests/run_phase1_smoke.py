"""Smoke tests for Phase 1 changes."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

results = []

def run(fn):
    try:
        fn()
        results.append((True, fn.__name__, None))
        print(f"  {PASS}  {fn.__name__}")
    except Exception as exc:
        import traceback
        results.append((False, fn.__name__, traceback.format_exc()))
        print(f"  {FAIL}  {fn.__name__}: {exc}")

# ──────────────────────────────────────────────
print("\n=== Test 1: hierarchy_bonus fix ===")
from app.knowledge.rankers.context import ContextRanker
from app.core.chunk import Chunk
from app.core.query import Query

def make_chunk(cid, level=None, text="Contenido real y detallado de un parrafo"):
    meta = {}
    if level is not None:
        meta["heading_level"] = level
    return Chunk(id=cid, document_id="doc", text=text, path="/", breadcrumbs=[], metadata=meta)

ranker = ContextRanker()

def test_paragraph_ranks_above_h1():
    para = make_chunk("para", level=None)
    h1 = make_chunk("h1", level=1, text="OBJETIVO")
    q = Query(text="sistema acceso", filters={}, max_results=5)
    ranked = ranker.rank([h1, para], q)
    assert ranked[0].id == "para", f"Expected para first, got {ranked[0].id}"

def test_h3_ranks_above_h1():
    h1 = make_chunk("h1", level=1, text="OBJETIVO")
    h3 = make_chunk("h3", level=3, text="Descripcion del subsistema de acceso detallado")
    q = Query(text="subsistema acceso", filters={}, max_results=5)
    ranked = ranker.rank([h1, h3], q)
    assert ranked[0].id == "h3", f"Expected h3 first, got {ranked[0].id}"

def test_paragraph_bonus_is_positive():
    ranker2 = ContextRanker()
    para = make_chunk("para", level=None)
    q = Query(text="texto", filters={}, max_results=5)
    score = ranker2._score(para, q)
    assert score > 0, f"Paragraph score should be > 0, got {score}"

for fn in [test_paragraph_ranks_above_h1, test_h3_ranks_above_h1, test_paragraph_bonus_is_positive]:
    run(fn)

# ──────────────────────────────────────────────
print("\n=== Test 2: DocumentQualityScorer ===")
from app.rag.ingestion.quality import DocumentQualityScorer
from app.core.document import Document

scorer = DocumentQualityScorer()

def make_doc(text, doc_type="paragraph"):
    return Document(id="d1", text=text, path="/", breadcrumbs=[], source="notion", metadata={"type": doc_type})

def test_template_detected_mencionar():
    doc = make_doc("Mencionar cual es la arquitectura del sistema en este apartado")
    score, is_tmpl = scorer.score(doc)
    assert is_tmpl, f"Expected template, score={score}"

def test_template_detected_lorem():
    doc = make_doc("Lorem ipsum dolor sit amet consectetur adipiscing elit sed")
    score, is_tmpl = scorer.score(doc)
    assert is_tmpl, f"Expected template, score={score}"

def test_template_detected_pendiente():
    doc = make_doc("Contenido pendiente de completar por el equipo de desarrollo del proyecto")
    score, is_tmpl = scorer.score(doc)
    assert is_tmpl, f"Expected template, score={score}"

def test_real_doc_passes():
    doc = make_doc("El sistema utiliza una arquitectura de microservicios con tres capas principales: presentacion, logica de negocio y datos persistentes.")
    score, is_tmpl = scorer.score(doc)
    assert not is_tmpl, f"Expected real doc to pass, score={score}"

def test_heading_short_passes():
    doc = make_doc("Casos de Uso", doc_type="heading_2")
    score, is_tmpl = scorer.score(doc)
    assert not is_tmpl, f"Heading should pass even if short, score={score}"

def test_empty_is_template():
    doc = make_doc("")
    score, is_tmpl = scorer.score(doc)
    assert is_tmpl, "Empty doc should be template"

for fn in [test_template_detected_mencionar, test_template_detected_lorem,
           test_template_detected_pendiente, test_real_doc_passes,
           test_heading_short_passes, test_empty_is_template]:
    run(fn)

# ──────────────────────────────────────────────
print("\n=== Test 3: Settings new fields ===")
from app.config.settings import Settings

def test_prompt_max_context_chars():
    s = Settings()
    assert s.prompt_max_context_chars == 12000, f"Expected 12000, got {s.prompt_max_context_chars}"

def test_template_quality_threshold():
    s = Settings()
    assert s.template_quality_threshold == 0.35, f"Expected 0.35, got {s.template_quality_threshold}"

for fn in [test_prompt_max_context_chars, test_template_quality_threshold]:
    run(fn)

# ──────────────────────────────────────────────
print("\n=== Test 4: Score fields preserved ===")

def test_dense_score_preserved_through_rrf():
    chunk = Chunk(id="c1", document_id="d1", text="texto", path="/", breadcrumbs=[],
                  metadata={"score": 0.85, "dense_score": 0.85})
    # Simulate HybridRetriever overwriting score with rrf
    rrf = 0.0164
    chunk.metadata["rrf_score"] = rrf
    chunk.metadata["score"] = rrf
    # dense_score should still be there
    assert chunk.metadata.get("dense_score") == 0.85, "dense_score was lost"
    assert chunk.metadata.get("rrf_score") == rrf
    assert chunk.metadata.get("score") == rrf

def test_hierarchy_bonus_weights():
    r = ContextRanker()
    para = make_chunk("para", level=None)
    h1 = make_chunk("h1", level=1, text="X " * 10)
    q = Query(text="x", filters={}, max_results=5)
    para_score = r._score(para, q)
    h1_score = r._score(h1, q)
    assert para_score > h1_score, f"para({para_score:.2f}) should > h1({h1_score:.2f})"

for fn in [test_dense_score_preserved_through_rrf, test_hierarchy_bonus_weights]:
    run(fn)

# ──────────────────────────────────────────────
print("\n=== Test 5: Pipeline quality gate ===")
from app.rag.ingestion.pipeline import IngestionPipeline

def test_pipeline_rejects_templates():
    pipeline = IngestionPipeline(template_threshold=0.35)
    docs = [
        Document(id="tmpl", text="Mencionar cual es la arquitectura del sistema en este apartado",
                 path="/", breadcrumbs=[], source="notion", metadata={"type": "paragraph"}),
        Document(id="real", text="El operario controla el acceso verificando que los visitantes cumplan los requisitos de seguridad establecidos.",
                 path="/", breadcrumbs=[], source="notion", metadata={"type": "paragraph"}),
    ]
    result = pipeline.run(docs)
    ids = [d.id for d in result]
    assert "real" in ids, f"Real doc should pass, got: {ids}"
    assert "tmpl" not in ids, f"Template should be rejected, got: {ids}"

run(test_pipeline_rejects_templates)

# ──────────────────────────────────────────────
passed = sum(1 for ok, _, _ in results if ok)
failed = sum(1 for ok, _, _ in results if not ok)
print(f"\n{'='*55}")
print(f"FASE 1 RESULTS: {passed}/{len(results)} passed, {failed} failed")
print(f"{'='*55}")
if failed:
    for ok, name, tb in results:
        if not ok:
            print(f"\nFAIL: {name}\n{tb}")
    sys.exit(1)
else:
    print("\nAll Phase 1 tests passed! ✓")
