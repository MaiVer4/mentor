import os
from typing import Optional

import typer

from app.config.settings import Settings
from app.core.query import Query
from app.core.errors import MentorIAError
from app.services import build_services

app = typer.Typer()


def _safe_print(message: str, success: bool = True) -> None:
    symbol = "✔" if success else "✘"
    typer.echo(f"{symbol} {message}")


@app.command()
def index(force: bool = typer.Option(False, help="Forzar reindexación completa.")) -> None:
    settings = Settings()
    try:
        services = build_services(settings)
    except MentorIAError as exc:
        typer.secho(f"✘ Error de configuración: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if force and os.path.exists(settings.storage_manifest_path):
        os.remove(settings.storage_manifest_path)
        typer.echo("Manifest eliminado. Se forzará reindexación completa.")

    indexed = services.indexing_service.index_project(settings.notion_page_id)
    typer.echo(f"Chunks indexados: {len(indexed)}")


@app.command()
def reindex() -> None:
    """Forzar una reindexación completa."""
    index(force=True)


@app.command()
def ask(
    question: str,
    top_k: int = typer.Option(5, help="Número máximo de chunks a recuperar."),
    debug: bool = typer.Option(False, "--debug", help="Mostrar detalles internos de recuperación, ranking y prompt."),
) -> None:
    settings = Settings()
    try:
        services = build_services(settings)
    except MentorIAError as exc:
        typer.secho(f"✘ Error de configuración: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    query = Query(text=question, filters={}, max_results=top_k)
    result = services.query_service.retrieve(query)

    typer.secho("\nConsulta:", fg=typer.colors.GREEN)
    typer.echo(question)
    typer.echo(f"\nChunks recuperados: {len(result.chunks)}")
    typer.echo(f"Tiempo búsqueda (ms): {result.elapsed_ms:.2f}")

    if debug:
        typer.secho("\nDetalle de recuperación (debug):", fg=typer.colors.BLUE)
        typer.echo(f"Total candidatos antes de filtrar: {result.metadata.get('total_candidates', 0)}")
        typer.echo(f"Chunks tras filtros: {result.metadata.get('after_filter', len(result.chunks))}")
        typer.echo(f"Número de retrievers: {result.metadata.get('retriever_count', 0)}")

    sources = []
    for idx, chunk in enumerate(result.chunks, start=1):
        typer.echo("\n" + "-" * 40)
        typer.echo(f"[{idx}]")
        typer.echo(f"Path: {chunk.path or 'ROOT'}")
        typer.echo(f"Texto: {chunk.text.strip()[:600]}")
        score = chunk.metadata.get("score")
        if score is not None:
            typer.echo(f"Score: {score}")
        source = chunk.metadata.get("source") or chunk.path or f"chunk:{chunk.id}"
        sources.append(source)

    prompt = services.prompt_builder.build(query, result.chunks)
    if debug:
        typer.secho("\nPrompt generado:", fg=typer.colors.BLUE)
        typer.echo(prompt)
    else:
        typer.echo("\nPrompt generado:")
        typer.echo(prompt[:1500] + ("..." if len(prompt) > 1500 else ""))

    answer = services.chat_service.ask(prompt)
    if answer:
        typer.echo("\nRespuesta IA:")
        typer.echo(answer.strip())
        if sources:
            typer.secho("\nFuentes utilizadas:", fg=typer.colors.CYAN)
            for source in dict.fromkeys(sources):
                typer.echo(f"- {source}")
    else:
        typer.secho("\nNo se pudo generar respuesta IA. Comprueba OPENROUTER_API_KEY o el servicio.", fg=typer.colors.YELLOW)


@app.command()
def doctor(
    verbose: bool = typer.Option(False, "--verbose", help="Mostrar diagnóstico detallado y validación de todos los proveedores.")
) -> None:
    settings = Settings()
    typer.echo("🔧 Verificando configuración y servicios...")

    typer.echo("\nConfiguración cargada:")
    typer.echo(f"  NOTION_API_KEY: {'set' if bool(settings.notion_api_key) else 'missing'}")
    typer.echo(f"  NOTION_PAGE_ID: {'set' if bool(settings.notion_page_id) else 'missing'}")
    typer.echo(f"  CHROMA_DIRECTORY: {settings.chroma_directory}")
    typer.echo(f"  OPENAI_EMBEDDING_MODEL: {settings.openai_embedding_model}")
    typer.echo(f"  OPENROUTER_CHAT_MODEL: {settings.openrouter_chat_model}")
    typer.echo(f"  OPENROUTER_EMBEDDINGS_URL: {settings.openrouter_embeddings_url}")
    typer.echo(f"  OLLAMA_ENDPOINT: {settings.ollama_endpoint}")
    typer.echo(f"  EMBEDDING_PROVIDER: {settings.embedding_provider}")

    try:
        services = build_services(settings)
    except MentorIAError as exc:
        typer.secho(f"✘ Error al construir servicios: {exc}", fg=typer.colors.RED)
        if not verbose:
            raise typer.Exit(code=1)
        services = None

    # Notion
    if services:
        try:
            services.indexing_service.loader.load_page(settings.notion_page_id)
            _safe_print("Notion conectado y página encontrada")
        except Exception as exc:
            _safe_print(f"Notion no disponible: {exc}", success=False)
            if verbose:
                typer.echo(f"  Detalle error Notion: {exc}")

    # Embeddings Predeterminado
    if services:
        try:
            services.embedding_provider.embed_text("test")
            _safe_print(f"Proveedor de embeddings predeterminado OK: {type(services.embedding_provider).__name__}")
        except Exception as exc:
            _safe_print(f"Proveedor predeterminado falló: {exc}", success=False)

    if verbose:
        typer.echo("\n🔍 Validando todos los proveedores de embeddings individualmente:")
        
        # 1. Dummy
        try:
            from app.rag.embeddings.dummy import DummyEmbeddingProvider
            dummy = DummyEmbeddingProvider()
            vec = dummy.embed_text("test")
            _safe_print(f"DummyEmbeddingProvider: OK (dim={len(vec)})")
        except Exception as exc:
            _safe_print(f"DummyEmbeddingProvider: ERROR ({exc})", success=False)

        # 2. Local SentenceTransformers
        try:
            from app.rag.embeddings.sentence_transformers import SentenceTransformersEmbeddingProvider
            local_prov = SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model)
            vec = local_prov.embed_text("test")
            _safe_print(f"SentenceTransformers: OK (dim={len(vec)})")
        except Exception as exc:
            _safe_print(f"SentenceTransformers: NO DISPONIBLE ({exc})", success=False)

        # 3. OpenAI
        if settings.openai_api_key:
            try:
                from app.rag.embeddings.openai import OpenAIEmbeddingProvider
                openai_prov = OpenAIEmbeddingProvider(api_key=settings.openai_api_key, endpoint=settings.openai_embeddings_url, model=settings.openai_embedding_model)
                vec = openai_prov.embed_text("test")
                _safe_print(f"OpenAI: OK (dim={len(vec)})")
            except Exception as exc:
                _safe_print(f"OpenAI: ERROR ({exc})", success=False)
        else:
            _safe_print("OpenAI: SKIPPED (Clave OPENAI_API_KEY no configurada)", success=True)

        # 4. OpenRouter
        if settings.openrouter_api_key:
            try:
                from app.rag.embeddings.openrouter import OpenRouterEmbeddingProvider
                openrouter_prov = OpenRouterEmbeddingProvider(api_key=settings.openrouter_api_key, endpoint=settings.openrouter_embeddings_url, model=settings.openrouter_embedding_model)
                vec = openrouter_prov.embed_text("test")
                _safe_print(f"OpenRouter: OK (dim={len(vec)})")
            except Exception as exc:
                _safe_print(f"OpenRouter: ERROR ({exc})", success=False)
        else:
            _safe_print("OpenRouter: SKIPPED (Clave OPENROUTER_API_KEY no configurada)", success=True)

        # 5. Ollama
        try:
            from app.rag.embeddings.ollama import OllamaEmbeddingProvider
            ollama_prov = OllamaEmbeddingProvider(endpoint=settings.ollama_endpoint, model=settings.ollama_embedding_model)
            vec = ollama_prov.embed_text("test")
            _safe_print(f"Ollama: OK (dim={len(vec)})")
        except Exception as exc:
            _safe_print(f"Ollama: NO DISPONIBLE (Asegúrate de que Ollama esté corriendo. Error: {exc})", success=False)

    # Chroma
    if services:
        try:
            count = services.vector_store.count()
            _safe_print(f"Chroma Vector Store OK ({count} vectores)")
        except Exception as exc:
            _safe_print(f"Chroma no disponible: {exc}", success=False)

    # Manifest
    if services:
        try:
            manifest = services.manifest_service.load_manifest()
            _safe_print("Manifest válido")
            typer.echo(f"  Documentos en manifiesto: {len(manifest.get('documents', {}))}")
            typer.echo(f"  Chunks en manifiesto: {len(manifest.get('chunks', {}))}")
            if verbose:
                typer.echo(f"  Ruta manifest: {services.settings.storage_manifest_path}")
                typer.echo(f"  Último sync: {manifest.get('last_sync', 'Nunca')}")
        except Exception as exc:
            _safe_print(f"Manifest inválido: {exc}", success=False)


@app.command()
def stats() -> None:
    settings = Settings()
    try:
        services = build_services(settings)
    except MentorIAError as exc:
        typer.secho(f"✘ Error de configuración: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    manifest = services.manifest_service.load_manifest()
    typer.secho("\n📦 Estado del Índice", bold=True)
    typer.echo(f"  Documentos en manifiesto : {len(manifest.get('documents', {}))}")
    typer.echo(f"  Chunks en manifiesto     : {len(manifest.get('chunks', {}))}")
    typer.echo(f"  VectorStore count        : {services.vector_store.count()}")

    # --- Observability log ---
    import json as _json
    from pathlib import Path as _Path
    obs_path = _Path(settings.observability_log_path)
    if obs_path.exists():
        try:
            records = [_json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if records:
                latencies = [r.get("elapsed_ms", 0) for r in records]
                typer.secho("\n🔭 Observabilidad de Consultas", bold=True)
                typer.echo(f"  Consultas registradas    : {len(records)}")
                typer.echo(f"  Latencia promedio        : {sum(latencies)/len(latencies):.1f} ms")
                typer.echo(f"  Latencia mínima          : {min(latencies):.1f} ms")
                typer.echo(f"  Latencia máxima          : {max(latencies):.1f} ms")
                last = records[-1]
                typer.echo(f"  Última consulta          : {last.get('ts', 'N/A')}")
                typer.echo(f"  Última pregunta          : {last.get('query', '')[:60]}")
        except Exception as exc:
            typer.echo(f"  (no se pudo leer observabilidad: {exc})")
    else:
        typer.echo("\n🔭 Observabilidad: sin consultas registradas aún.")


@app.command()
def benchmark(
    dry_run: bool = typer.Option(
        False,
        "--dry-run/--no-dry-run",
        help=(
            "Usar datos sintéticos sin Chroma ni embeddings reales. "
            "ADVERTENCIA: produce P=1.00 trivialmente — no mide calidad real. "
            "Por defecto se ejecuta el pipeline real completo."
        ),
    ),
    verbose: bool = typer.Option(False, help="Mostrar detalles de cada consulta."),
    output: Optional[str] = typer.Option(None, help="Ruta para guardar reporte JSON."),
) -> None:
    """Run evaluation benchmark on the RAG system (pipeline real por defecto)."""
    settings = Settings()

    try:
        from app.evaluation.benchmark import run_benchmark

        report = run_benchmark(
            settings=settings,
            output_path=output,
            use_mock=dry_run,
            verbose=verbose,
        )

        # Print summary
        typer.secho("\n" + "=" * 60, fg=typer.colors.CYAN)
        typer.secho("SUMMARY", fg=typer.colors.CYAN, bold=True)
        typer.secho("=" * 60, fg=typer.colors.CYAN)

        summary = report["summary"]
        typer.echo(f"Precision (avg):  {summary['precision']:.4f}")
        typer.echo(f"Recall (avg):     {summary['recall']:.4f}")
        typer.echo(f"F1-Score (avg):   {summary['f1']:.4f}")
        typer.echo(f"MRR (avg):        {summary['mrr']:.4f}")
        typer.echo(f"NDCG (avg):       {summary['ndcg']:.4f}")
        typer.echo(f"Hit Rate (avg):   {summary['hit_rate']:.4f}")
        typer.echo(f"Latency (avg):    {summary['latency_ms']:.2f}ms")
        typer.echo(f"Total queries:    {summary['total_queries']}")

        if report["report_path"]:
            typer.secho(f"\n✓ Reporte guardado en: {report['report_path']}", fg=typer.colors.GREEN)

    except Exception as exc:
        typer.secho(f"✘ Error ejecutando benchmark: {exc}", fg=typer.colors.RED)
        if not dry_run:
            typer.secho(
                "Tip: asegúrate de haber ejecutado `index` primero.\n"
                "     Para probar sin dependencias: --dry-run",
                fg=typer.colors.YELLOW,
            )
        if verbose:
            import traceback
            traceback.print_exc()



