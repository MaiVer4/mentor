import os
from typing import Optional

import typer

from app.config.settings import Settings
from app.core.query import Query
from app.core.errors import MentorIAError
from app.services.factory import build_services

app = typer.Typer()


def _safe_print(message: str, success: bool = True) -> None:
    symbol = "✔" if success else "✘"
    typer.echo(f"{symbol} {message}")


def _ask_openrouter(prompt: str, settings: Settings) -> str | None:
    if not settings.openrouter_api_key:
        return None
    try:
        import httpx
    except Exception:
        typer.secho("httpx no está instalado; saltando llamada a OpenRouter.", fg=typer.colors.YELLOW)
        return None

    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openrouter_chat_model,
        "messages": [
            {"role": "system", "content": "Eres un asistente técnico especializado en ingeniería de software."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    try:
        response = httpx.post(settings.openrouter_chat_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            return None
        message = choices[0].get("message", {}).get("content")
        return message
    except Exception:
        return None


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

    answer = _ask_openrouter(prompt, settings)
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
def doctor() -> None:
    settings = Settings()
    typer.echo("🔧 Verificando configuración y servicios...")

    typer.echo("\nConfiguración cargada:")
    typer.echo(f"  NOTION_API_KEY: {'set' if bool(settings.notion_api_key) else 'missing'}")
    typer.echo(f"  NOTION_PAGE_ID: {'set' if bool(settings.notion_page_id) else 'missing'}")
    typer.echo(f"  CHROMA_DIRECTORY: {settings.chroma_directory}")
    typer.echo(f"  OPENROUTER_CHAT_MODEL: {settings.openrouter_chat_model}")
    typer.echo(f"  OPENROUTER_EMBEDDING_MODEL: {settings.openrouter_embedding_model}")
    typer.echo(f"  OPENROUTER_EMBEDDINGS_URL: {settings.openrouter_embeddings_url}")
    typer.echo(f"  OPENROUTER_CHAT_URL: {settings.openrouter_chat_url}")
    typer.echo(f"  USE_DUMMY_EMBEDDINGS: {settings.use_dummy_embeddings}")
    typer.echo(f"  EMBEDDING_PROVIDER: {settings.embedding_provider}")

    try:
        services = build_services(settings)
    except MentorIAError as exc:
        typer.secho(f"✘ Error al construir servicios: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    # Notion
    try:
        services.indexing_service.loader.load_page(settings.notion_page_id)
        _safe_print("Notion conectado y página encontrada")
    except Exception as exc:
        _safe_print(f"Notion no disponible: {exc}", success=False)

    # Embeddings
    try:
        services.embedding_provider.embed_text("test")
        _safe_print(f"Proveedor de embeddings OK: {type(services.embedding_provider).__name__}")
    except Exception as exc:
        _safe_print(f"Embeddings no disponibles: {exc}", success=False)

    # Chroma
    try:
        count = services.vector_store.count()
        _safe_print(f"Chroma OK ({count} vectors)")
    except Exception as exc:
        _safe_print(f"Chroma no disponible: {exc}", success=False)

    # Manifest
    try:
        manifest = services.manifest_service.load_manifest()
        _safe_print("Manifest válido")
        typer.echo(f"Documentos en manifiesto: {len(manifest.get('documents', {}))}")
        typer.echo(f"Chunks en manifiesto: {len(manifest.get('chunks', {}))}")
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
    typer.echo(f"Documentos en manifiesto: {len(manifest.get('documents', {}))}")
    typer.echo(f"Chunks en manifiesto: {len(manifest.get('chunks', {}))}")
    typer.echo(f"VectorStore count: {services.vector_store.count()}")


@app.command()
def benchmark(
    dry_run: bool = typer.Option(False, "--dry-run/--no-dry-run", help="Usar componentes mock sin Chroma/OpenRouter."),
    verbose: bool = typer.Option(False, help="Mostrar detalles de cada consulta."),
    output: Optional[str] = typer.Option(None, help="Ruta para guardar reporte JSON.")
) -> None:
    """Run evaluation benchmark on the RAG system."""
    settings = Settings()
    
    try:
        from app.evaluation.benchmark import run_benchmark
        
        report = run_benchmark(
            settings=settings,
            output_path=output,
            use_mock=dry_run,
            verbose=verbose
        )
        
        # Print summary
        typer.secho("\n" + "="*60, fg=typer.colors.CYAN)
        typer.secho("SUMMARY", fg=typer.colors.CYAN, bold=True)
        typer.secho("="*60, fg=typer.colors.CYAN)
        
        summary = report["summary"]
        typer.echo(f"Precision (avg):  {summary['precision']:.4f}")
        typer.echo(f"Recall (avg):     {summary['recall']:.4f}")
        typer.echo(f"F1-Score (avg):   {summary['f1']:.4f}")
        typer.echo(f"Latency (avg):    {summary['latency_ms']:.2f}ms")
        typer.echo(f"Total queries:    {summary['total_queries']}")
        
        if report["report_path"]:
            typer.secho(f"\n✓ Reporte guardado en: {report['report_path']}", fg=typer.colors.GREEN)
    
    except Exception as exc:
        typer.secho(f"✘ Error ejecutando benchmark: {exc}", fg=typer.colors.RED)
        if not dry_run:
            typer.secho("Tip: intenta con --dry-run para probar sin dependencias externas.", fg=typer.colors.YELLOW)
        import traceback
        if verbose:
            traceback.print_exc()



if __name__ == "__main__":
    app()
