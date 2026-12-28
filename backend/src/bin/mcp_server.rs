use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use tracing_subscriber::EnvFilter;
use vectorforge_rag::config::AppConfig;
use vectorforge_rag::models::RetrievalOptions;
use vectorforge_rag::state::AppState;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

fn build_initialize_result() -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "vectorforge-rag",
            "version": env!("CARGO_PKG_VERSION")
        }
    })
}

fn build_tools_list_result() -> Value {
    json!({
        "tools": [
            {
                "name": "search_knowledge_base",
                "description": "Search VectorForge RAG indexed documents using Dense + BM25 Hybrid RRF, optional adjacent chunk expansion, and BGE cross-encoder reranking.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string."
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of top chunks to return (1-20, default 5)."
                        },
                        "doc_ids": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Optional list of document IDs to restrict search to."
                        },
                        "search_mode": {
                            "type": "string",
                            "enum": ["hybrid", "dense", "sparse"],
                            "description": "Retrieval mode (default: hybrid)."
                        },
                        "enable_adjacent": {
                            "type": "boolean",
                            "description": "Whether to expand top hits with adjacent prev/next chunks (default: true)."
                        },
                        "enable_rerank": {
                            "type": "boolean",
                            "description": "Whether to run BAAI/bge-reranker-base cross-encoder reranking (default: true)."
                        },
                        "min_rerank_score": {
                            "type": "number",
                            "description": "Minimum normalized confidence score 0-100 to keep chunks (default: 0)."
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "list_documents",
                "description": "List all indexed documents in VectorForge RAG with page, section, and chunk counts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "rag_health",
                "description": "Report Qdrant connectivity, collection point count, and active model names.",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            }
        ]
    })
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_err(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

async fn handle_request(state: &AppState, req: Value) -> Option<Value> {
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let id = req.get("id").cloned();

    // Notifications do not have an `id` and expect no reply.
    if method == "notifications/initialized" || id.is_none() {
        return None;
    }
    let id = id.unwrap();
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let response = match method {
        "initialize" => jsonrpc_ok(id, build_initialize_result()),
        "ping" => jsonrpc_ok(id, json!({})),
        "tools/list" => jsonrpc_ok(id, build_tools_list_result()),
        "tools/call" => handle_tool_call(state, id, &params).await,
        _ => jsonrpc_err(id, -32601, &format!("Method not found: {}", method)),
    };
    Some(response)
}

async fn handle_tool_call(state: &AppState, id: Value, params: &Value) -> Value {
    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    match name {
        "search_knowledge_base" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return jsonrpc_err(id, -32602, "Missing required argument 'query'");
            }
            let top_k = args
                .get("top_k")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(state.config.default_top_k);
            let doc_ids: Vec<String> = args
                .get("doc_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let options = RetrievalOptions {
                search_mode: args
                    .get("search_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("hybrid")
                    .to_string(),
                enable_adjacent: args
                    .get("enable_adjacent")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                enable_rerank: args
                    .get("enable_rerank")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                min_rerank_score: args
                    .get("min_rerank_score")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32,
            };

            match state
                .orchestrator
                .retrieve_with_options(query, top_k, &doc_ids, &options, None)
                .await
            {
                Ok((chunks, trace)) => {
                    let mut text = format!(
                        "mode={} | adjacent={} | rerank={} | rrf_hits={} | adj_added={} | filtered={} | abstained={} | total_ms={:.1}\n\n",
                        trace.search_mode,
                        trace.adjacent_enabled,
                        trace.rerank_enabled,
                        trace.rrf_candidates_count,
                        trace.adjacent_added_count,
                        trace.filtered_out_count,
                        trace.abstained,
                        trace.total_duration_ms
                    );
                    if chunks.is_empty() {
                        text.push_str("No chunks matched the query / confidence threshold.");
                    } else {
                        for c in &chunks {
                            text.push_str(&format!(
                                "[{}] {} | {} (p.{}, origin={}, score={:.1}%)\n{}\n\n",
                                c.citation_index,
                                c.doc_name,
                                c.section_title,
                                c.page_number,
                                c.origin,
                                c.normalized_score,
                                c.text
                            ));
                        }
                    }
                    jsonrpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "isError": false
                        }),
                    )
                }
                Err(err) => jsonrpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": format!("Retrieval error: {}", err) }],
                        "isError": true
                    }),
                ),
            }
        }
        "list_documents" => {
            let docs = state.vector_store.list_documents().await;
            let text = serde_json::to_string_pretty(&docs).unwrap_or_else(|_| "[]".to_string());
            jsonrpc_ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }),
            )
        }
        "rag_health" => {
            let (connected, points_count, active_url) =
                state.vector_store.health_stats(None).await;
            let docs_count = state.vector_store.list_documents().await.len();
            let payload = json!({
                "qdrant_connected": connected,
                "qdrant_url": active_url,
                "collection": state.vector_store.collection_name(),
                "points_count": points_count,
                "documents_count": docs_count
            });
            jsonrpc_ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&payload).unwrap_or_default() }],
                    "isError": false
                }),
            )
        }
        _ => jsonrpc_err(id, -32602, &format!("Unknown tool: {}", name)),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // CRITICAL: write logs strictly to stderr so stdout remains pure JSON-RPC 2.0.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let config = AppConfig::from_env();
    let state = AppState::new(config)?;

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = jsonrpc_err(Value::Null, -32700, &format!("Parse error: {}", err));
                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                writer.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle_request(&state, parsed).await {
            writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
            writer.flush()?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_and_tools_list_have_expected_schema() {
        let init = build_initialize_result();
        assert_eq!(init["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["serverInfo"]["name"], "vectorforge-rag");
        assert!(init["capabilities"]["tools"].is_object());

        let tools = build_tools_list_result();
        let arr = tools["tools"].as_array().expect("tools array");
        let names: Vec<&str> = arr
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"search_knowledge_base"));
        assert!(names.contains(&"list_documents"));
        assert!(names.contains(&"rag_health"));
    }
}
