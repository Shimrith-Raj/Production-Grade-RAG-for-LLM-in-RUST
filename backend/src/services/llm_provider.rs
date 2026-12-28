use crate::models::{ByokConfig, ChatMessageInput};
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub enum ToolDecision {
    CallSearch { query: String },
    DirectAnswer { text: String },
}

#[derive(Clone)]
pub struct LlmProviderClient {
    http: Client,
}

impl Default for LlmProviderClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LlmProviderClient {
    pub fn new() -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .expect("Failed to build reqwest client");
        Self { http }
    }

    pub fn default_model(provider: &str) -> &'static str {
        match provider.to_lowercase().as_str() {
            "openai" => "gpt-4o-mini",
            "gemini" => "gemini-2.5-flash",
            "anthropic" => "claude-3-5-haiku-latest",
            "groq" => "llama-3.3-70b-versatile",
            "openrouter" => "openai/gpt-4o-mini",
            _ => "gpt-4o-mini",
        }
    }

    fn openai_compat_endpoint(cfg: &ByokConfig) -> String {
        if let Some(ref custom) = cfg.base_url {
            let trimmed = custom.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                if trimmed.ends_with("/chat/completions") {
                    return trimmed.to_string();
                }
                return format!("{}/chat/completions", trimmed);
            }
        }
        match cfg.provider.to_lowercase().as_str() {
            "groq" => "https://api.groq.com/openai/v1/chat/completions".to_string(),
            "openrouter" => "https://openrouter.ai/api/v1/chat/completions".to_string(),
            _ => "https://api.openai.com/v1/chat/completions".to_string(),
        }
    }

    /// Ask the BYOK LLM whether to invoke the `search_knowledge_base` Tool Plugin.
    /// Never logs or persists `cfg.api_key`.
    pub async fn decide_tool_call(
        &self,
        cfg: &ByokConfig,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_query: &str,
    ) -> Result<ToolDecision> {
        let api_key = cfg
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| anyhow!("Missing LLM API key. Open Settings to enter your key."))?;

        match cfg.provider.to_lowercase().as_str() {
            "gemini" => self.gemini_decide_tool(cfg, api_key, system_prompt, history, user_query).await,
            "anthropic" => self.anthropic_decide_tool(cfg, api_key, system_prompt, history, user_query).await,
            _ => self.openai_decide_tool(cfg, api_key, system_prompt, history, user_query).await,
        }
    }

    /// Generate the final grounded answer from retrieved chunks + JSON metadata.
    pub async fn generate_grounded_answer(
        &self,
        cfg: &ByokConfig,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_query: &str,
        context_block: &str,
    ) -> Result<String> {
        let api_key = cfg
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| anyhow!("Missing LLM API key. Open Settings to enter your key."))?;

        let augmented_user = format!(
            "User Question:\n{}\n\nRetrieved Knowledge Base Context (use inline citations like [1], [2]):\n{}",
            user_query, context_block
        );

        match cfg.provider.to_lowercase().as_str() {
            "gemini" => self.gemini_complete(cfg, api_key, system_prompt, history, &augmented_user).await,
            "anthropic" => self.anthropic_complete(cfg, api_key, system_prompt, history, &augmented_user).await,
            _ => self.openai_complete(cfg, api_key, system_prompt, history, &augmented_user).await,
        }
    }

    /// Stream grounded answer token deltas live via provider SSE endpoints.
    pub fn generate_grounded_answer_stream(
        &self,
        cfg: ByokConfig,
        system_prompt: String,
        history: Vec<ChatMessageInput>,
        user_query: String,
        context_block: String,
    ) -> mpsc::Receiver<Result<String>> {
        let (tx, rx) = mpsc::channel(64);
        let http = self.http.clone();

        tokio::spawn(async move {
            let api_key = match cfg
                .api_key
                .as_deref()
                .filter(|k| !k.trim().is_empty())
                .map(|s| s.to_string())
            {
                Some(k) => k,
                None => {
                    let _ = tx.send(Err(anyhow!("Missing LLM API key."))).await;
                    return;
                }
            };

            let augmented_user = format!(
                "User Question:\n{}\n\nRetrieved Knowledge Base Context (use inline citations like [1], [2]):\n{}",
                user_query, context_block
            );

            let res = match cfg.provider.to_lowercase().as_str() {
                "gemini" => stream_gemini(&http, &cfg, &api_key, &system_prompt, &history, &augmented_user, &tx).await,
                "anthropic" => stream_anthropic(&http, &cfg, &api_key, &system_prompt, &history, &augmented_user, &tx).await,
                _ => stream_openai_compat(&http, &cfg, &api_key, &system_prompt, &history, &augmented_user, &tx).await,
            };

            if let Err(err) = res {
                let _ = tx.send(Err(err)).await;
            }
        });

        rx
    }

    /// Optional short enrichment helper for PDF ingestion when "LLM-Enriched Metadata" is enabled.
    pub async fn enrich_chunk_metadata(
        &self,
        cfg: &ByokConfig,
        chunk_text: &str,
    ) -> Result<(String, Vec<String>)> {
        let api_key = cfg
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| anyhow!("API key required for LLM metadata enrichment"))?;

        let snippet: String = chunk_text.chars().take(1200).collect();
        let prompt = format!(
            "Return ONLY valid JSON with keys \"summary\" (1 concise sentence) and \"tags\" (array of 3-5 short topic tags) for this document excerpt:\n\n{}",
            snippet
        );
        let sys = "You are a metadata extraction engine. Reply with strict JSON only.";
        let raw = match cfg.provider.to_lowercase().as_str() {
            "gemini" => self.gemini_complete(cfg, api_key, sys, &[], &prompt).await?,
            "anthropic" => self.anthropic_complete(cfg, api_key, sys, &[], &prompt).await?,
            _ => self.openai_complete(cfg, api_key, sys, &[], &prompt).await?,
        };

        let cleaned = raw
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        let parsed: Value = serde_json::from_str(cleaned)
            .context("LLM returned non-JSON metadata enrichment")?;
        let summary = parsed
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let tags = parsed
            .get("tags")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| t.as_str().map(|s| s.to_string()))
                    .take(5)
                    .collect()
            })
            .unwrap_or_default();
        Ok((summary, tags))
    }

    async fn openai_decide_tool(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_query: &str,
    ) -> Result<ToolDecision> {
        let mut messages = vec![json!({ "role": "system", "content": system_prompt })];
        for h in history.iter().rev().take(6).rev() {
            messages.push(json!({ "role": h.role, "content": h.content }));
        }
        messages.push(json!({ "role": "user", "content": user_query }));

        let body = json!({
            "model": cfg.model,
            "messages": messages,
            "temperature": 0.1,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": "Search the indexed PDF knowledge base using Hybrid Dense+Sparse RRF, adjacent chunk expansion, and cross-encoder reranking. Always use this tool for questions about uploaded documents or policies.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Optimized semantic and keyword search query for the knowledge base."
                            }
                        },
                        "required": ["query"]
                    }
                }
            }],
            "tool_choice": "auto"
        });

        let endpoint = Self::openai_compat_endpoint(cfg);
        let resp = self
            .http
            .post(&endpoint)
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .context("Failed to call OpenAI-compatible provider")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from LLM provider")?;
        if !status.is_success() {
            return Err(anyhow!("LLM provider error ({}): {}", status, extract_error_msg(&val)));
        }

        let msg = &val["choices"][0]["message"];
        if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            if let Some(first) = calls.first() {
                let args_raw = first["function"]["arguments"].as_str().unwrap_or("{}");
                let args: Value = serde_json::from_str(args_raw).unwrap_or_default();
                let q = args["query"]
                    .as_str()
                    .unwrap_or(user_query)
                    .trim()
                    .to_string();
                if !q.is_empty() {
                    return Ok(ToolDecision::CallSearch { query: q });
                }
            }
        }

        let text = msg["content"].as_str().unwrap_or("").trim().to_string();
        if text.is_empty() {
            Ok(ToolDecision::CallSearch {
                query: user_query.to_string(),
            })
        } else {
            Ok(ToolDecision::DirectAnswer { text })
        }
    }

    async fn openai_complete(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_content: &str,
    ) -> Result<String> {
        let mut messages = vec![json!({ "role": "system", "content": system_prompt })];
        for h in history.iter().rev().take(6).rev() {
            messages.push(json!({ "role": h.role, "content": h.content }));
        }
        messages.push(json!({ "role": "user", "content": user_content }));

        let body = json!({
            "model": cfg.model,
            "messages": messages,
            "temperature": 0.2,
        });

        let endpoint = Self::openai_compat_endpoint(cfg);
        let resp = self
            .http
            .post(&endpoint)
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .context("Failed to call OpenAI-compatible provider")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from LLM provider")?;
        if !status.is_success() {
            return Err(anyhow!("LLM provider error ({}): {}", status, extract_error_msg(&val)));
        }

        val["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| anyhow!("Empty response from LLM provider"))
    }

    async fn gemini_decide_tool(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_query: &str,
    ) -> Result<ToolDecision> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            cfg.model, api_key
        );

        let mut contents = Vec::new();
        for h in history.iter().rev().take(6).rev() {
            let role = if h.role == "assistant" { "model" } else { "user" };
            contents.push(json!({ "role": role, "parts": [{ "text": h.content }] }));
        }
        contents.push(json!({ "role": "user", "parts": [{ "text": user_query }] }));

        let body = json!({
            "system_instruction": { "parts": [{ "text": system_prompt }] },
            "contents": contents,
            "tools": [{
                "function_declarations": [{
                    "name": "search_knowledge_base",
                    "description": "Search the indexed PDF knowledge base using Hybrid RRF and reranking.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "query": { "type": "STRING", "description": "Optimized search query" }
                        },
                        "required": ["query"]
                    }
                }]
            }]
        });

        let resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .context("Failed to call Gemini API")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from Gemini API")?;
        if !status.is_success() {
            return Err(anyhow!("Gemini API error ({}): {}", status, extract_error_msg(&val)));
        }

        if let Some(parts) = val["candidates"][0]["content"]["parts"].as_array() {
            for part in parts {
                if let Some(fc) = part.get("functionCall") {
                    let q = fc["args"]["query"]
                        .as_str()
                        .unwrap_or(user_query)
                        .to_string();
                    return Ok(ToolDecision::CallSearch { query: q });
                }
            }
            let text = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string();
            if !text.is_empty() {
                return Ok(ToolDecision::DirectAnswer { text });
            }
        }

        Ok(ToolDecision::CallSearch {
            query: user_query.to_string(),
        })
    }

    async fn gemini_complete(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_content: &str,
    ) -> Result<String> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            cfg.model, api_key
        );

        let mut contents = Vec::new();
        for h in history.iter().rev().take(6).rev() {
            let role = if h.role == "assistant" { "model" } else { "user" };
            contents.push(json!({ "role": role, "parts": [{ "text": h.content }] }));
        }
        contents.push(json!({ "role": "user", "parts": [{ "text": user_content }] }));

        let body = json!({
            "system_instruction": { "parts": [{ "text": system_prompt }] },
            "contents": contents,
            "generationConfig": { "temperature": 0.2 }
        });

        let resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .context("Failed to call Gemini API")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from Gemini API")?;
        if !status.is_success() {
            return Err(anyhow!("Gemini API error ({}): {}", status, extract_error_msg(&val)));
        }

        val["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| anyhow!("Empty response from Gemini API"))
    }

    async fn anthropic_decide_tool(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_query: &str,
    ) -> Result<ToolDecision> {
        let mut messages = Vec::new();
        for h in history.iter().rev().take(6).rev() {
            messages.push(json!({ "role": h.role, "content": h.content }));
        }
        messages.push(json!({ "role": "user", "content": user_query }));

        let body = json!({
            "model": cfg.model,
            "max_tokens": 512,
            "system": system_prompt,
            "messages": messages,
            "tools": [{
                "name": "search_knowledge_base",
                "description": "Search the indexed PDF knowledge base using Hybrid RRF, adjacent chunk expansion, and BGE cross-encoder reranking.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optimized search query" }
                    },
                    "required": ["query"]
                }
            }]
        });

        let resp = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .context("Failed to call Anthropic API")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from Anthropic API")?;
        if !status.is_success() {
            return Err(anyhow!("Anthropic API error ({}): {}", status, extract_error_msg(&val)));
        }

        if let Some(blocks) = val["content"].as_array() {
            for block in blocks {
                if block["type"].as_str() == Some("tool_use") {
                    let q = block["input"]["query"]
                        .as_str()
                        .unwrap_or(user_query)
                        .to_string();
                    return Ok(ToolDecision::CallSearch { query: q });
                }
            }
            let text = blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string();
            if !text.is_empty() {
                return Ok(ToolDecision::DirectAnswer { text });
            }
        }

        Ok(ToolDecision::CallSearch {
            query: user_query.to_string(),
        })
    }

    async fn anthropic_complete(
        &self,
        cfg: &ByokConfig,
        api_key: &str,
        system_prompt: &str,
        history: &[ChatMessageInput],
        user_content: &str,
    ) -> Result<String> {
        let mut messages = Vec::new();
        for h in history.iter().rev().take(6).rev() {
            messages.push(json!({ "role": h.role, "content": h.content }));
        }
        messages.push(json!({ "role": "user", "content": user_content }));

        let body = json!({
            "model": cfg.model,
            "max_tokens": 1200,
            "system": system_prompt,
            "messages": messages,
        });

        let resp = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .context("Failed to call Anthropic API")?;

        let status = resp.status();
        let val: Value = resp.json().await.context("Invalid JSON from Anthropic API")?;
        if !status.is_success() {
            return Err(anyhow!("Anthropic API error ({}): {}", status, extract_error_msg(&val)));
        }

        val["content"][0]["text"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| anyhow!("Empty response from Anthropic API"))
    }
}

fn extract_error_msg(val: &Value) -> String {
    val.get("error")
        .and_then(|e| e.get("message").or(Some(e)))
        .and_then(|m| m.as_str().map(|s| s.to_string()).or_else(|| Some(m.to_string())))
        .unwrap_or_else(|| val.to_string())
}

async fn stream_openai_compat(
    http: &Client,
    cfg: &ByokConfig,
    api_key: &str,
    system_prompt: &str,
    history: &[ChatMessageInput],
    user_content: &str,
    tx: &mpsc::Sender<Result<String>>,
) -> Result<()> {
    let mut messages = vec![json!({ "role": "system", "content": system_prompt })];
    for h in history.iter().rev().take(6).rev() {
        messages.push(json!({ "role": h.role, "content": h.content }));
    }
    messages.push(json!({ "role": "user", "content": user_content }));

    let body = json!({
        "model": cfg.model,
        "messages": messages,
        "temperature": 0.2,
        "stream": true,
    });

    let endpoint = LlmProviderClient::openai_compat_endpoint(cfg);
    let resp = http
        .post(&endpoint)
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .context("Failed to connect to OpenAI-compatible stream")?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("LLM stream error ({}): {}", status, text));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = byte_stream.next().await {
        let bytes = chunk.context("Stream read error")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(newline_pos) = buffer.find('\n') {
            let line = buffer[..newline_pos].trim().to_string();
            buffer.drain(..=newline_pos);
            if let Some(payload) = line.strip_prefix("data:") {
                let data = payload.trim();
                if data == "[DONE]" {
                    return Ok(());
                }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if let Some(token) = val["choices"][0]["delta"]["content"].as_str() {
                        if !token.is_empty() && tx.send(Ok(token.to_string())).await.is_err() {
                            return Ok(());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

async fn stream_gemini(
    http: &Client,
    cfg: &ByokConfig,
    api_key: &str,
    system_prompt: &str,
    history: &[ChatMessageInput],
    user_content: &str,
    tx: &mpsc::Sender<Result<String>>,
) -> Result<()> {
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:streamGenerateContent?alt=sse&key={}",
        cfg.model, api_key
    );

    let mut contents = Vec::new();
    for h in history.iter().rev().take(6).rev() {
        let role = if h.role == "assistant" { "model" } else { "user" };
        contents.push(json!({ "role": role, "parts": [{ "text": h.content }] }));
    }
    contents.push(json!({ "role": "user", "parts": [{ "text": user_content }] }));

    let body = json!({
        "system_instruction": { "parts": [{ "text": system_prompt }] },
        "contents": contents,
        "generationConfig": { "temperature": 0.2 }
    });

    let resp = http
        .post(&url)
        .json(&body)
        .send()
        .await
        .context("Failed to connect to Gemini stream")?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Gemini stream error ({}): {}", status, text));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = byte_stream.next().await {
        let bytes = chunk.context("Stream read error")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(newline_pos) = buffer.find('\n') {
            let line = buffer[..newline_pos].trim().to_string();
            buffer.drain(..=newline_pos);
            if let Some(payload) = line.strip_prefix("data:") {
                let data = payload.trim();
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if let Some(parts) = val["candidates"][0]["content"]["parts"].as_array() {
                        for p in parts {
                            if let Some(token) = p.get("text").and_then(|t| t.as_str()) {
                                if !token.is_empty() && tx.send(Ok(token.to_string())).await.is_err() {
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

async fn stream_anthropic(
    http: &Client,
    cfg: &ByokConfig,
    api_key: &str,
    system_prompt: &str,
    history: &[ChatMessageInput],
    user_content: &str,
    tx: &mpsc::Sender<Result<String>>,
) -> Result<()> {
    let mut messages = Vec::new();
    for h in history.iter().rev().take(6).rev() {
        messages.push(json!({ "role": h.role, "content": h.content }));
    }
    messages.push(json!({ "role": "user", "content": user_content }));

    let body = json!({
        "model": cfg.model,
        "max_tokens": 1200,
        "system": system_prompt,
        "messages": messages,
        "stream": true,
    });

    let resp = http
        .post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await
        .context("Failed to connect to Anthropic stream")?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Anthropic stream error ({}): {}", status, text));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = byte_stream.next().await {
        let bytes = chunk.context("Stream read error")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(newline_pos) = buffer.find('\n') {
            let line = buffer[..newline_pos].trim().to_string();
            buffer.drain(..=newline_pos);
            if let Some(payload) = line.strip_prefix("data:") {
                let data = payload.trim();
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if val["type"].as_str() == Some("content_block_delta") {
                        if let Some(token) = val["delta"]["text"].as_str() {
                            if !token.is_empty() && tx.send(Ok(token.to_string())).await.is_err() {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
