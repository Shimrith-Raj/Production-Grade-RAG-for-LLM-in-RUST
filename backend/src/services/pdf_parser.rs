use crate::models::ChunkRecord;
use crate::services::sparse::extract_keywords;
use anyhow::{Context, Result};
use regex::Regex;
use std::sync::OnceLock;
use uuid::Uuid;

/// Deterministic namespace UUID for chunk IDs so re-ingesting yields stable IDs.
const CHUNK_UUID_NAMESPACE: Uuid = Uuid::from_u128(0x6f1e_4b2c_91d0_4a73_8a52_c0f9_e314_7b81);

#[derive(Debug, Clone)]
pub struct ParsedPage {
    pub page_number: usize,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct ParsedSection {
    pub section_title: String,
    pub page_start: usize,
    pub page_end: usize,
    pub lines: Vec<(usize, String)>, // (page_number, line_text)
}

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub pages: usize,
    pub sections: Vec<ParsedSection>,
    pub chunks: Vec<ChunkRecord>,
}

struct HeadingMatchers {
    chapter: Regex,
    numbered_policy: Regex,
    letter_section: Regex,
    sub_section: Regex,
    markdown_heading: Regex,
}

fn heading_matchers() -> &'static HeadingMatchers {
    static MATCHERS: OnceLock<HeadingMatchers> = OnceLock::new();
    MATCHERS.get_or_init(|| HeadingMatchers {
        chapter: Regex::new(r"(?i)^(chapter|section|part|appendix|subchapter)\s+[A-Z0-9]+([.\-]\d+)*\b.*").unwrap(),
        numbered_policy: Regex::new(r"^\d{3}(\.\d+){0,3}\s+[A-Z][A-Za-z0-9 ,\-/&()]{2,80}$").unwrap(),
        letter_section: Regex::new(r"^[A-Z]\.\s+[A-Z][A-Za-z0-9 ,\-/&()]{2,70}$").unwrap(),
        sub_section: Regex::new(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z][A-Za-z0-9 ,\-/&()]{2,70}$").unwrap(),
        markdown_heading: Regex::new(r"^#{1,4}\s+.+").unwrap(),
    })
}

/// Detect whether a line is likely a logical section heading in a policy/technical PDF.
fn is_heading(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.len() < 4 || trimmed.len() > 95 {
        return false;
    }
    if trimmed.ends_with('.') && !trimmed.contains("..") {
        // Avoid classifying full prose sentences as headings
        let word_count = trimmed.split_whitespace().count();
        if word_count > 6 {
            return false;
        }
    }

    let m = heading_matchers();
    if m.markdown_heading.is_match(trimmed)
        || m.chapter.is_match(trimmed)
        || m.numbered_policy.is_match(trimmed)
        || m.letter_section.is_match(trimmed)
        || m.sub_section.is_match(trimmed)
    {
        return true;
    }

    // All-caps short lines with alphabetic content (e.g., "ANNUAL LEAVE", "INTRODUCTION")
    let alpha_chars: Vec<char> = trimmed.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha_chars.len() >= 4
        && trimmed.split_whitespace().count() <= 10
        && alpha_chars.iter().all(|c| c.is_uppercase())
    {
        return true;
    }

    false
}

/// Clean PDF extraction artifacts (null bytes, weird control chars, excessive spaces).
fn clean_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        let normalized = match ch {
            '\u{0000}'..='\u{0008}' | '\u{000B}'..='\u{001F}' | '\u{007F}' => ' ',
            '\u{00A0}' | '\u{2002}'..='\u{200B}' => ' ',
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201C}' | '\u{201D}' => '"',
            '\u{2013}' | '\u{2014}' => '-',
            '\u{201E}' | '\u{2022}' | '\u{25AA}' | '\u{F0B7}' => '-',
            c => c,
        };
        if normalized.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(normalized);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Extract text page-by-page from raw PDF bytes using `pdf-extract`.
pub fn extract_pages_from_bytes(bytes: &[u8]) -> Result<Vec<ParsedPage>> {
    let raw_pages = pdf_extract::extract_text_from_mem_by_pages(bytes)
        .context("Failed to extract text from PDF bytes with pdf-extract")?;
    Ok(normalize_extracted_pages(raw_pages))
}

/// Extract text page-by-page from a PDF file path using `pdf-extract`.
pub fn extract_pages_from_path(path: &std::path::Path) -> Result<Vec<ParsedPage>> {
    let raw_pages = pdf_extract::extract_text_by_pages(path)
        .with_context(|| format!("Failed to extract text from PDF file: {}", path.display()))?;
    Ok(normalize_extracted_pages(raw_pages))
}

fn normalize_extracted_pages(raw_pages: Vec<String>) -> Vec<ParsedPage> {
    raw_pages
        .into_iter()
        .enumerate()
        .map(|(idx, raw_text)| {
            let cleaned_lines: Vec<String> = raw_text
                .lines()
                .map(clean_line)
                .filter(|l| !l.is_empty())
                .collect();
            ParsedPage {
                page_number: idx + 1,
                text: cleaned_lines.join("\n"),
            }
        })
        .collect()
}

/// Group extracted pages into logical sections using heuristic heading detection.
pub fn segment_into_sections(pages: &[ParsedPage]) -> Vec<ParsedSection> {
    let mut sections: Vec<ParsedSection> = Vec::new();
    let mut current = ParsedSection {
        section_title: "Document Overview".to_string(),
        page_start: pages.first().map(|p| p.page_number).unwrap_or(1),
        page_end: pages.first().map(|p| p.page_number).unwrap_or(1),
        lines: Vec::new(),
    };

    for page in pages {
        if page.text.trim().is_empty() {
            continue;
        }
        for raw_line in page.text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if is_heading(line) && !current.lines.is_empty() {
                sections.push(current);
                current = ParsedSection {
                    section_title: line.to_string(),
                    page_start: page.page_number,
                    page_end: page.page_number,
                    lines: Vec::new(),
                };
            } else if is_heading(line) && current.lines.is_empty() {
                current.section_title = line.to_string();
                current.page_start = page.page_number;
                current.page_end = page.page_number;
            } else {
                current.page_end = page.page_number;
                current.lines.push((page.page_number, line.to_string()));
            }
        }
    }

    if !current.lines.is_empty() {
        sections.push(current);
    }

    sections
}

/// Split sections into overlapping chunks with deterministic UUIDv5 IDs and
/// doubly-linked `prev_chunk_id` / `next_chunk_id` pointers for adjacent expansion.
pub fn chunk_sections(
    doc_id: &str,
    doc_name: &str,
    sections: &[ParsedSection],
    chunk_size: usize,
    chunk_overlap: usize,
) -> Vec<ChunkRecord> {
    let mut raw_chunks: Vec<(String, String, usize)> = Vec::new(); // (section_title, text, start_page)

    for section in sections {
        let mut buf = String::new();
        let mut buf_page = section.page_start;

        for (page_num, line) in &section.lines {
            if buf.is_empty() {
                buf_page = *page_num;
            }
            // Handle very long single lines cleanly by word slicing
            if buf.len() + line.len() + 1 > chunk_size && !buf.is_empty() {
                let text = buf.trim().to_string();
                if text.len() >= 40 {
                    raw_chunks.push((section.section_title.clone(), text, buf_page));
                }
                let overlap_text = tail_on_word_boundary(&buf, chunk_overlap);
                buf = overlap_text;
                buf_page = *page_num;
            }

            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(line);

            // Force-flush oversized lines that still exceed chunk_size * 1.5
            while buf.len() > (chunk_size * 3) / 2 {
                let split_at = find_char_boundary_word(&buf, chunk_size);
                let head = buf[..split_at].trim().to_string();
                if head.len() >= 40 {
                    raw_chunks.push((section.section_title.clone(), head, buf_page));
                }
                let rest = buf[split_at..].trim().to_string();
                let overlap = tail_on_word_boundary(&buf[..split_at], chunk_overlap);
                buf = if overlap.is_empty() {
                    rest
                } else {
                    format!("{} {}", overlap, rest)
                };
            }
        }

        let remaining = buf.trim().to_string();
        if remaining.len() >= 40 {
            raw_chunks.push((section.section_title.clone(), remaining, buf_page));
        }
    }

    let total_chunks = raw_chunks.len();
    let chunk_ids: Vec<String> = (0..total_chunks)
        .map(|idx| {
            Uuid::new_v5(
                &CHUNK_UUID_NAMESPACE,
                format!("{}::chunk::{}", doc_id, idx).as_bytes(),
            )
            .to_string()
        })
        .collect();

    raw_chunks
        .into_iter()
        .enumerate()
        .map(|(idx, (section_title, text, page_number))| {
            let word_count = text.split_whitespace().count();
            let keywords = extract_keywords(&text, 6);
            let prev_chunk_id = if idx > 0 {
                Some(chunk_ids[idx - 1].clone())
            } else {
                None
            };
            let next_chunk_id = if idx + 1 < total_chunks {
                Some(chunk_ids[idx + 1].clone())
            } else {
                None
            };

            ChunkRecord {
                chunk_id: chunk_ids[idx].clone(),
                doc_id: doc_id.to_string(),
                doc_name: doc_name.to_string(),
                text,
                section_title,
                page_number,
                chunk_index: idx,
                total_chunks,
                prev_chunk_id,
                next_chunk_id,
                word_count,
                keywords,
                llm_summary: None,
                llm_tags: Vec::new(),
            }
        })
        .collect()
}

fn find_char_boundary_word(text: &str, max_bytes: usize) -> usize {
    if text.len() <= max_bytes {
        return text.len();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    if let Some(pos) = text[..end].rfind(' ') {
        if pos > max_bytes / 2 {
            return pos;
        }
    }
    end
}

fn tail_on_word_boundary(text: &str, overlap_bytes: usize) -> String {
    if overlap_bytes == 0 || text.is_empty() {
        return String::new();
    }
    if text.len() <= overlap_bytes {
        return text.trim().to_string();
    }
    let mut start = text.len() - overlap_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    if let Some(space_offset) = text[start..].find(' ') {
        text[start + space_offset..].trim().to_string()
    } else {
        text[start..].trim().to_string()
    }
}

/// Convenience helper: parse raw pages into a complete `ParsedDocument`.
pub fn build_parsed_document(
    doc_id: &str,
    doc_name: &str,
    pages: Vec<ParsedPage>,
    chunk_size: usize,
    chunk_overlap: usize,
) -> ParsedDocument {
    let page_count = pages.len();
    let sections = segment_into_sections(&pages);
    let chunks = chunk_sections(doc_id, doc_name, &sections, chunk_size, chunk_overlap);
    ParsedDocument {
        pages: page_count,
        sections,
        chunks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_sections_and_links_adjacent_chunks() {
        let pages = vec![
            ParsedPage {
                page_number: 1,
                text: "512 Annual Leave\nEmployees earn annual leave based on years of creditable service. Career employees accrue leave each pay period according to the published schedule.\nAdditional rules apply for carryover limits at the end of the leave year and special approvals for exceptions.".to_string(),
            },
            ParsedPage {
                page_number: 2,
                text: "513 Sick Leave\nSick leave insures employees against loss of pay when incapacitated by illness or injury. Documentation may be required for absences exceeding three consecutive workdays when necessary for operational integrity.".to_string(),
            },
        ];

        let parsed = build_parsed_document("doc-1", "test.pdf", pages, 220, 40);
        assert_eq!(parsed.pages, 2);
        assert!(parsed.sections.len() >= 2);
        assert!(parsed.chunks.len() >= 2);
        assert!(parsed.chunks[0].prev_chunk_id.is_none());
        assert_eq!(
            parsed.chunks[0].next_chunk_id.as_deref(),
            Some(parsed.chunks[1].chunk_id.as_str())
        );
        assert_eq!(
            parsed.chunks[1].prev_chunk_id.as_deref(),
            Some(parsed.chunks[0].chunk_id.as_str())
        );
    }

    #[test]
    fn heading_detector_recognizes_policy_headings() {
        assert!(is_heading("512.311 Maximum Carryover"));
        assert!(is_heading("Chapter 5 Employee Benefits"));
        assert!(is_heading("A. Introduction"));
        assert!(is_heading("ANNUAL LEAVE POLICY"));
        assert!(!is_heading(
            "Employees must submit leave requests in advance to their immediate supervisor for approval before taking scheduled vacation."
        ));
    }
}
