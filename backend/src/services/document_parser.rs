use crate::services::pdf_parser::{extract_pages_from_bytes, ParsedPage};
use anyhow::{bail, Context, Result};
use quick_xml::events::Event;
use quick_xml::Reader;
use std::io::{Cursor, Read};
use zip::ZipArchive;

const APPROX_PAGE_CHARS: usize = 3500;

/// Returns true if the filename or magic header matches a supported document format:
/// PDF (`.pdf` or `%PDF`), Markdown (`.md`, `.markdown`), plain text (`.txt`), or Word (`.docx`).
pub fn is_supported_document(filename: &str, bytes: &[u8]) -> bool {
    let lower = filename.trim().to_lowercase();
    if lower.ends_with(".pdf")
        || lower.ends_with(".md")
        || lower.ends_with(".markdown")
        || lower.ends_with(".txt")
        || lower.ends_with(".docx")
    {
        return true;
    }
    bytes.starts_with(b"%PDF")
}

/// Extract normalized 1-indexed `ParsedPage` entries for any supported document format.
pub fn extract_pages_for_document(filename: &str, bytes: &[u8]) -> Result<Vec<ParsedPage>> {
    let lower = filename.trim().to_lowercase();
    if lower.ends_with(".pdf") || bytes.starts_with(b"%PDF") {
        return extract_pages_from_bytes(bytes);
    }
    if lower.ends_with(".md") || lower.ends_with(".markdown") {
        let text = String::from_utf8_lossy(bytes);
        return Ok(split_markdown_into_pages(&text));
    }
    if lower.ends_with(".txt") {
        let text = String::from_utf8_lossy(bytes);
        return Ok(split_text_into_pages(&text));
    }
    if lower.ends_with(".docx") {
        let text = extract_docx_text(bytes)?;
        return Ok(split_text_into_pages(&text));
    }
    bail!(
        "Unsupported file format for '{}'. Supported formats: PDF, Markdown (.md/.markdown), TXT (.txt), DOCX (.docx).",
        filename
    )
}

fn split_markdown_into_pages(text: &str) -> Vec<ParsedPage> {
    let mut pages = Vec::new();
    let mut current = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        let is_hr = trimmed == "---" || trimmed == "***" || trimmed == "___";
        if is_hr && !current.trim().is_empty() {
            push_page(&mut pages, &mut current);
            continue;
        }
        if !current.is_empty() && trimmed.is_empty() && current.len() >= APPROX_PAGE_CHARS {
            push_page(&mut pages, &mut current);
            continue;
        }
        if !trimmed.is_empty() {
            current.push_str(trimmed);
            current.push('\n');
        } else if !current.is_empty() {
            current.push('\n');
        }
    }

    if !current.trim().is_empty() {
        push_page(&mut pages, &mut current);
    }

    if pages.is_empty() {
        pages.push(ParsedPage {
            page_number: 1,
            text: String::new(),
        });
    }
    pages
}

fn split_text_into_pages(text: &str) -> Vec<ParsedPage> {
    let mut pages = Vec::new();
    for segment in text.split('\u{000C}') {
        let mut current = String::new();
        for line in segment.lines() {
            let trimmed = line.trim();
            if !current.is_empty() && trimmed.is_empty() && current.len() >= APPROX_PAGE_CHARS {
                push_page(&mut pages, &mut current);
                continue;
            }
            if !trimmed.is_empty() {
                current.push_str(trimmed);
                current.push('\n');
            } else if !current.is_empty() {
                current.push('\n');
            }
        }
        if !current.trim().is_empty() {
            push_page(&mut pages, &mut current);
        }
    }

    if pages.is_empty() {
        pages.push(ParsedPage {
            page_number: 1,
            text: String::new(),
        });
    }
    pages
}

fn push_page(pages: &mut Vec<ParsedPage>, buf: &mut String) {
    let cleaned = buf
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if !cleaned.is_empty() {
        pages.push(ParsedPage {
            page_number: pages.len() + 1,
            text: cleaned,
        });
    }
    buf.clear();
}

/// Pure-Rust `.docx` extractor reading `word/document.xml` from the ZIP container.
fn extract_docx_text(bytes: &[u8]) -> Result<String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        ZipArchive::new(cursor).context("Invalid DOCX archive (failed to open ZIP container)")?;

    let mut xml_bytes = Vec::new();
    {
        let mut doc_xml = archive
            .by_name("word/document.xml")
            .context("DOCX archive is missing word/document.xml")?;
        doc_xml
            .read_to_end(&mut xml_bytes)
            .context("Failed to read word/document.xml from DOCX")?;
    }

    let mut reader = Reader::from_reader(xml_bytes.as_slice());
    reader.config_mut().trim_text(false);

    let mut paragraphs: Vec<String> = Vec::new();
    let mut current_para = String::new();
    let mut in_text = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let name = e.name();
                let local = local_xml_name(name.as_ref());
                if local == b"t" {
                    in_text = true;
                }
            }
            Ok(Event::Empty(ref e)) => {
                let name = e.name();
                let local = local_xml_name(name.as_ref());
                if local == b"tab" {
                    current_para.push(' ');
                } else if local == b"br" || local == b"cr" {
                    let trimmed = current_para.trim().to_string();
                    if !trimmed.is_empty() {
                        paragraphs.push(trimmed);
                    }
                    current_para.clear();
                }
            }
            Ok(Event::Text(e)) => {
                if in_text {
                    if let Ok(text) = e.unescape() {
                        current_para.push_str(&text);
                    }
                }
            }
            Ok(Event::End(ref e)) => {
                let name = e.name();
                let local = local_xml_name(name.as_ref());
                if local == b"t" {
                    in_text = false;
                } else if local == b"p" {
                    let trimmed = current_para.trim().to_string();
                    if !trimmed.is_empty() {
                        paragraphs.push(trimmed);
                    }
                    current_para.clear();
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => bail!("Failed to parse DOCX word/document.xml: {}", err),
            _ => {}
        }
        buf.clear();
    }

    let trailing = current_para.trim().to_string();
    if !trailing.is_empty() {
        paragraphs.push(trailing);
    }

    Ok(paragraphs.join("\n"))
}

fn local_xml_name(full: &[u8]) -> &[u8] {
    match full.iter().rposition(|&b| b == b':') {
        Some(idx) => &full[idx + 1..],
        None => full,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::pdf_parser::build_parsed_document;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    #[test]
    fn supports_expected_extensions_and_magic_bytes() {
        assert!(is_supported_document("policy.pdf", b""));
        assert!(is_supported_document("unknown.bin", b"%PDF-1.7"));
        assert!(is_supported_document("notes.md", b"# Heading"));
        assert!(is_supported_document("notes.markdown", b"# Heading"));
        assert!(is_supported_document("readme.txt", b"hello"));
        assert!(is_supported_document("handbook.docx", b"PK"));
        assert!(!is_supported_document("image.png", b"\x89PNG"));
    }

    #[test]
    fn extracts_markdown_pages_and_sections() {
        let md = b"# Leave Policy\nEmployees accrue annual leave every pay period for career staff.\n---\n## Sick Leave\nSick leave applies when an employee is incapacitated due to illness or injury.";
        let pages = extract_pages_for_document("guide.md", md).expect("md parse");
        assert_eq!(pages.len(), 2);
        let parsed = build_parsed_document("doc-md", "guide.md", pages, 500, 50);
        assert!(parsed.sections.len() >= 2);
        assert!(parsed.sections[0].section_title.starts_with("# Leave Policy"));
    }

    #[test]
    fn extracts_txt_with_form_feed_pages() {
        let txt = b"Page one content about employee onboarding.\x0cPage two content about travel reimbursement.";
        let pages = extract_pages_for_document("policy.txt", txt).expect("txt parse");
        assert_eq!(pages.len(), 2);
        assert!(pages[0].text.contains("onboarding"));
        assert!(pages[1].text.contains("reimbursement"));
    }

    #[test]
    fn extracts_in_memory_docx_paragraphs() {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zip = ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default();
            zip.start_file("word/document.xml", opts).expect("start file");
            let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>512 Annual Leave</w:t></w:r></w:p>
    <w:p><w:r><w:t>Maximum carryover is </w:t></w:r><w:r><w:t>440 hours per leave year.</w:t></w:r></w:p>
  </w:body>
</w:document>"#;
            zip.write_all(xml.as_bytes()).expect("write xml");
            zip.finish().expect("finish zip");
        }
        let docx_bytes = cursor.into_inner();
        let pages = extract_pages_for_document("manual.docx", &docx_bytes).expect("docx parse");
        assert_eq!(pages.len(), 1);
        assert!(pages[0].text.contains("512 Annual Leave"));
        assert!(pages[0].text.contains("Maximum carryover is 440 hours per leave year."));
    }
}
